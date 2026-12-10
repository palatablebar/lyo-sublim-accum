"""Batch-invariant thermal fluid ramp gradient accumulation and step service."""

from __future__ import annotations

import hashlib
import json
import math

from ..collapse_risk_gate.models import CollapseGateDecision
from ..condenser_shard_sum.models import FixedPointVec, ShardReductionReport
from .models import (
    GenerationResetEvent,
    RampAccumulatorState,
    RampStepConfig,
    RampStepResult,
    StaleGenerationError,
)


class ShelfRampStepService:
    """Accumulates fixed-point micro-batch gradients with global norm clipping."""

    DEFAULT_WEIGHTS: tuple[float, float, float, float] = (0.25, -0.10, 0.04, -0.02)

    def create_state(
        self, program_version: str = "lyo-v1", generation_id: int = 1,
        initial_weights: tuple[float, float, float, float] | None = None,
    ) -> RampAccumulatorState:
        """Create a fresh ramp accumulator bound to a specific program generation."""
        return RampAccumulatorState(
            program_version=program_version,
            generation_id=generation_id,
            step_index=0,
            ramp_weights=initial_weights if initial_weights is not None else self.DEFAULT_WEIGHTS,
        )

    def effective_learning_rate(self, step_index: int, config: RampStepConfig) -> float:
        """Compute inverse-time decayed ramp step rate bounded by min_lr."""
        denom = 1.0 + max(0.0, config.decay_rate) * float(max(0, step_index))
        return max(config.min_lr, config.ramp_lr / denom)

    def accumulate_micro_batch(
        self, state: RampAccumulatorState, sum_vec: FixedPointVec,
        active_count: int, program_version: str, generation_id: int,
    ) -> RampAccumulatorState:
        """Add an exact fixed-point micro-batch contribution without premature clipping."""
        if program_version != state.program_version or generation_id != state.generation_id:
            raise StaleGenerationError(
                f"stale micro-batch ({program_version}, gen={generation_id}) "
                f"rejected by active ({state.program_version}, gen={state.generation_id})"
            )
        if active_count < 0:
            raise ValueError("active_count cannot be negative")
        if active_count == 0:
            return state
        state.pending_sum_vec = state.pending_sum_vec.add(sum_vec)
        state.pending_active_count += active_count
        state.pending_micro_batches += 1
        return state

    def accumulate_from_report(self, state: RampAccumulatorState, report: ShardReductionReport) -> RampAccumulatorState:
        """Ingest a shard reduction report directly into the pending gradient accumulator."""
        return self.accumulate_micro_batch(
            state, report.sum_vec, report.active_count, report.program_version, report.generation_id
        )

    def _compute_weights_digest(
        self, program_version: str, generation_id: int, step_index: int,
        weights: tuple[float, float, float, float],
    ) -> str:
        payload = {
            "program_version": program_version,
            "generation_id": generation_id,
            "step_index": step_index,
            "weights": [round(w, 12) for w in weights],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def finalize_step(
        self, state: RampAccumulatorState, config: RampStepConfig,
        gate_decision: CollapseGateDecision | None = None,
    ) -> RampStepResult:
        """Apply global L2 norm clipping and update silicone-oil shelf ramp weights."""
        if config.program_version != state.program_version:
            raise StaleGenerationError(f"config version {config.program_version!r} != state {state.program_version!r}")

        active = state.pending_active_count
        if active <= 0:
            digest = self._compute_weights_digest(state.program_version, state.generation_id, state.step_index, state.ramp_weights)
            return RampStepResult(
                state.program_version, state.generation_id, state.step_index, 0,
                self.effective_learning_rate(state.step_index, config), 0.0, False,
                (0.0, 0.0, 0.0, 0.0), state.ramp_weights, state.last_ramp_c_per_min, digest, True,
            )

        mean_flux, mean_pressure, mean_thermal, mean_condenser = state.pending_sum_vec.to_float_tuple(divisor=active)
        raw_grad = (0.60 * mean_flux, -0.35 * mean_pressure, 0.025 * mean_thermal, -0.015 * mean_condenser)
        raw_norm = math.sqrt(sum(g * g for g in raw_grad))

        clipped = config.max_grad_norm > 0.0 and raw_norm > config.max_grad_norm
        scale = (config.max_grad_norm / raw_norm) if clipped else 1.0
        applied_grad = (raw_grad[0] * scale, raw_grad[1] * scale, raw_grad[2] * scale, raw_grad[3] * scale)

        lr = self.effective_learning_rate(state.step_index, config)
        if gate_decision is not None and gate_decision.gate_alert_level == "critical":
            lr *= max(0.0, min(1.0, config.collapse_dampening))

        updated = (
            state.ramp_weights[0] + lr * applied_grad[0],
            state.ramp_weights[1] + lr * applied_grad[1],
            state.ramp_weights[2] + lr * applied_grad[2],
            state.ramp_weights[3] + lr * applied_grad[3],
        )
        raw_ramp = 0.12 + 0.18 * updated[0] + 0.06 * updated[1] + 0.02 * updated[2] + 0.01 * updated[3]
        if gate_decision is not None and gate_decision.max_collapse_drift_c > 0.0:
            raw_ramp -= 0.12 * gate_decision.max_collapse_drift_c
        clamped_ramp = max(config.min_ramp_c_per_min, min(config.max_ramp_c_per_min, raw_ramp))

        state.ramp_weights = updated
        state.step_index += 1
        state.pending_sum_vec = FixedPointVec()
        state.pending_active_count = 0
        state.pending_micro_batches = 0
        state.last_ramp_c_per_min = clamped_ramp

        digest = self._compute_weights_digest(state.program_version, state.generation_id, state.step_index, updated)
        return RampStepResult(
            state.program_version, state.generation_id, state.step_index, active,
            lr, raw_norm, clipped, applied_grad, updated, clamped_ramp, digest, False,
        )

    def switch_generation(
        self, state: RampAccumulatorState, new_program_version: str, new_generation_id: int,
        reset_weights: bool = True, restored_weights: tuple[float, float, float, float] | None = None,
        restored_step_index: int = 0,
    ) -> GenerationResetEvent:
        """Isolate stale pending micro-batch gradients on version change or rollback."""
        event = GenerationResetEvent(
            state.program_version, state.generation_id, new_program_version, new_generation_id,
            state.pending_active_count, state.pending_micro_batches,
        )
        state.program_version = new_program_version
        state.generation_id = new_generation_id
        state.pending_sum_vec = FixedPointVec()
        state.pending_active_count = 0
        state.pending_micro_batches = 0
        if restored_weights is not None:
            state.ramp_weights = restored_weights
            state.step_index = restored_step_index
        elif reset_weights:
            state.ramp_weights = self.DEFAULT_WEIGHTS
            state.step_index = 0
        return event
