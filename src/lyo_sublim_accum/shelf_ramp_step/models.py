"""Data contracts for shelf ramp slope gradient micro-batch accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..condenser_shard_sum.models import FixedPointVec


class StaleGenerationError(RuntimeError):
    """Raised when a micro-batch targets a superseded program version or generation."""


@dataclass(frozen=True)
class RampStepConfig:
    """Versioned step rate, norm clipping, and thermal fluid ramp bounds."""

    program_version: str = "lyo-v1"
    ramp_lr: float = 0.08
    decay_rate: float = 0.05
    min_lr: float = 0.005
    max_grad_norm: float = 2.5
    min_ramp_c_per_min: float = -0.35
    max_ramp_c_per_min: float = 0.65
    collapse_dampening: float = 0.5


@dataclass
class RampAccumulatorState:
    """Mutable fixed-point gradient accumulator isolated by program generation."""

    program_version: str = "lyo-v1"
    generation_id: int = 1
    step_index: int = 0
    ramp_weights: tuple[float, float, float, float] = (0.25, -0.10, 0.04, -0.02)
    pending_sum_vec: FixedPointVec = field(default_factory=FixedPointVec)
    pending_active_count: int = 0
    pending_micro_batches: int = 0
    last_ramp_c_per_min: float = 0.15

    def to_serializable(self) -> dict[str, Any]:
        return {
            "program_version": self.program_version,
            "generation_id": self.generation_id,
            "step_index": self.step_index,
            "ramp_weights": list(self.ramp_weights),
            "pending_sum_vec": self.pending_sum_vec.to_dict(),
            "pending_active_count": self.pending_active_count,
            "pending_micro_batches": self.pending_micro_batches,
            "last_ramp_c_per_min": self.last_ramp_c_per_min,
        }

    @classmethod
    def from_serializable(cls, raw: dict[str, Any]) -> RampAccumulatorState:
        weights_raw = list(raw.get("ramp_weights", [0.25, -0.10, 0.04, -0.02]))
        if len(weights_raw) != 4:
            weights_raw = [0.25, -0.10, 0.04, -0.02]
        return cls(
            program_version=str(raw.get("program_version", "lyo-v1")),
            generation_id=int(raw.get("generation_id", 1)),
            step_index=int(raw.get("step_index", 0)),
            ramp_weights=(
                float(weights_raw[0]),
                float(weights_raw[1]),
                float(weights_raw[2]),
                float(weights_raw[3]),
            ),
            pending_sum_vec=FixedPointVec.from_dict(raw.get("pending_sum_vec", {})),
            pending_active_count=int(raw.get("pending_active_count", 0)),
            pending_micro_batches=int(raw.get("pending_micro_batches", 0)),
            last_ramp_c_per_min=float(raw.get("last_ramp_c_per_min", 0.15)),
        )


@dataclass(frozen=True)
class RampStepResult:
    """Deterministic outcome of applying one global clipped gradient step."""

    program_version: str
    generation_id: int
    step_index: int
    active_samples: int
    effective_lr: float
    raw_grad_norm: float
    clipped: bool
    applied_gradient: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]
    recommended_ramp_c_per_min: float
    weights_digest: str
    skipped_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_version": self.program_version,
            "generation_id": self.generation_id,
            "step_index": self.step_index,
            "active_samples": self.active_samples,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped": self.clipped,
            "applied_gradient": list(self.applied_gradient),
            "updated_weights": list(self.updated_weights),
            "recommended_ramp_c_per_min": self.recommended_ramp_c_per_min,
            "weights_digest": self.weights_digest,
            "skipped_empty": self.skipped_empty,
        }


@dataclass(frozen=True)
class GenerationResetEvent:
    """Audit record emitted when switching program versions or rolling back."""

    previous_version: str
    previous_generation: int
    new_version: str
    new_generation: int
    discarded_pending_samples: int
    discarded_micro_batches: int
