"""Exact 10^9 fixed-point multi-shard reduction and retraction service."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Iterable, Sequence

from ..sublim_flux_align.models import AlignedFluxFrame
from .models import (
    FIXED_SCALE,
    FixedPointVec,
    RetractionResult,
    ShardAccumulatorState,
    ShardReductionReport,
    VersionMismatchError,
)

_SCALE_DECIMAL = Decimal(FIXED_SCALE)
_MAX_ABS_QUANT_FLOAT = 1e12


class CondenserShardSumService:
    """Performs bit-exact batch/order/shard-invariant reductions via 10^9 fixed-point math."""

    def quantize_scalar(self, value: float) -> int:
        """Convert a finite float to an exact 10^9 scaled integer using half-even rounding."""
        if not math.isfinite(value):
            return 0
        clamped = max(-_MAX_ABS_QUANT_FLOAT, min(_MAX_ABS_QUANT_FLOAT, float(value)))
        scaled = (Decimal.from_float(clamped) * _SCALE_DECIMAL).quantize(
            Decimal("1"),
            rounding=ROUND_HALF_EVEN,
        )
        return int(scaled)

    def quantize_frame(self, frame: AlignedFluxFrame) -> FixedPointVec:
        """Map an aligned shelf frame into a 4-channel scaled integer vector."""
        if not frame.active_mask:
            return FixedPointVec()
        flux, pressure, thermal, condenser = frame.feature_vector()
        return FixedPointVec(
            flux_q=self.quantize_scalar(flux),
            pressure_q=self.quantize_scalar(pressure),
            thermal_q=self.quantize_scalar(thermal),
            condenser_q=self.quantize_scalar(condenser),
        )

    def create_state(
        self,
        program_version: str = "lyo-v1",
        generation_id: int = 1,
        max_ledger_entries: int = 4096,
    ) -> ShardAccumulatorState:
        """Initialize an empty fixed-point accumulator bound to a program generation."""
        return ShardAccumulatorState(
            program_version=program_version,
            generation_id=generation_id,
            max_ledger_entries=max(0, int(max_ledger_entries)),
        )

    def apply_frames(
        self,
        state: ShardAccumulatorState,
        frames: Iterable[AlignedFluxFrame],
        isolated_sample_ids: set[str] | frozenset[str] = frozenset(),
        track_ledger: bool = True,
    ) -> ShardAccumulatorState:
        """Fold aligned frames into the fixed-point accumulator with zero-mask isolation."""
        for frame in frames:
            if frame.program_version != state.program_version:
                raise VersionMismatchError(
                    f"frame version {frame.program_version!r} != accumulator {state.program_version!r}"
                )
            if not frame.active_mask or frame.sample_id in isolated_sample_ids:
                state.masked_count += 1
                continue

            if track_ledger and frame.sample_id in state.applied_ledger:
                continue

            q_vec = self.quantize_frame(frame)
            state.sum_vec = state.sum_vec.add(q_vec)
            state.active_count += 1
            shard_id = frame.shard_id
            state.shard_active_counts[shard_id] = state.shard_active_counts.get(shard_id, 0) + 1

            if track_ledger and state.max_ledger_entries > 0:
                if len(state.applied_ledger) >= state.max_ledger_entries:
                    oldest_key = next(iter(state.applied_ledger))
                    state.applied_ledger.pop(oldest_key, None)
                state.applied_ledger[frame.sample_id] = (shard_id, q_vec)

        return state

    def apply_retractions(
        self,
        state: ShardAccumulatorState,
        sample_ids: Sequence[str],
    ) -> RetractionResult:
        """Subtract previously committed sample contributions without floating residual."""
        retracted: list[str] = []
        missing: list[str] = []

        for sample_id in sorted(set(sample_ids)):
            entry = state.applied_ledger.pop(sample_id, None)
            if entry is None:
                missing.append(sample_id)
                continue
            shard_id, q_vec = entry
            state.sum_vec = state.sum_vec.sub(q_vec)
            state.active_count = max(0, state.active_count - 1)
            state.retracted_count += 1
            prev_shard_cnt = state.shard_active_counts.get(shard_id, 0)
            if prev_shard_cnt <= 1:
                state.shard_active_counts.pop(shard_id, None)
            else:
                state.shard_active_counts[shard_id] = prev_shard_cnt - 1
            retracted.append(sample_id)

        return RetractionResult(
            retracted_ids=tuple(retracted),
            missing_ids=tuple(missing),
            retracted_count=len(retracted),
        )

    def merge_states(
        self,
        states: Sequence[ShardAccumulatorState],
        program_version: str | None = None,
        generation_id: int | None = None,
    ) -> ShardAccumulatorState:
        """Associatively combine multiple shard states into one exact global state."""
        if not states:
            return self.create_state(
                program_version=program_version or "lyo-v1",
                generation_id=generation_id or 1,
            )

        base_ver = program_version or states[0].program_version
        base_gen = generation_id if generation_id is not None else states[0].generation_id
        merged = self.create_state(
            program_version=base_ver,
            generation_id=base_gen,
            max_ledger_entries=max(st.max_ledger_entries for st in states),
        )

        for st in states:
            if st.program_version != base_ver or st.generation_id != base_gen:
                raise VersionMismatchError(
                    f"cannot merge ({st.program_version}, gen={st.generation_id}) "
                    f"into ({base_ver}, gen={base_gen})"
                )
            merged.sum_vec = merged.sum_vec.add(st.sum_vec)
            merged.active_count += st.active_count
            merged.masked_count += st.masked_count
            merged.retracted_count += st.retracted_count
            for shard_id, cnt in st.shard_active_counts.items():
                merged.shard_active_counts[shard_id] = (
                    merged.shard_active_counts.get(shard_id, 0) + cnt
                )
            if merged.max_ledger_entries > 0:
                for sample_id in sorted(st.applied_ledger.keys()):
                    if len(merged.applied_ledger) >= merged.max_ledger_entries:
                        oldest_key = next(iter(merged.applied_ledger))
                        merged.applied_ledger.pop(oldest_key, None)
                    merged.applied_ledger[sample_id] = st.applied_ledger[sample_id]

        return merged

    def compute_digest(self, state: ShardAccumulatorState) -> str:
        """Compute a canonical SHA-256 digest from exact fixed-point sums and counts."""
        payload = {
            "program_version": state.program_version,
            "generation_id": state.generation_id,
            "active_count": state.active_count,
            "retracted_count": state.retracted_count,
            "sum_vec": list(state.sum_vec.as_int_tuple()),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:24]

    def finalize_report(self, state: ShardAccumulatorState) -> ShardReductionReport:
        """Convert exact integer accumulators into deterministic mean floats and digest."""
        mean_flux, mean_pressure, mean_thermal, mean_condenser = state.sum_vec.to_float_tuple(
            divisor=state.active_count
        )
        return ShardReductionReport(
            program_version=state.program_version,
            generation_id=state.generation_id,
            active_count=state.active_count,
            masked_count=state.masked_count,
            retracted_count=state.retracted_count,
            mean_flux=mean_flux,
            mean_pressure=mean_pressure,
            mean_thermal_drive=mean_thermal,
            mean_condenser_delta=mean_condenser,
            sum_vec=state.sum_vec,
            shard_active_counts=dict(sorted(state.shard_active_counts.items())),
            digest_hex=self.compute_digest(state),
        )
