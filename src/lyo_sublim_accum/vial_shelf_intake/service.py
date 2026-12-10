"""Causal intake filtering, masking, and canonical ordering for shelf telemetry."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .models import (
    CanonicalShelfRecord,
    IntakeBatchResult,
    IntakeWatermarkPolicy,
    VialShelfSample,
)


class VialShelfIntakeService:
    """Enforces causal watermark fences, zero-contribution masks, and canonical order."""

    def canonical_key(self, sample: VialShelfSample) -> tuple[int, int, str, str]:
        """Build a total ordering key independent of arrival order or shard layout."""
        return (
            int(sample.event_ts_ms),
            int(sample.shelf_idx),
            str(sample.vial_zone),
            str(sample.sample_id),
        )

    def evaluate_mask(
        self,
        sample: VialShelfSample,
        policy: IntakeWatermarkPolicy,
    ) -> tuple[bool, str]:
        """Determine whether a telemetry reading contributes to numerical reductions."""
        if sample.is_padding:
            return False, "padding_frame"
        if sample.is_empty_shelf:
            return False, "empty_shelf"
        if sample.is_test_vial:
            return False, "test_vial"
        if sample.shelf_idx < 0:
            return False, "invalid_shelf_index"
        numeric_fields = (
            sample.chamber_pa,
            sample.sublim_flux_gm2h,
            sample.product_temp_c,
            sample.shelf_inlet_c,
            sample.condenser_temp_c,
        )
        for val in numeric_fields:
            if not math.isfinite(val):
                return False, "non_finite_reading"
            if math.isclose(val, policy.missing_sentinel, abs_tol=1e-9):
                return False, "missing_sentinel"
        if sample.chamber_pa < policy.min_chamber_pa or sample.chamber_pa > policy.max_chamber_pa:
            return False, "chamber_pressure_out_of_range"
        return True, "active"

    def ingest(
        self,
        samples: Iterable[VialShelfSample],
        policy: IntakeWatermarkPolicy,
    ) -> IntakeBatchResult:
        """Apply causal watermark cutoff, deduplicate within batch, mask, and sort."""
        future_ids: list[str] = []
        retraction_ids: list[str] = []
        accepted: list[CanonicalShelfRecord] = []
        seen_keys: set[tuple[str, bool]] = set()
        dedup_dropped = 0

        raw_list = list(samples)
        raw_list.sort(key=lambda item: (self.canonical_key(item), bool(item.retract)))

        for sample in raw_list:
            if sample.event_ts_ms > policy.watermark_ms:
                future_ids.append(sample.sample_id)
                continue

            dedup_token = (sample.sample_id, bool(sample.retract))
            if dedup_token in seen_keys:
                dedup_dropped += 1
                continue
            seen_keys.add(dedup_token)

            order_key = self.canonical_key(sample)
            if sample.retract:
                if policy.allow_retractions:
                    retraction_ids.append(sample.sample_id)
                    accepted.append(
                        CanonicalShelfRecord(
                            sample=sample,
                            active_mask=False,
                            mask_reason="late_retraction",
                            canonical_order=order_key,
                            is_retraction=True,
                        )
                    )
                continue

            is_active, reason = self.evaluate_mask(sample, policy)
            accepted.append(
                CanonicalShelfRecord(
                    sample=sample,
                    active_mask=is_active,
                    mask_reason=reason,
                    canonical_order=order_key,
                    is_retraction=False,
                )
            )

        accepted.sort(key=lambda rec: (rec.canonical_order, rec.is_retraction))
        future_ids.sort()
        retraction_ids.sort()

        active_count = sum(1 for rec in accepted if rec.active_mask and not rec.is_retraction)
        masked_count = sum(1 for rec in accepted if (not rec.active_mask) and not rec.is_retraction)

        return IntakeBatchResult(
            watermark_ms=policy.watermark_ms,
            program_version=policy.program_version,
            records=tuple(accepted),
            retraction_ids=tuple(retraction_ids),
            future_quarantined_ids=tuple(future_ids),
            active_count=active_count,
            masked_count=masked_count,
            dedup_dropped_count=dedup_dropped,
        )

    def partition_by_shard(
        self,
        records: Sequence[CanonicalShelfRecord],
    ) -> dict[str, tuple[CanonicalShelfRecord, ...]]:
        """Group canonical records by condenser shard while preserving canonical order."""
        grouped: dict[str, list[CanonicalShelfRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.sample.shard_id, []).append(rec)
        return {
            shard_id: tuple(sorted(items, key=lambda r: (r.canonical_order, r.is_retraction)))
            for shard_id, items in sorted(grouped.items())
        }

    def split_micro_batches(
        self,
        records: Sequence[CanonicalShelfRecord],
        micro_batch_size: int,
    ) -> tuple[tuple[CanonicalShelfRecord, ...], ...]:
        """Slice canonical records into fixed-width micro-batches."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if not records:
            return ()
        chunks: list[tuple[CanonicalShelfRecord, ...]] = []
        for idx in range(0, len(records), micro_batch_size):
            chunks.append(tuple(records[idx : idx + micro_batch_size]))
        return tuple(chunks)

    def pad_to_width(
        self,
        samples: Sequence[VialShelfSample],
        target_width: int,
        watermark_ms: int,
    ) -> list[VialShelfSample]:
        """Append explicitly masked padding frames up to target_width."""
        padded = list(samples)
        pad_idx = 0
        while len(padded) < target_width:
            padded.append(
                VialShelfSample(
                    sample_id=f"pad-frame-{pad_idx:04d}",
                    chamber_id="LYO-PAD",
                    shelf_idx=0,
                    vial_zone="padding",
                    event_ts_ms=watermark_ms,
                    chamber_pa=15.0,
                    sublim_flux_gm2h=999_999.0,
                    product_temp_c=45.0,
                    shelf_inlet_c=60.0,
                    condenser_temp_c=-20.0,
                    is_padding=True,
                    shard_id="pad-shard",
                )
            )
            pad_idx += 1
        return padded
