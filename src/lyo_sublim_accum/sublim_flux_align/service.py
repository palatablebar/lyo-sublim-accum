"""Shifted-anchor scaling and moment merging for lyophilizer sublimation telemetry."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from ..vial_shelf_intake.models import CanonicalShelfRecord
from .models import (
    AlignedFluxBatch,
    AlignedFluxFrame,
    ChannelMomentState,
    FluxAlignSpec,
)


class SublimFluxAlignService:
    """Centers high-baseline sublimation flux and chamber pressure safely."""

    def compute_channel_moments(self, values: Iterable[float]) -> ChannelMomentState:
        """Compute shifted-anchor mean and M2 to prevent large-offset cancellation."""
        count = 0
        anchor = 0.0
        mean_offset = 0.0
        m2 = 0.0

        for raw in values:
            val = float(raw)
            if not math.isfinite(val):
                continue
            if count == 0:
                anchor = val
                count = 1
                mean_offset = 0.0
                m2 = 0.0
                continue
            shifted = val - anchor
            count += 1
            delta = shifted - mean_offset
            mean_offset += delta / float(count)
            delta2 = shifted - mean_offset
            m2 += delta * delta2

        return ChannelMomentState(
            count=count,
            anchor=anchor,
            mean_offset=mean_offset,
            m2=max(0.0, m2),
        )

    def merge_channel_moments(
        self,
        left: ChannelMomentState,
        right: ChannelMomentState,
    ) -> ChannelMomentState:
        """Associatively combine two shifted-anchor channel states without precision loss."""
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        unified_anchor = min(left.anchor, right.anchor)
        left_mu = (left.anchor - unified_anchor) + left.mean_offset
        right_mu = (right.anchor - unified_anchor) + right.mean_offset

        total_count = left.count + right.count
        diff = right_mu - left_mu
        merged_offset = left_mu + diff * (float(right.count) / float(total_count))
        cross_term = (diff * diff) * (
            (float(left.count) * float(right.count)) / float(total_count)
        )
        merged_m2 = max(0.0, left.m2 + right.m2 + cross_term)

        return ChannelMomentState(
            count=total_count,
            anchor=unified_anchor,
            mean_offset=merged_offset,
            m2=merged_m2,
        )

    def safe_zscore(
        self,
        value: float,
        moments: ChannelMomentState,
        spec: FluxAlignSpec,
    ) -> tuple[float, bool]:
        """Standardize a channel value with zero-variance and finite clipping guards."""
        if moments.count == 0:
            return 0.0, True
        var = moments.variance
        if var <= spec.min_variance_floor:
            return 0.0, True
        std = math.sqrt(var)
        shifted_delta = (value - moments.anchor) - moments.mean_offset
        z_val = shifted_delta / std
        clipped = max(-spec.z_clip_limit, min(spec.z_clip_limit, z_val))
        return clipped, False

    def align_record(
        self,
        record: CanonicalShelfRecord,
        spec: FluxAlignSpec,
        flux_moments: ChannelMomentState | None = None,
        pressure_moments: ChannelMomentState | None = None,
    ) -> tuple[AlignedFluxFrame, bool]:
        """Align a single canonical shelf record using versioned physical baselines."""
        if not record.active_mask or record.is_retraction:
            return (
                AlignedFluxFrame(
                    record=record,
                    program_version=spec.program_version,
                    active_mask=False,
                    centered_flux=0.0,
                    centered_pressure=0.0,
                    thermal_drive_c=0.0,
                    condenser_delta_c=0.0,
                    flux_zscore=0.0,
                    pressure_zscore=0.0,
                ),
                False,
            )

        sample = record.sample
        flux_denom = max(spec.flux_scale_gm2h, math.sqrt(spec.min_variance_floor))
        pressure_denom = max(spec.pressure_scale_pa, math.sqrt(spec.min_variance_floor))

        centered_flux = (sample.sublim_flux_gm2h - spec.flux_baseline_gm2h) / flux_denom
        centered_pressure = (sample.chamber_pa - spec.pressure_baseline_pa) / pressure_denom
        thermal_drive_c = sample.shelf_inlet_c - sample.product_temp_c
        condenser_delta_c = sample.product_temp_c - sample.condenser_temp_c

        zero_var_hit = False
        if flux_moments is not None and flux_moments.count > 0:
            flux_z, z_flux_guard = self.safe_zscore(sample.sublim_flux_gm2h, flux_moments, spec)
            zero_var_hit = zero_var_hit or z_flux_guard
        else:
            flux_z = max(-spec.z_clip_limit, min(spec.z_clip_limit, centered_flux))

        if pressure_moments is not None and pressure_moments.count > 0:
            pressure_z, z_p_guard = self.safe_zscore(sample.chamber_pa, pressure_moments, spec)
            zero_var_hit = zero_var_hit or z_p_guard
        else:
            pressure_z = max(-spec.z_clip_limit, min(spec.z_clip_limit, centered_pressure))

        return (
            AlignedFluxFrame(
                record=record,
                program_version=spec.program_version,
                active_mask=True,
                centered_flux=centered_flux,
                centered_pressure=centered_pressure,
                thermal_drive_c=thermal_drive_c,
                condenser_delta_c=condenser_delta_c,
                flux_zscore=flux_z,
                pressure_zscore=pressure_z,
            ),
            zero_var_hit,
        )

    def align_batch(
        self,
        records: Sequence[CanonicalShelfRecord],
        spec: FluxAlignSpec,
        reference_flux_moments: ChannelMomentState | None = None,
        reference_pressure_moments: ChannelMomentState | None = None,
    ) -> AlignedFluxBatch:
        """Align a batch of shelf records while recording shifted channel moments."""
        active_recs = [r for r in records if r.active_mask and not r.is_retraction]
        flux_moments = (
            reference_flux_moments
            if reference_flux_moments is not None
            else self.compute_channel_moments(r.sample.sublim_flux_gm2h for r in active_recs)
        )
        pressure_moments = (
            reference_pressure_moments
            if reference_pressure_moments is not None
            else self.compute_channel_moments(r.sample.chamber_pa for r in active_recs)
        )

        if not active_recs:
            masked_frames = tuple(self.align_record(rec, spec)[0] for rec in records)
            return AlignedFluxBatch(
                program_version=spec.program_version,
                frames=masked_frames,
                flux_moments=flux_moments,
                pressure_moments=pressure_moments,
                zero_variance_guarded=True,
                empty_batch_guarded=True,
            )

        aligned_frames: list[AlignedFluxFrame] = []
        any_zero_var = False
        for rec in records:
            frame, guarded = self.align_record(
                rec,
                spec,
                flux_moments=reference_flux_moments,
                pressure_moments=reference_pressure_moments,
            )
            aligned_frames.append(frame)
            any_zero_var = any_zero_var or guarded

        if flux_moments.variance <= spec.min_variance_floor or pressure_moments.variance <= spec.min_variance_floor:
            any_zero_var = True

        return AlignedFluxBatch(
            program_version=spec.program_version,
            frames=tuple(aligned_frames),
            flux_moments=flux_moments,
            pressure_moments=pressure_moments,
            zero_variance_guarded=any_zero_var,
            empty_batch_guarded=False,
        )
