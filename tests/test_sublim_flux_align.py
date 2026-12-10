"""Unit tests for sublim_flux_align high-baseline centering and moment merging."""

from __future__ import annotations

import math
import unittest

from lyo_sublim_accum.sublim_flux_align import (
    FluxAlignSpec,
    SublimFluxAlignService,
)
from lyo_sublim_accum.vial_shelf_intake import (
    IntakeWatermarkPolicy,
    VialShelfIntakeService,
    VialShelfSample,
)


def _make_records(flux_values: list[float], pa_values: list[float] | None = None):
    intake = VialShelfIntakeService()
    pa_list = pa_values if pa_values is not None else [18.0 + 0.1 * i for i in range(len(flux_values))]
    samples = [
        VialShelfSample(
            sample_id=f"f-{idx:03d}",
            chamber_id="LYO-01",
            shelf_idx=idx % 4,
            vial_zone="center",
            event_ts_ms=10_000 + idx * 100,
            chamber_pa=pa_list[idx],
            sublim_flux_gm2h=flux,
            product_temp_c=-26.0,
            shelf_inlet_c=-10.0,
            condenser_temp_c=-62.0,
        )
        for idx, flux in enumerate(flux_values)
    ]
    return intake.ingest(samples, IntakeWatermarkPolicy(watermark_ms=50_000)).records


class TestSublimFluxAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SublimFluxAlignService()

    def test_large_offset_avoids_catastrophic_cancellation(self) -> None:
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0]
        offset = 1e9
        high_vals = [offset + d for d in deltas]
        moments_low = self.svc.compute_channel_moments(deltas)
        moments_high = self.svc.compute_channel_moments(high_vals)
        self.assertAlmostEqual(moments_high.variance, moments_low.variance, places=9)
        self.assertAlmostEqual(moments_high.std, math.sqrt(2.0), places=9)
        self.assertGreater(moments_high.variance, 0.0)

    def test_associative_moment_merge_matches_full_batch_under_high_offset(self) -> None:
        offset = 1e9
        vals = [offset + 0.25 * (i % 7) + 0.01 * i for i in range(18)]
        full = self.svc.compute_channel_moments(vals)
        part_a = self.svc.compute_channel_moments(vals[:5])
        part_b = self.svc.compute_channel_moments(vals[5:12])
        part_c = self.svc.compute_channel_moments(vals[12:])
        merged = self.svc.merge_channel_moments(
            self.svc.merge_channel_moments(part_a, part_b),
            part_c,
        )
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=9)
        self.assertAlmostEqual(merged.variance, full.variance, places=9)

    def test_zero_variance_guard_prevents_division_by_zero(self) -> None:
        records = _make_records([420.0, 420.0, 420.0], [18.0, 18.0, 18.0])
        spec = FluxAlignSpec(program_version="lyo-v1")
        moments = self.svc.compute_channel_moments([420.0, 420.0, 420.0])
        z_val, guarded = self.svc.safe_zscore(420.0, moments, spec)
        self.assertTrue(guarded)
        self.assertEqual(z_val, 0.0)

        aligned = self.svc.align_batch(records, spec, reference_flux_moments=moments)
        self.assertTrue(aligned.zero_variance_guarded)
        for frame in aligned.frames:
            self.assertTrue(math.isfinite(frame.flux_zscore))
            self.assertEqual(frame.flux_zscore, 0.0)

    def test_empty_and_all_masked_batch_guard(self) -> None:
        intake = VialShelfIntakeService()
        masked_samples = [
            VialShelfSample(
                sample_id="pad-1",
                chamber_id="LYO-01",
                shelf_idx=0,
                vial_zone="padding",
                event_ts_ms=10_000,
                chamber_pa=18.0,
                sublim_flux_gm2h=420.0,
                product_temp_c=-26.0,
                shelf_inlet_c=-10.0,
                condenser_temp_c=-62.0,
                is_empty_shelf=True,
            )
        ]
        recs = intake.ingest(masked_samples, IntakeWatermarkPolicy(watermark_ms=20_000)).records
        aligned = self.svc.align_batch(recs, FluxAlignSpec())
        self.assertTrue(aligned.empty_batch_guarded)
        self.assertTrue(aligned.zero_variance_guarded)
        self.assertEqual(aligned.frames[0].feature_vector(), (0.0, 0.0, 0.0, 0.0))

    def test_program_version_baseline_propagates_to_centered_flux(self) -> None:
        records = _make_records([420.0, 440.0])
        aligned_v1 = self.svc.align_batch(
            records, FluxAlignSpec(program_version="lyo-v1", flux_baseline_gm2h=420.0)
        )
        aligned_v2 = self.svc.align_batch(
            records, FluxAlignSpec(program_version="lyo-v2", flux_baseline_gm2h=385.0)
        )
        self.assertEqual(aligned_v1.program_version, "lyo-v1")
        self.assertEqual(aligned_v2.program_version, "lyo-v2")
        self.assertAlmostEqual(aligned_v1.frames[0].centered_flux, 0.0, places=9)
        self.assertGreater(aligned_v2.frames[0].centered_flux, 0.0)

    def test_single_vs_full_batch_alignment_identical_features(self) -> None:
        records = _make_records([400.0, 435.0, 460.0])
        spec = FluxAlignSpec(program_version="lyo-v1")
        full = self.svc.align_batch(records, spec)
        singles = [self.svc.align_batch([rec], spec).frames[0] for rec in records]
        for f_full, f_single in zip(full.frames, singles):
            self.assertEqual(f_full.feature_vector(), f_single.feature_vector())
            self.assertEqual(f_full.flux_zscore, f_single.flux_zscore)

    def test_z_clip_limit_bounds_extreme_outliers(self) -> None:
        records = _make_records([10_000.0])
        spec = FluxAlignSpec(z_clip_limit=6.0)
        aligned = self.svc.align_batch(records, spec)
        self.assertEqual(aligned.frames[0].flux_zscore, 6.0)


if __name__ == "__main__":
    unittest.main()
