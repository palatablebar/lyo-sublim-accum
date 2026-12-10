"""Unit tests for collapse_risk_gate drift detection and stable risk normalization."""

from __future__ import annotations

import math
import unittest

from lyo_sublim_accum.collapse_risk_gate import (
    CollapseGateConfig,
    CollapseRiskGateService,
)
from lyo_sublim_accum.sublim_flux_align import FluxAlignSpec, SublimFluxAlignService
from lyo_sublim_accum.vial_shelf_intake import (
    IntakeWatermarkPolicy,
    VialShelfIntakeService,
    VialShelfSample,
)


def _frames_from_temps(temps: list[float], fluxes: list[float] | None = None, masked_idx: set[int] | None = None):
    masked_idx = masked_idx or set()
    fluxes = fluxes or [420.0] * len(temps)
    samples = [
        VialShelfSample(
            sample_id=f"c-{i:02d}",
            chamber_id="LYO-01",
            shelf_idx=i,
            vial_zone="center",
            event_ts_ms=10_000 + i * 100,
            chamber_pa=18.0,
            sublim_flux_gm2h=fluxes[i],
            product_temp_c=temp,
            shelf_inlet_c=-10.0,
            condenser_temp_c=-63.0,
            is_empty_shelf=(i in masked_idx),
        )
        for i, temp in enumerate(temps)
    ]
    intake = VialShelfIntakeService().ingest(samples, IntakeWatermarkPolicy(watermark_ms=50_000))
    return SublimFluxAlignService().align_batch(intake.records, FluxAlignSpec()).frames


class TestCollapseRiskGate(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CollapseRiskGateService()

    def test_extreme_positive_and_negative_logits_do_not_overflow_or_underflow(self) -> None:
        weights_pos, stats_pos, guarded_pos = self.svc.normalize_masked_logits(
            [1200.0, 1200.0, -1500.0],
            [True, True, True],
        )
        self.assertFalse(guarded_pos)
        self.assertAlmostEqual(sum(weights_pos), 1.0, places=12)
        self.assertAlmostEqual(weights_pos[0], 0.5, places=12)
        self.assertAlmostEqual(weights_pos[1], 0.5, places=12)
        self.assertEqual(stats_pos.max_logit, 1200.0)

        weights_neg, _, _ = self.svc.normalize_masked_logits(
            [-1500.0, -1501.0],
            [True, True],
        )
        self.assertAlmostEqual(sum(weights_neg), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) for w in weights_neg))

    def test_all_masked_logits_guarded_without_zero_division(self) -> None:
        weights, stats, guarded = self.svc.normalize_masked_logits(
            [500.0, -500.0, 0.0],
            [False, False, False],
        )
        self.assertTrue(guarded)
        self.assertEqual(weights, (0.0, 0.0, 0.0))
        self.assertEqual(stats.active_count, 0)

    def test_masked_slots_receive_exact_zero_weight(self) -> None:
        weights, _, guarded = self.svc.normalize_masked_logits(
            [10.0, 9999.0, 10.0],
            [True, False, True],
        )
        self.assertFalse(guarded)
        self.assertEqual(weights[1], 0.0)
        self.assertAlmostEqual(weights[0], 0.5, places=12)
        self.assertAlmostEqual(weights[2], 0.5, places=12)

    def test_cake_collapse_breach_isolates_affected_shelf(self) -> None:
        frames = _frames_from_temps([-28.0, -20.5, -27.0])
        cfg = CollapseGateConfig(program_version="lyo-v1", collapse_limit_c=-24.0, hard_collapse_tol_c=1.5)
        dec = self.svc.evaluate_batch(frames, cfg)
        self.assertEqual(dec.isolated_sample_ids, frozenset({"c-01"}))
        self.assertEqual(dec.isolated_shelf_indices, (1,))
        self.assertEqual(dec.gate_alert_level, "critical")
        self.assertAlmostEqual(dec.max_collapse_drift_c, 3.5, places=6)

    def test_program_version_threshold_changes_isolation_verdict(self) -> None:
        frames = _frames_from_temps([-25.2, -28.0])
        dec_v1 = self.svc.evaluate_batch(
            frames, CollapseGateConfig(program_version="lyo-v1", collapse_limit_c=-24.0, hard_collapse_tol_c=1.5)
        )
        dec_v2 = self.svc.evaluate_batch(
            frames, CollapseGateConfig(program_version="lyo-v2", collapse_limit_c=-27.5, hard_collapse_tol_c=1.5)
        )
        self.assertEqual(len(dec_v1.isolated_sample_ids), 0)
        self.assertEqual(dec_v2.isolated_sample_ids, frozenset({"c-00"}))

    def test_flux_outlier_shelf_isolated(self) -> None:
        frames = _frames_from_temps([-28.0, -28.0], fluxes=[420.0, 960.0])
        cfg = CollapseGateConfig(outlier_z_limit=4.0)
        dec = self.svc.evaluate_batch(frames, cfg)
        self.assertIn("c-01", dec.isolated_sample_ids)
        by_id = {a.sample_id: a for a in dec.assessments}
        self.assertEqual(by_id["c-01"].isolation_reason, "sublimation_flux_outlier")

    def test_merge_risk_partitions_matches_global_shifted_sum(self) -> None:
        logits = [850.0, 848.5, 851.0, 847.0]
        flags = [True, True, True, True]
        _, full_stats, _ = self.svc.normalize_masked_logits(logits, flags)
        _, p1, _ = self.svc.normalize_masked_logits(logits[:2], flags[:2])
        _, p2, _ = self.svc.normalize_masked_logits(logits[2:], flags[2:])
        merged = self.svc.merge_risk_partitions([p1, p2])
        self.assertEqual(merged.active_count, full_stats.active_count)
        self.assertEqual(merged.max_logit, full_stats.max_logit)
        self.assertAlmostEqual(merged.sum_exp_shifted, full_stats.sum_exp_shifted, places=11)


if __name__ == "__main__":
    unittest.main()
