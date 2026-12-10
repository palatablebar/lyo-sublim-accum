"""Unit tests for sublim_parity_probe five-mode equivalence and streaming memory benchmark."""

from __future__ import annotations

import unittest

from lyo_sublim_accum.collapse_risk_gate import CollapseGateConfig
from lyo_sublim_accum.shelf_ramp_step import RampStepConfig
from lyo_sublim_accum.sublim_flux_align import FluxAlignSpec
from lyo_sublim_accum.sublim_parity_probe import (
    SublimParityProbeService,
    SyntheticWorkloadSpec,
)
from lyo_sublim_accum.vial_shelf_intake import IntakeWatermarkPolicy


class TestSublimParityProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = SublimParityProbeService()

    def test_synthetic_workload_is_deterministic_and_diverse(self) -> None:
        spec = SyntheticWorkloadSpec(sample_count=30, seed=9912)
        a = self.probe.generate_synthetic_samples(spec)
        b = self.probe.generate_synthetic_samples(spec)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 30)
        self.assertTrue(any(s.is_empty_shelf for s in a))
        self.assertTrue(any(s.event_ts_ms > spec.watermark_ms for s in a))

    def test_five_mode_plus_padded_parity_exact_match(self) -> None:
        spec = SyntheticWorkloadSpec(sample_count=32, seed=9912)
        samples = self.probe.generate_synthetic_samples(spec)
        report = self.probe.verify_five_mode_parity(
            samples=samples,
            policy=IntakeWatermarkPolicy(watermark_ms=spec.watermark_ms),
            align_spec=FluxAlignSpec(),
            gate_cfg=CollapseGateConfig(),
            ramp_cfg=RampStepConfig(),
            micro_batch_size=4,
            seed=9912,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_match)
        self.assertLessEqual(report.max_abs_diff, 1e-12)
        self.assertEqual(len(report.outcomes), 6)

    def test_five_mode_parity_holds_under_high_baseline_offset(self) -> None:
        offset = 1e8
        spec = SyntheticWorkloadSpec(sample_count=24, seed=404, high_baseline_offset=offset)
        samples = self.probe.generate_synthetic_samples(spec)
        report = self.probe.verify_five_mode_parity(
            samples=samples,
            policy=IntakeWatermarkPolicy(watermark_ms=spec.watermark_ms),
            align_spec=FluxAlignSpec(flux_baseline_gm2h=offset + 420.0),
            gate_cfg=CollapseGateConfig(),
            ramp_cfg=RampStepConfig(),
            micro_batch_size=3,
            seed=404,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_five_mode_parity_with_program_v2_tight_collapse_gate(self) -> None:
        spec = SyntheticWorkloadSpec(sample_count=28, seed=77, program_version="lyo-v2")
        samples = self.probe.generate_synthetic_samples(spec)
        report = self.probe.verify_five_mode_parity(
            samples=samples,
            policy=IntakeWatermarkPolicy(watermark_ms=spec.watermark_ms, program_version="lyo-v2"),
            align_spec=FluxAlignSpec(program_version="lyo-v2", flux_baseline_gm2h=385.0),
            gate_cfg=CollapseGateConfig(program_version="lyo-v2", collapse_limit_c=-27.5),
            ramp_cfg=RampStepConfig(program_version="lyo-v2", ramp_lr=0.05, max_grad_norm=1.8),
            micro_batch_size=5,
            seed=77,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_match)

    def test_streaming_benchmark_reports_bounded_memory_and_throughput(self) -> None:
        small = self.probe.run_streaming_benchmark(total_items=60, batches=4, seed=101)
        larger = self.probe.run_streaming_benchmark(total_items=180, batches=12, seed=101)
        self.assertEqual(small.total_items, 60)
        self.assertEqual(larger.total_items, 180)
        self.assertGreater(larger.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(larger.p95_batch_ms, 0.0)
        self.assertLess(larger.peak_memory_kb, max(512.0, small.peak_memory_kb * 4.0))

    def test_report_serialization_contains_expected_keys(self) -> None:
        rep = self.probe.run_streaming_benchmark(total_items=40, batches=2, seed=5)
        payload = rep.to_dict()
        self.assertIn("throughput_items_per_sec", payload)
        self.assertIn("peak_memory_kb", payload)
        self.assertIn("final_digest", payload)


if __name__ == "__main__":
    unittest.main()
