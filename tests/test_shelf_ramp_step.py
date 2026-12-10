"""Unit tests for shelf_ramp_step fixed-point gradient accumulation and generation isolation."""

from __future__ import annotations

import math
import unittest

from lyo_sublim_accum.collapse_risk_gate import CollapseGateDecision
from lyo_sublim_accum.condenser_shard_sum import FIXED_SCALE, FixedPointVec
from lyo_sublim_accum.shelf_ramp_step import (
    RampAccumulatorState,
    RampStepConfig,
    ShelfRampStepService,
    StaleGenerationError,
)


class TestShelfRampStep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ShelfRampStepService()
        self.cfg = RampStepConfig(
            program_version="lyo-v1",
            ramp_lr=0.1,
            decay_rate=0.05,
            max_grad_norm=2.0,
        )

    def test_micro_batch_accumulation_matches_full_batch_after_global_clipping(self) -> None:
        vecs = [
            FixedPointVec(flux_q=6 * FIXED_SCALE, pressure_q=-4 * FIXED_SCALE, thermal_q=10 * FIXED_SCALE, condenser_q=5 * FIXED_SCALE),
            FixedPointVec(flux_q=2 * FIXED_SCALE, pressure_q=3 * FIXED_SCALE, thermal_q=8 * FIXED_SCALE, condenser_q=4 * FIXED_SCALE),
            FixedPointVec(flux_q=-1 * FIXED_SCALE, pressure_q=1 * FIXED_SCALE, thermal_q=6 * FIXED_SCALE, condenser_q=3 * FIXED_SCALE),
        ]

        st_micro = self.svc.create_state("lyo-v1", generation_id=1)
        for vec in vecs:
            self.svc.accumulate_micro_batch(st_micro, vec, 1, "lyo-v1", 1)
        res_micro = self.svc.finalize_step(st_micro, self.cfg)

        total_vec = vecs[0].add(vecs[1]).add(vecs[2])
        st_full = self.svc.create_state("lyo-v1", generation_id=1)
        self.svc.accumulate_micro_batch(st_full, total_vec, 3, "lyo-v1", 1)
        res_full = self.svc.finalize_step(st_full, self.cfg)

        self.assertEqual(res_micro.updated_weights, res_full.updated_weights)
        self.assertEqual(res_micro.applied_gradient, res_full.applied_gradient)
        self.assertEqual(res_micro.weights_digest, res_full.weights_digest)

    def test_global_norm_clipping_caps_gradient_norm(self) -> None:
        huge = FixedPointVec(
            flux_q=50 * FIXED_SCALE,
            pressure_q=-40 * FIXED_SCALE,
            thermal_q=20 * FIXED_SCALE,
            condenser_q=-10 * FIXED_SCALE,
        )
        st = self.svc.create_state("lyo-v1", generation_id=1)
        self.svc.accumulate_micro_batch(st, huge, 1, "lyo-v1", 1)
        res = self.svc.finalize_step(st, self.cfg)
        self.assertTrue(res.clipped)
        applied_norm = math.sqrt(sum(g * g for g in res.applied_gradient))
        self.assertAlmostEqual(applied_norm, self.cfg.max_grad_norm, places=9)

    def test_learning_rate_decay_schedule_monotonically_decreases_above_floor(self) -> None:
        lr0 = self.svc.effective_learning_rate(0, self.cfg)
        lr5 = self.svc.effective_learning_rate(5, self.cfg)
        lr500 = self.svc.effective_learning_rate(500, self.cfg)
        self.assertGreater(lr0, lr5)
        self.assertGreaterEqual(lr500, self.cfg.min_lr)

    def test_stale_version_or_generation_micro_batch_rejected(self) -> None:
        st = self.svc.create_state("lyo-v2", generation_id=3)
        vec = FixedPointVec(flux_q=FIXED_SCALE)
        with self.assertRaises(StaleGenerationError):
            self.svc.accumulate_micro_batch(st, vec, 1, "lyo-v1", 3)
        with self.assertRaises(StaleGenerationError):
            self.svc.accumulate_micro_batch(st, vec, 1, "lyo-v2", 2)

    def test_switch_generation_flushes_pending_stale_gradients(self) -> None:
        st = self.svc.create_state("lyo-v1", generation_id=1)
        self.svc.accumulate_micro_batch(st, FixedPointVec(flux_q=5 * FIXED_SCALE), 4, "lyo-v1", 1)
        ev = self.svc.switch_generation(st, new_program_version="lyo-v2", new_generation_id=2)
        self.assertEqual(ev.discarded_pending_samples, 4)
        self.assertEqual(ev.discarded_micro_batches, 1)
        self.assertEqual(st.pending_active_count, 0)
        self.assertEqual(st.pending_sum_vec, FixedPointVec())
        self.assertEqual(st.program_version, "lyo-v2")
        self.assertEqual(st.generation_id, 2)

    def test_critical_collapse_alert_dampens_ramp_step_rate(self) -> None:
        vec = FixedPointVec(flux_q=FIXED_SCALE, pressure_q=0, thermal_q=0, condenser_q=0)
        st_norm = self.svc.create_state("lyo-v1", generation_id=1)
        self.svc.accumulate_micro_batch(st_norm, vec, 1, "lyo-v1", 1)
        res_norm = self.svc.finalize_step(st_norm, self.cfg)

        st_crit = self.svc.create_state("lyo-v1", generation_id=1)
        self.svc.accumulate_micro_batch(st_crit, vec, 1, "lyo-v1", 1)
        crit_gate = CollapseGateDecision(
            program_version="lyo-v1",
            max_collapse_drift_c=2.5,
            gate_alert_level="critical",
        )
        res_crit = self.svc.finalize_step(st_crit, self.cfg, gate_decision=crit_gate)

        self.assertLess(res_crit.effective_lr, res_norm.effective_lr)
        self.assertLess(res_crit.recommended_ramp_c_per_min, res_norm.recommended_ramp_c_per_min)

    def test_empty_step_skips_update_and_state_roundtrips(self) -> None:
        st = self.svc.create_state("lyo-v1", generation_id=1)
        res = self.svc.finalize_step(st, self.cfg)
        self.assertTrue(res.skipped_empty)
        self.assertEqual(st.step_index, 0)
        restored = RampAccumulatorState.from_serializable(st.to_serializable())
        self.assertEqual(restored.ramp_weights, st.ramp_weights)


if __name__ == "__main__":
    unittest.main()
