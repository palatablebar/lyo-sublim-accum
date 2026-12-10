"""Unit tests for condenser_shard_sum fixed-point 10^9 reduction and retractions."""

from __future__ import annotations

import random
import unittest

from lyo_sublim_accum.condenser_shard_sum import (
    FIXED_SCALE,
    CondenserShardSumService,
    FixedPointVec,
    ShardAccumulatorState,
    VersionMismatchError,
)
from lyo_sublim_accum.sublim_flux_align import FluxAlignSpec, SublimFluxAlignService
from lyo_sublim_accum.vial_shelf_intake import (
    IntakeWatermarkPolicy,
    VialShelfIntakeService,
    VialShelfSample,
)


def _aligned_frames(count: int = 12, program_version: str = "lyo-v1", with_masked: bool = False):
    rng = random.Random(42)
    samples = []
    shards = ("cond-a", "cond-b", "cond-c")
    for idx in range(count):
        samples.append(
            VialShelfSample(
                sample_id=f"s-{idx:03d}",
                chamber_id="LYO-01",
                shelf_idx=idx % 6,
                vial_zone="center",
                event_ts_ms=10_000 + idx * 500,
                chamber_pa=16.0 + rng.uniform(-2.0, 3.0),
                sublim_flux_gm2h=410.0 + rng.uniform(-35.0, 45.0),
                product_temp_c=-27.0 + rng.uniform(-1.5, 1.5),
                shelf_inlet_c=-11.0,
                condenser_temp_c=-63.0,
                is_empty_shelf=(with_masked and idx % 4 == 0),
                shard_id=shards[idx % 3],
                program_version=program_version,
            )
        )
    intake = VialShelfIntakeService().ingest(
        samples, IntakeWatermarkPolicy(watermark_ms=99_999, program_version=program_version)
    )
    return SublimFluxAlignService().align_batch(
        intake.records, FluxAlignSpec(program_version=program_version)
    ).frames


class TestCondenserShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CondenserShardSumService()

    def test_fixed_scale_quantization_is_exact_integer(self) -> None:
        self.assertEqual(FIXED_SCALE, 10**9)
        q = self.svc.quantize_scalar(0.123456789)
        self.assertEqual(q, 123_456_789)
        self.assertEqual(self.svc.quantize_scalar(-1.5), -1_500_000_000)

    def test_single_micro_full_shuffled_and_sharded_are_bit_exact(self) -> None:
        frames = _aligned_frames(15)

        full_st = self.svc.apply_frames(self.svc.create_state(), frames)
        full_rep = self.svc.finalize_report(full_st)

        single_st = self.svc.create_state()
        for fr in frames:
            self.svc.apply_frames(single_st, [fr])
        single_rep = self.svc.finalize_report(single_st)

        shuffled = list(frames)
        random.Random(7).shuffle(shuffled)
        shuf_st = self.svc.apply_frames(self.svc.create_state(), shuffled)
        shuf_rep = self.svc.finalize_report(shuf_st)

        shard_states = []
        for shard_id in ("cond-a", "cond-b", "cond-c"):
            st = self.svc.create_state()
            self.svc.apply_frames(st, [f for f in frames if f.shard_id == shard_id])
            shard_states.append(st)
        merged_rep = self.svc.finalize_report(self.svc.merge_states(shard_states))

        for rep in (single_rep, shuf_rep, merged_rep):
            self.assertEqual(rep.sum_vec, full_rep.sum_vec)
            self.assertEqual(rep.mean_flux, full_rep.mean_flux)
            self.assertEqual(rep.mean_pressure, full_rep.mean_pressure)
            self.assertEqual(rep.digest_hex, full_rep.digest_hex)

    def test_masked_and_isolated_frames_contribute_exact_zero(self) -> None:
        frames = _aligned_frames(12, with_masked=True)
        active_only = [f for f in frames if f.active_mask and f.sample_id != "s-001"]

        st_all = self.svc.apply_frames(
            self.svc.create_state(),
            frames,
            isolated_sample_ids={"s-001"},
        )
        st_clean = self.svc.apply_frames(self.svc.create_state(), active_only)

        rep_all = self.svc.finalize_report(st_all)
        rep_clean = self.svc.finalize_report(st_clean)
        self.assertEqual(rep_all.active_count, rep_clean.active_count)
        self.assertEqual(rep_all.sum_vec, rep_clean.sum_vec)
        self.assertEqual(rep_all.digest_hex, rep_clean.digest_hex)

    def test_late_retraction_cancels_contribution_with_zero_residual(self) -> None:
        frames = _aligned_frames(10)
        st_full = self.svc.apply_frames(self.svc.create_state(), frames)
        ret = self.svc.apply_retractions(st_full, ["s-002", "s-007", "s-nonexistent"])
        self.assertEqual(ret.retracted_count, 2)
        self.assertEqual(ret.missing_ids, ("s-nonexistent",))

        without_two = [f for f in frames if f.sample_id not in {"s-002", "s-007"}]
        st_expected = self.svc.apply_frames(self.svc.create_state(), without_two)

        self.assertEqual(st_full.sum_vec, st_expected.sum_vec)
        self.assertEqual(st_full.active_count, st_expected.active_count)
        self.assertEqual(
            self.svc.finalize_report(st_full).mean_flux,
            self.svc.finalize_report(st_expected).mean_flux,
        )

    def test_version_and_generation_mismatch_rejected(self) -> None:
        frames_v2 = _aligned_frames(3, program_version="lyo-v2")
        st_v1 = self.svc.create_state(program_version="lyo-v1", generation_id=1)
        with self.assertRaises(VersionMismatchError):
            self.svc.apply_frames(st_v1, frames_v2)

        st_gen2 = self.svc.create_state(program_version="lyo-v1", generation_id=2)
        with self.assertRaises(VersionMismatchError):
            self.svc.merge_states([st_v1, st_gen2])

    def test_bounded_ledger_prevents_unbounded_growth(self) -> None:
        frames = _aligned_frames(15)
        st = self.svc.create_state(max_ledger_entries=5)
        self.svc.apply_frames(st, frames)
        self.assertEqual(st.active_count, 15)
        self.assertLessEqual(len(st.applied_ledger), 5)

    def test_state_serialization_roundtrip_preserves_exact_sums(self) -> None:
        frames = _aligned_frames(6)
        st = self.svc.apply_frames(self.svc.create_state(), frames)
        restored = ShardAccumulatorState.from_serializable(st.to_serializable())
        self.assertEqual(restored.sum_vec, st.sum_vec)
        self.assertEqual(restored.active_count, st.active_count)
        self.assertEqual(FixedPointVec().to_float_tuple(0), (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
