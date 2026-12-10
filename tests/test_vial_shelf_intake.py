"""Unit tests for vial_shelf_intake causal filtering, masking, and ordering."""

from __future__ import annotations

import math
import unittest

from lyo_sublim_accum.vial_shelf_intake import (
    MISSING_SENTINEL,
    IntakeWatermarkPolicy,
    VialShelfIntakeService,
    VialShelfSample,
)


def _sample(sample_id: str, **overrides) -> VialShelfSample:
    base = {
        "sample_id": sample_id,
        "chamber_id": "LYO-01",
        "shelf_idx": 1,
        "vial_zone": "center",
        "event_ts_ms": 10_000,
        "chamber_pa": 18.0,
        "sublim_flux_gm2h": 420.0,
        "product_temp_c": -27.0,
        "shelf_inlet_c": -12.0,
        "condenser_temp_c": -64.0,
        "shard_id": "cond-a",
    }
    base.update(overrides)
    return VialShelfSample(**base)


class TestVialShelfIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = VialShelfIntakeService()
        self.policy = IntakeWatermarkPolicy(watermark_ms=20_000, program_version="lyo-v1")

    def test_causal_watermark_quarantines_future_samples(self) -> None:
        samples = [
            _sample("s-on-time", event_ts_ms=20_000),
            _sample("s-early", event_ts_ms=15_000),
            _sample("s-future-1", event_ts_ms=20_001),
            _sample("s-future-2", event_ts_ms=25_000),
        ]
        res = self.svc.ingest(samples, self.policy)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.future_quarantined_ids, ("s-future-1", "s-future-2"))
        accepted_ids = [r.sample.sample_id for r in res.records]
        self.assertNotIn("s-future-1", accepted_ids)
        self.assertNotIn("s-future-2", accepted_ids)

    def test_empty_shelf_test_vial_and_padding_masked_zero_weight(self) -> None:
        samples = [
            _sample("s-active"),
            _sample("s-empty", is_empty_shelf=True),
            _sample("s-test", is_test_vial=True),
            _sample("s-pad", is_padding=True),
        ]
        res = self.svc.ingest(samples, self.policy)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 3)
        by_id = {r.sample.sample_id: r for r in res.records}
        self.assertEqual(by_id["s-active"].effective_weight, 1.0)
        self.assertEqual(by_id["s-empty"].effective_weight, 0.0)
        self.assertEqual(by_id["s-test"].effective_weight, 0.0)
        self.assertEqual(by_id["s-pad"].effective_weight, 0.0)
        self.assertEqual(by_id["s-empty"].mask_reason, "empty_shelf")
        self.assertEqual(by_id["s-test"].mask_reason, "test_vial")
        self.assertEqual(by_id["s-pad"].mask_reason, "padding_frame")

    def test_non_finite_and_missing_sentinel_masked(self) -> None:
        samples = [
            _sample("s-nan", sublim_flux_gm2h=math.nan),
            _sample("s-inf", chamber_pa=math.inf),
            _sample("s-sentinel", product_temp_c=MISSING_SENTINEL),
            _sample("s-bad-pa", chamber_pa=0.0),
        ]
        res = self.svc.ingest(samples, self.policy)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.masked_count, 4)
        reasons = {r.sample.sample_id: r.mask_reason for r in res.records}
        self.assertEqual(reasons["s-nan"], "non_finite_reading")
        self.assertEqual(reasons["s-inf"], "non_finite_reading")
        self.assertEqual(reasons["s-sentinel"], "missing_sentinel")
        self.assertEqual(reasons["s-bad-pa"], "chamber_pressure_out_of_range")

    def test_canonical_sorting_is_invariant_to_arrival_permutation(self) -> None:
        ordered = [
            _sample("id-b", event_ts_ms=10_000, shelf_idx=1, vial_zone="edge"),
            _sample("id-a", event_ts_ms=10_000, shelf_idx=0, vial_zone="rear"),
            _sample("id-c", event_ts_ms=11_000, shelf_idx=0, vial_zone="center"),
        ]
        reversed_in = list(reversed(ordered))
        res_a = self.svc.ingest(ordered, self.policy)
        res_b = self.svc.ingest(reversed_in, self.policy)
        ids_a = [r.sample.sample_id for r in res_a.records]
        ids_b = [r.sample.sample_id for r in res_b.records]
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(ids_a, ["id-a", "id-b", "id-c"])

    def test_retraction_and_intra_batch_deduplication(self) -> None:
        samples = [
            _sample("s-dup", event_ts_ms=12_000),
            _sample("s-dup", event_ts_ms=12_000),
            _sample("s-retract", event_ts_ms=13_000, retract=True),
        ]
        res = self.svc.ingest(samples, self.policy)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.dedup_dropped_count, 1)
        self.assertEqual(res.retraction_ids, ("s-retract",))

    def test_partition_by_shard_and_micro_batch_splitting(self) -> None:
        samples = [
            _sample("s-1", shard_id="cond-b", event_ts_ms=12_000),
            _sample("s-2", shard_id="cond-a", event_ts_ms=11_000),
            _sample("s-3", shard_id="cond-b", event_ts_ms=10_000),
        ]
        res = self.svc.ingest(samples, self.policy)
        parts = self.svc.partition_by_shard(res.records)
        self.assertEqual(list(parts.keys()), ["cond-a", "cond-b"])
        self.assertEqual([r.sample.sample_id for r in parts["cond-b"]], ["s-3", "s-1"])
        chunks = self.svc.split_micro_batches(res.records, 2)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 2)
        self.assertEqual(len(chunks[1]), 1)
        with self.assertRaises(ValueError):
            self.svc.split_micro_batches(res.records, 0)

    def test_pad_to_width_and_roundtrip_serialization(self) -> None:
        base = [_sample("s-1")]
        padded = self.svc.pad_to_width(base, target_width=4, watermark_ms=20_000)
        self.assertEqual(len(padded), 4)
        res = self.svc.ingest(padded, self.policy)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 3)
        rebuilt = VialShelfSample.from_dict(base[0].to_dict())
        self.assertEqual(rebuilt, base[0])


if __name__ == "__main__":
    unittest.main()
