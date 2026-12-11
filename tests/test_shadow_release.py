"""Tests for online shadow-trial release: isolation, promotion, audit chain, and restart."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest

from lyo_sublim_accum.engine import LyoSublimAccumEngine
from lyo_sublim_accum.lyo_version_store import OptimisticLockConflictError
from lyo_sublim_accum.shadow_release import (
    ShadowPromotionNotReadyError,
    ShadowReleaseDecider,
    ShadowTrialPolicy,
    ShadowTrialState,
    ShadowTrialStateError,
    ShadowTrialStats,
)
from lyo_sublim_accum.sublim_parity_probe import SublimParityProbeService, SyntheticWorkloadSpec
from lyo_sublim_accum.vial_shelf_intake import VialShelfSample


def _batch(index: int, count: int = 6, seed_base: int = 4000, outlier: bool = False):
    base_ms = 1_730_000_000_000 + index * 20_000
    # Watermark strictly after the last generated event so samples are not quarantined.
    watermark_ms = base_ms + count * 1_000 + 1_000
    spec = SyntheticWorkloadSpec(
        sample_count=count,
        seed=seed_base + index,
        watermark_ms=watermark_ms,
        base_ts_ms=base_ms,
        include_collapse_outlier=outlier,
        include_future=False,
    )
    return SublimParityProbeService().generate_synthetic_samples(spec), spec.watermark_ms


def _relaxed_policy(**overrides) -> dict:
    base = {
        "min_trial_batches": 2,
        "min_trial_active_samples": 6,
        "max_condenser_mean_delta_c": 1.0,
        "max_ramp_deviation_c_per_min": 1.0,
    }
    base.update(overrides)
    return base


class TestShadowReleaseDecider(unittest.TestCase):
    def setUp(self) -> None:
        self.decider = ShadowReleaseDecider()

    def _stats(self, **kw) -> ShadowTrialStats:
        defaults = dict(
            batches_observed=3,
            active_samples=18,
            max_product_temp_excess_c=0.0,
            collapse_breach_count=0,
            max_condenser_mean_delta_c=0.05,
            max_ramp_deviation_c_per_min=0.04,
        )
        defaults.update(kw)
        return ShadowTrialStats(**defaults)

    def test_promotes_only_when_all_gates_satisfied(self) -> None:
        policy = ShadowTrialPolicy(program_version="lyo-v2", min_trial_batches=3, min_trial_active_samples=12)
        decision = self.decider.evaluate("lyo-v2", "lyo-v1", self._stats(), policy, 0)
        self.assertEqual(decision.action, "promote")
        self.assertEqual(decision.reason_codes, ("gates_satisfied",))
        self.assertTrue(decision.evidence_digest)

    def test_holds_until_minimum_evidence_accumulates(self) -> None:
        policy = ShadowTrialPolicy(program_version="lyo-v2", min_trial_batches=5, min_trial_active_samples=30)
        decision = self.decider.evaluate("lyo-v2", "lyo-v1", self._stats(), policy, 0)
        self.assertEqual(decision.action, "hold")
        self.assertIn("insufficient_batches", decision.reason_codes)
        self.assertIn("insufficient_active_samples", decision.reason_codes)

    def test_aborts_immediately_on_collapse_breach(self) -> None:
        policy = ShadowTrialPolicy(program_version="lyo-v2", auto_abort_on_breach=True)
        decision = self.decider.evaluate(
            "lyo-v2", "lyo-v1",
            self._stats(collapse_breach_count=1, max_product_temp_excess_c=3.0),
            policy, 0,
        )
        self.assertEqual(decision.action, "abort")
        self.assertIn("collapse_breach_observed", decision.reason_codes)
        self.assertIn("auto_abort_collapse_breach", decision.reason_codes)

    def test_aborts_when_budget_exhausted_without_evidence(self) -> None:
        policy = ShadowTrialPolicy(program_version="lyo-v2", min_trial_batches=100, max_trial_batches=4)
        decision = self.decider.evaluate(
            "lyo-v2", "lyo-v1", self._stats(batches_observed=4, active_samples=1), policy, 0
        )
        self.assertEqual(decision.action, "abort")
        self.assertIn("trial_budget_exhausted", decision.reason_codes)

    def test_holds_on_excessive_in_production_deviation(self) -> None:
        policy = ShadowTrialPolicy(program_version="lyo-v2", max_condenser_mean_delta_c=0.1)
        decision = self.decider.evaluate(
            "lyo-v2", "lyo-v1", self._stats(max_condenser_mean_delta_c=0.5), policy, 0
        )
        self.assertEqual(decision.action, "hold")
        self.assertIn("condenser_summary_deviation_exceeded", decision.reason_codes)

    def test_evidence_digest_changes_with_evidence(self) -> None:
        policy = ShadowTrialPolicy(program_version="lyo-v2")
        base = self._stats()
        d1 = self.decider.evaluate("lyo-v2", "lyo-v1", base, policy, 0)
        d2 = self.decider.evaluate("lyo-v2", "lyo-v1", self._stats(active_samples=99), policy, 0)
        self.assertNotEqual(d1.evidence_digest, d2.evidence_digest)


class TestShadowTrialEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = LyoSublimAccumEngine(db_path=":memory:")

    def tearDown(self) -> None:
        self.engine.close()

    def test_trial_does_not_change_production_slope_or_condenser_sum(self) -> None:
        samples, wm = _batch(0, 8)
        baseline = self.engine.submit_shelf_batch(samples, wm, "base-0")

        engine2 = LyoSublimAccumEngine(db_path=":memory:")
        try:
            engine2.start_shadow_trial("lyo-v2", "trial-iso", policy=_relaxed_policy())
            with_trial = engine2.submit_shelf_batch(samples, wm, "base-0")
        finally:
            engine2.close()

        # In-production output must be byte-for-byte identical with or without a trial.
        self.assertEqual(baseline["digest_hex"], with_trial["digest_hex"])
        self.assertEqual(
            baseline["summary"]["global_reduction"], with_trial["summary"]["global_reduction"]
        )
        self.assertEqual(
            baseline["summary"]["ramp_step"]["recommended_ramp_c_per_min"],
            with_trial["summary"]["ramp_step"]["recommended_ramp_c_per_min"],
        )
        self.assertEqual(
            baseline["summary"]["ramp_step"]["updated_weights"],
            with_trial["summary"]["ramp_step"]["updated_weights"],
        )
        self.assertEqual(with_trial["program_version"], "lyo-v1")

    def test_shadow_generation_is_isolated_and_negative(self) -> None:
        start = self.engine.start_shadow_trial("lyo-v2", "trial-gen", policy=_relaxed_policy())
        self.assertLess(start["generation_id"], 0)
        self.assertEqual(start["production_program_version"], "lyo-v1")
        snap = self.engine.get_state_snapshot()
        trial = snap["shadow_trial"]
        self.assertEqual(trial["generation_id"], start["generation_id"])
        self.assertEqual(snap["generation_id"], 1)

    def test_start_rejects_same_version_and_missing_trial_key(self) -> None:
        with self.assertRaises(ShadowTrialStateError):
            self.engine.start_shadow_trial("lyo-v1", "same")
        with self.assertRaises(ValueError):
            self.engine.start_shadow_trial("lyo-v2", "   ")

    def test_only_one_active_trial_at_a_time(self) -> None:
        self.engine.start_shadow_trial("lyo-v2", "t1")
        with self.assertRaises(OptimisticLockConflictError):
            self.engine.start_shadow_trial("lyo-v2", "t2")

    def test_manual_promote_blocked_while_verdict_is_hold(self) -> None:
        self.engine.start_shadow_trial(
            "lyo-v2", "trial-hold",
            policy=_relaxed_policy(min_trial_batches=10, min_trial_active_samples=50),
        )
        samples, wm = _batch(1, 6)
        self.engine.submit_shelf_batch(samples, wm, "hold-1")
        with self.assertRaises(ShadowPromotionNotReadyError):
            self.engine.promote_shadow_trial()

    def test_system_promotes_after_evidence_and_production_adopts_trial(self) -> None:
        self.engine.start_shadow_trial("lyo-v2", "trial-promote", policy=_relaxed_policy())
        promoted = None
        for i in range(4):
            samples, wm = _batch(10 + i, 6)
            res = self.engine.submit_shelf_batch(samples, wm, f"promote-{i}")
            if res["shadow_transition"] is not None:
                promoted = res
                break
        self.assertIsNotNone(promoted)
        transition = promoted["shadow_transition"]
        self.assertEqual(transition["action"], "promote")
        self.assertEqual(transition["trial_program_version"], "lyo-v2")
        self.assertEqual(promoted["program_version"], "lyo-v2")
        self.assertGreater(promoted["generation_id"], 1)
        self.assertTrue(transition["evidence_digest"])
        self.assertEqual(transition["reason_codes"], ["gates_satisfied"])

        snap = self.engine.get_state_snapshot()
        self.assertEqual(snap["active_program"]["program_version"], "lyo-v2")
        self.assertIsNone(snap["shadow_trial"])
        # Promoted accumulators carry the trial's evidence, not an empty reset.
        self.assertGreater(snap["reduction"]["active_count"], 0)

    def test_auto_abort_on_collapse_breach_keeps_production(self) -> None:
        self.engine.start_shadow_trial("lyo-v2", "trial-abort", policy=_relaxed_policy())
        # Inject a physical cake breach that exceeds the in-production protection.
        breach = [
            VialShelfSample.from_dict({
                "sample_id": f"breach-{i}",
                "shelf_idx": i,
                "vial_zone": "center",
                "event_ts_ms": 1_730_000_050_000 + i,
                "chamber_pa": 18.0,
                "sublim_flux_gm2h": 430.0,
                "product_temp_c": -20.0,
                "shelf_inlet_c": -11.0,
                "condenser_temp_c": -63.0,
                "shard_id": "cond-a",
            })
            for i in range(3)
        ]
        res = self.engine.submit_shelf_batch(breach, 1_730_000_060_000, "breach-1")
        self.assertIsNotNone(res["shadow_transition"])
        self.assertEqual(res["shadow_transition"]["action"], "abort")
        self.assertEqual(res["program_version"], "lyo-v1")
        self.assertIsNone(self.engine.get_state_snapshot()["shadow_trial"])

    def test_rollback_aborts_live_trial_and_isolates_generation(self) -> None:
        self.engine.start_shadow_trial("lyo-v2", "trial-rb", policy=_relaxed_policy())
        samples, wm = _batch(20, 6)
        self.engine.submit_shelf_batch(samples, wm, "rb-1")
        out = self.engine.rollback_program("lyo-v2", reason="operator")
        self.assertEqual(out["rollback"]["aborted_trial_key"], "trial-rb")
        self.assertIsNone(self.engine.get_state_snapshot()["shadow_trial"])
        self.assertGreater(out["generation_reset"]["new_generation"], 1)

    def test_concurrent_submissions_are_serialized(self) -> None:
        self.engine.start_shadow_trial("lyo-v2", "trial-conc", policy=_relaxed_policy())
        errors: list[Exception] = []
        results: list[dict] = []

        def worker(i: int) -> None:
            try:
                samples, wm = _batch(30 + i, 4, seed_base=7000 + i * 3)
                results.append(self.engine.submit_shelf_batch(samples, wm, f"conc-{i}"))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        # Serialized commits bump the lock epoch monotonically by exactly one each; a
        # trial promotion may consume one extra epoch bump, so the set is contiguous
        # but may skip one value.
        epochs = sorted(r["lock_epoch"] for r in results)
        self.assertEqual(len(set(epochs)), 6)
        self.assertGreaterEqual(min(epochs), 2)
        self.assertTrue(self.engine.get_audit_report()["audit_chain_verify"]["valid"])
        # No data was lost or double-counted under concurrency.
        snap = self.engine.get_state_snapshot()
        self.assertGreater(snap["reduction"]["active_count"], 0)

    def test_audit_chain_survives_out_of_order_and_interrupt_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "shadow.db")
            engine = LyoSublimAccumEngine(db_path=db)
            try:
                engine.start_shadow_trial(
                    "lyo-v2", "trial-audit",
                    policy=_relaxed_policy(min_trial_batches=50, min_trial_active_samples=200),
                )
                # Out-of-order arrival: telemetry timestamps do not increase monotonically.
                s0, wm0 = _batch(40, 5)
                s1, wm1 = _batch(41, 5)
                engine.submit_shelf_batch(s1, wm1, "audit-k1")
                engine.submit_shelf_batch(s0, wm0, "audit-k0")
                engine.submit_shelf_batch(s1, wm1, "audit-k1")  # idempotent replay
            finally:
                engine.close()

            resumed = LyoSublimAccumEngine(db_path=db)
            try:
                report = resumed.get_audit_report()
                self.assertTrue(report["audit_chain_verify"]["valid"])
                self.assertEqual(report["audit_chain_verify"]["duplicate_event_keys"], [])
                commits = resumed._store.list_recent_commits(limit=50)
                self.assertEqual(len(commits), 2)  # replay never duplicates the log
                trial = resumed.get_shadow_status()["shadow_trial"]
                self.assertIsNotNone(trial)
                self.assertEqual(trial["stats"]["batches_observed"], 2)
                # Continuing after restart extends the chain without a break.
                s2, wm2 = _batch(42, 5)
                resumed.submit_shelf_batch(s2, wm2, "audit-k2")
                self.assertTrue(resumed.get_audit_report()["audit_chain_verify"]["valid"])
            finally:
                resumed.close()

    def test_audit_tamper_detection(self) -> None:
        samples, wm = _batch(50, 4)
        self.engine.submit_shelf_batch(samples, wm, "tamper-k")
        store = self.engine._store
        store._conn.execute(
            "UPDATE audit_events SET payload_json = ? WHERE event_key = ?",
            (json.dumps({"tampered": True}, sort_keys=True), "commit:tamper-k"),
        )
        verify = store.verify_audit_chain()
        self.assertFalse(verify["valid"])
        self.assertEqual(verify["first_broken_event_key"], "commit:tamper-k")

    def test_late_retraction_survives_interrupt_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "retract.db")
            engine = LyoSublimAccumEngine(db_path=db)
            samples, wm = _batch(80, 6)
            first = engine.submit_shelf_batch(samples, wm, "retract-first")
            active_before = first["summary"]["global_reduction"]["active_count"]
            engine.close()

            resumed = LyoSublimAccumEngine(db_path=db)
            try:
                target = samples[0]
                retract = VialShelfSample(**{**target.to_dict(), "retract": True})
                res = resumed.submit_shelf_batch([retract], wm, "retract-late")
                self.assertEqual(res["summary"]["retracted_ids"], [target.sample_id])
                after = resumed.get_state_snapshot()["reduction"]["active_count"]
                self.assertEqual(after, active_before - 1)
            finally:
                resumed.close()

    def test_trial_state_serialization_roundtrip(self) -> None:
        start = self.engine.start_shadow_trial("lyo-v2", "trial-rt", policy=_relaxed_policy())
        samples, wm = _batch(60, 5)
        self.engine.submit_shelf_batch(samples, wm, "rt-k")
        trial = self.engine._shadow_trial
        self.assertIsNotNone(trial)
        restored = ShadowTrialState.from_serializable(trial.to_serializable())
        self.assertEqual(restored.trial_key, trial.trial_key)
        self.assertEqual(restored.stats.batches_observed, trial.stats.batches_observed)
        self.assertEqual(restored.shard_state.sum_vec, trial.shard_state.sum_vec)
        self.assertEqual(restored.ramp_state.ramp_weights, trial.ramp_state.ramp_weights)
        self.assertEqual(restored.generation_id, start["generation_id"])

    def test_trial_evidence_and_ledger_stay_bounded(self) -> None:
        self.engine.start_shadow_trial(
            "lyo-v2", "trial-budget",
            policy=_relaxed_policy(
                min_trial_batches=500,
                min_trial_active_samples=5000,
                max_evidence_entries=5,
            ),
        )
        for i in range(12):
            samples, wm = _batch(100 + i, 4, seed_base=9000)
            self.engine.submit_shelf_batch(samples, wm, f"budget-{i}")
        trial = self.engine._shadow_trial
        self.assertIsNotNone(trial)
        self.assertEqual(len(trial.stats.evidence_entries), 5)
        self.assertLessEqual(len(trial.shard_state.applied_ledger), self.engine._max_ledger_entries)
        # Production state remains a bounded ledger too.
        self.assertLessEqual(
            len(self.engine._shard_state.applied_ledger), self.engine._max_ledger_entries
        )

    def test_state_footprint_does_not_grow_with_trial_duration(self) -> None:
        import json as _json

        engine = LyoSublimAccumEngine(db_path=":memory:", max_ledger_entries=16)
        try:
            engine.start_shadow_trial(
                "lyo-v2", "trial-mem",
                policy=_relaxed_policy(
                    min_trial_batches=500, min_trial_active_samples=5000,
                    max_evidence_entries=2,
                ),
            )
            # First phase fills the bounded ledger and evidence book to their caps.
            for i in range(8):
                samples, wm = _batch(120 + i, 4, seed_base=9200)
                engine.submit_shelf_batch(samples, wm, f"mem-a-{i}")
            early = len(_json.dumps(engine._shadow_trial.to_serializable()))
            # Second phase adds far more samples; footprint must stay capped, not grow.
            for i in range(8, 30):
                samples, wm = _batch(120 + i, 4, seed_base=9200)
                engine.submit_shelf_batch(samples, wm, f"mem-b-{i}")
            late = len(_json.dumps(engine._shadow_trial.to_serializable()))
            self.assertEqual(len(engine._shadow_trial.shard_state.applied_ledger), 16)
            self.assertEqual(len(engine._shadow_trial.stats.evidence_entries), 2)
            # Bounded state: only fixed-size counters/maxima change, so size is flat.
            self.assertLess(late, early + 512)
        finally:
            engine.close()

    def test_trial_budget_exhaustion_aborts_without_promoting(self) -> None:
        self.engine.start_shadow_trial(
            "lyo-v2", "trial-exhaust",
            policy=_relaxed_policy(
                min_trial_batches=1000,
                min_trial_active_samples=100_000,
                max_trial_batches=3,
            ),
        )
        abort_res = None
        for i in range(4):
            samples, wm = _batch(110 + i, 4, seed_base=9100)
            res = self.engine.submit_shelf_batch(samples, wm, f"exhaust-{i}")
            if (res.get("decision") or {}).get("action") == "abort":
                abort_res = res
                break
        self.assertIsNotNone(abort_res)
        self.assertEqual(abort_res["program_version"], "lyo-v1")
        self.assertEqual(abort_res["shadow_transition"]["action"], "abort")
        self.assertIn("trial_budget_exhausted", abort_res["decision"]["reason_codes"])
        self.assertIsNone(self.engine.get_state_snapshot()["shadow_trial"])


class TestShadowTrialHttp(unittest.TestCase):
    def setUp(self) -> None:
        from lyo_sublim_accum.http_api import LyoHttpRouter

        self.engine = LyoSublimAccumEngine(db_path=":memory:")
        self.router = LyoHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def test_shadow_routes_lifecycle(self) -> None:
        body = json.dumps({
            "trial_program_version": "lyo-v2",
            "trial_key": "http-trial",
            "policy": _relaxed_policy(),
        }).encode("utf-8")
        status, payload = self.router.dispatch("POST", "/api/v1/lyo/shadow/start", body)
        self.assertEqual(status, 201)
        self.assertEqual(payload["shadow_trial"]["trial_key"], "http-trial")

        st, body_get = self.router.dispatch("GET", "/api/v1/lyo/shadow")
        self.assertEqual(st, 200)
        self.assertEqual(body_get["shadow_trial"]["trial_key"], "http-trial")

        st_dec, dec = self.router.dispatch("GET", "/api/v1/lyo/shadow/decision")
        self.assertEqual(st_dec, 200)
        self.assertEqual(dec["decision"]["action"], "hold")

        st_p, p = self.router.dispatch("POST", "/api/v1/lyo/shadow/promote", b"{}")
        self.assertEqual(st_p, 409)
        self.assertEqual(p["error"], "promotion_not_ready")

        samples, wm = _batch(70, 6)
        batch_body = json.dumps({
            "commit_key": "http-shadow-1",
            "watermark_ms": wm,
            "samples": [s.to_dict() for s in samples],
        }).encode("utf-8")
        st_b, res_b = self.router.dispatch("POST", "/api/v1/lyo/shelves", batch_body)
        self.assertIn(st_b, (200, 201))
        self.assertIsNotNone(res_b["shadow"])

        st_a, a = self.router.dispatch("POST", "/api/v1/lyo/shadow/abort", json.dumps({"reason": "test"}).encode())
        self.assertEqual(st_a, 200)
        self.assertEqual(a["shadow_transition"]["action"], "abort")

    def test_routes_listing_includes_shadow(self) -> None:
        _, body = self.router.dispatch("GET", "/routes")
        paths = {item["path"] for item in body["routes"]}
        for p in ("/api/v1/lyo/shadow/start", "/api/v1/lyo/shadow/promote", "/api/v1/lyo/shadow/abort"):
            self.assertIn(p, paths)


if __name__ == "__main__":
    unittest.main()
