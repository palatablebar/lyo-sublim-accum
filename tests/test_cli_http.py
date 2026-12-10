"""End-to-end tests for CLI commands and stdlib HTTP API routes."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from lyo_sublim_accum.cli import run_cli
from lyo_sublim_accum.engine import LyoSublimAccumEngine
from lyo_sublim_accum.http_api import LyoHttpRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = LyoSublimAccumEngine(db_path=":memory:")
        self.router = LyoHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def _sample_payload(self, commit_key: str = "http-k1", expected_epoch: int | None = None) -> bytes:
        body: dict[str, object] = {
            "commit_key": commit_key,
            "watermark_ms": 20_000,
            "samples": [
                {
                    "sample_id": "hs-1",
                    "chamber_id": "LYO-01",
                    "shelf_idx": 0,
                    "vial_zone": "edge",
                    "event_ts_ms": 12_000,
                    "chamber_pa": 18.2,
                    "sublim_flux_gm2h": 425.0,
                    "product_temp_c": -27.2,
                    "shelf_inlet_c": -11.0,
                    "condenser_temp_c": -64.0,
                    "shard_id": "cond-a",
                },
                {
                    "sample_id": "hs-2",
                    "chamber_id": "LYO-01",
                    "shelf_idx": 1,
                    "vial_zone": "center",
                    "event_ts_ms": 13_000,
                    "chamber_pa": 17.6,
                    "sublim_flux_gm2h": 438.0,
                    "product_temp_c": -26.5,
                    "shelf_inlet_c": -11.0,
                    "condenser_temp_c": -63.5,
                    "shard_id": "cond-b",
                },
            ],
        }
        if expected_epoch is not None:
            body["expected_epoch"] = expected_epoch
        return json.dumps(body).encode("utf-8")

    def test_cli_demo_and_bench_commands(self) -> None:
        demo_code, demo_out = run_cli(["demo", "--samples", "24", "--seed", "9912"])
        self.assertEqual(demo_code, 0)
        self.assertIsNotNone(demo_out)
        self.assertTrue(demo_out["batch_parity_passed"])
        self.assertEqual(demo_out["batch_parity_max_delta"], 0.0)

        bench_code, bench_out = run_cli(["bench", "--items", "60", "--batches", "4"])
        self.assertEqual(bench_code, 0)
        self.assertIsNotNone(bench_out)
        self.assertEqual(bench_out["total_items"], 60)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        code, payload = run_cli(["fault-replay", "--samples", "20", "--seed", "9912"])
        self.assertEqual(code, 0)
        self.assertIsNotNone(payload)
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["optimistic_lock_conflict_caught"])
        self.assertTrue(payload["stale_version_rejected"])

        alias_code, alias_out = run_cli(["fuzz", "--samples", "16", "--seed", "101"])
        self.assertEqual(alias_code, 0)
        self.assertTrue(alias_out["passed"])

    def test_http_healthz_routes_and_404(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_program"], "lyo-v1")

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/v1/lyo/shelves", paths)
        self.assertIn("/api/v1/lyo/rollback", paths)

        st_404, body_404 = self.router.dispatch("GET", "/api/v1/lyo/unknown")
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error"], "route_not_found")

    def test_http_submit_shelves_idempotent_and_conflict(self) -> None:
        st1, res1 = self.router.dispatch("POST", "/api/v1/lyo/shelves", self._sample_payload("k-1"))
        self.assertEqual(st1, 201)
        self.assertFalse(res1["deduplicated"])
        self.assertEqual(res1["lock_epoch"], 2)

        st2, res2 = self.router.dispatch("POST", "/api/v1/lyo/shelves", self._sample_payload("k-1"))
        self.assertEqual(st2, 200)
        self.assertTrue(res2["deduplicated"])

        st_conflict, res_conflict = self.router.dispatch(
            "POST", "/api/v1/lyo/shelves", self._sample_payload("k-2", expected_epoch=1)
        )
        self.assertEqual(st_conflict, 409)
        self.assertEqual(res_conflict["error"], "state_conflict")

    def test_http_state_and_audit_endpoints(self) -> None:
        self.router.dispatch("POST", "/api/v1/lyo/shelves", self._sample_payload("k-state"))
        st_s, body_s = self.router.dispatch("GET", "/api/v1/lyo/state")
        self.assertEqual(st_s, 200)
        self.assertEqual(body_s["reduction"]["active_count"], 2)
        self.assertIsNotNone(body_s["latest_checkpoint"])

        st_a, body_a = self.router.dispatch("GET", "/api/v1/lyo/audit?limit=5")
        self.assertEqual(st_a, 200)
        self.assertEqual(body_a["commit_count"], 1)
        self.assertEqual(body_a["totals"]["active"], 2)

    def test_http_rollback_and_bad_requests(self) -> None:
        rb_body = json.dumps({"target_version": "lyo-v2", "reason": "test_switch"}).encode("utf-8")
        st_rb, res_rb = self.router.dispatch("POST", "/api/v1/lyo/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(res_rb["rollback"]["active_program"]["program_version"], "lyo-v2")

        st_nf, _ = self.router.dispatch(
            "POST",
            "/api/v1/lyo/rollback",
            json.dumps({"target_version": "lyo-missing"}).encode("utf-8"),
        )
        self.assertEqual(st_nf, 404)

        st_bad, _ = self.router.dispatch("POST", "/api/v1/lyo/shelves", b"{not-json")
        self.assertEqual(st_bad, 400)

    def test_live_ephemeral_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.engine)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
