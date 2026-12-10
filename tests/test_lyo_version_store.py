"""Unit tests for lyo_version_store SQLite WAL transactions, locking, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from lyo_sublim_accum.condenser_shard_sum import FIXED_SCALE, FixedPointVec, ShardAccumulatorState
from lyo_sublim_accum.lyo_version_store import (
    LyoVersionStoreService,
    OptimisticLockConflictError,
    ProgramVersionNotFoundError,
)
from lyo_sublim_accum.shelf_ramp_step import RampAccumulatorState


class TestLyoVersionStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LyoVersionStoreService(db_path=":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def _sample_states(self, ver: str = "lyo-v1", gen: int = 1, step: int = 1):
        shard = ShardAccumulatorState(ver, gen, active_count=4, sum_vec=FixedPointVec(flux_q=FIXED_SCALE))
        ramp = RampAccumulatorState(ver, gen, step_index=step, ramp_weights=(0.28, -0.11, 0.05, -0.02))
        return shard, ramp

    def test_default_programs_seeded_and_active_v1(self) -> None:
        active = self.store.get_active_program()
        self.assertEqual(active.program_version, "lyo-v1")
        self.assertEqual(active.lock_epoch, 1)
        self.assertEqual([p.program_version for p in self.store.list_programs()], ["lyo-v1", "lyo-v2"])

    def test_idempotent_commit_replay_returns_existing_without_bumping_epoch(self) -> None:
        shard, ramp = self._sample_states()
        rec1, ckpt1, epoch1 = self.store.record_commit_and_checkpoint(
            "batch-key-001", "lyo-v1", 1, 1, 10_000, 4, 1, 0, 0, "abc123", {"step": 1}, shard, ramp
        )
        self.assertFalse(rec1.deduplicated)
        self.assertEqual(epoch1, 2)
        self.assertIsNotNone(ckpt1)

        rec2, _, epoch2 = self.store.record_commit_and_checkpoint(
            "batch-key-001", "lyo-v1", 1, 999, 10_000, 4, 1, 0, 0, "abc123", {"step": 1}, shard, ramp
        )
        self.assertTrue(rec2.deduplicated)
        self.assertEqual(epoch2, 2)
        self.assertEqual(len(self.store.list_recent_commits()), 1)

    def test_optimistic_lock_conflict_rejects_stale_epoch_write(self) -> None:
        shard, ramp = self._sample_states()
        self.store.record_commit_and_checkpoint("k1", "lyo-v1", 1, 1, 10_000, 2, 0, 0, 0, "d1", {}, shard, ramp)
        with self.assertRaises(OptimisticLockConflictError):
            self.store.record_commit_and_checkpoint("k2", "lyo-v1", 1, 1, 11_000, 2, 0, 0, 0, "d2", {}, shard, ramp)

    def test_rollback_switches_active_version_and_restores_target_checkpoint(self) -> None:
        shard_v1, ramp_v1 = self._sample_states("lyo-v1", gen=1, step=2)
        self.store.record_commit_and_checkpoint("k-v1", "lyo-v1", 1, 1, 10_000, 4, 0, 0, 0, "dig-v1", {}, shard_v1, ramp_v1)
        to_v2 = self.store.rollback_to_version("lyo-v2", expected_epoch=2, reason="canary")
        self.assertEqual(to_v2.active_program.program_version, "lyo-v2")
        self.assertIsNone(to_v2.restored_checkpoint)
        self.assertGreater(to_v2.new_generation_id, 1)

        back_v1 = self.store.rollback_to_version("lyo-v1", reason="revert")
        self.assertEqual(back_v1.active_program.program_version, "lyo-v1")
        self.assertIsNotNone(back_v1.restored_checkpoint)
        self.assertEqual(back_v1.restored_checkpoint.digest_hex, "dig-v1")

    def test_rollback_unknown_version_raises_not_found(self) -> None:
        with self.assertRaises(ProgramVersionNotFoundError):
            self.store.rollback_to_version("lyo-v999")

    def test_register_custom_program_and_activate(self) -> None:
        prog = self.store.register_program("lyo-v3", -29.0, 360.0, 0.04, 1.5, notes="Sensitive cake", activate=True)
        self.assertTrue(prog.active)
        self.assertEqual(self.store.get_active_program().program_version, "lyo-v3")

    def test_wal_file_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "lyo.db")
            st1 = LyoVersionStoreService(db_path=db_file)
            shard, ramp = self._sample_states()
            st1.record_commit_and_checkpoint("wal-k1", "lyo-v1", 1, 1, 20_000, 4, 0, 0, 0, "wal-dig", {"ok": True}, shard, ramp)
            st1.close()

            st2 = LyoVersionStoreService(db_path=db_file)
            try:
                latest = st2.get_latest_checkpoint("lyo-v1")
                self.assertIsNotNone(latest)
                self.assertEqual(latest.digest_hex, "wal-dig")
            finally:
                st2.close()


if __name__ == "__main__":
    unittest.main()
