"""SQLite WAL program registry, idempotent commit store, and checkpoint repository."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from ..condenser_shard_sum.models import ShardAccumulatorState
from ..shelf_ramp_step.models import RampAccumulatorState
from .models import (
    LyoProgramVersion,
    OptimisticLockConflictError,
    ProgramVersionNotFoundError,
    RollbackReceipt,
    ShelfCommitRecord,
    SublimCheckpointRecord,
)

_SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS lyo_programs (
        program_version TEXT PRIMARY KEY, lock_epoch INTEGER NOT NULL,
        collapse_limit_c REAL NOT NULL, flux_baseline_gm2h REAL NOT NULL,
        ramp_lr REAL NOT NULL, max_grad_norm REAL NOT NULL, outlier_z_limit REAL NOT NULL,
        active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL, notes TEXT NOT NULL DEFAULT '')""",
    """CREATE TABLE IF NOT EXISTS shelf_commits (
        commit_key TEXT PRIMARY KEY, program_version TEXT NOT NULL, generation_id INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL,
        isolated_count INTEGER NOT NULL, retracted_count INTEGER NOT NULL, digest_hex TEXT NOT NULL,
        payload_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS sublim_checkpoints (
        checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, program_version TEXT NOT NULL,
        generation_id INTEGER NOT NULL, step_index INTEGER NOT NULL, lock_epoch INTEGER NOT NULL,
        state_json TEXT NOT NULL, digest_hex TEXT NOT NULL, created_at_ms INTEGER NOT NULL)""",
)


class LyoVersionStoreService:
    """Manages versioned freeze-drying programs and checkpoints in SQLite WAL mode."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        with self._immediate_tx():
            for stmt in _SCHEMA_SQL:
                self._conn.execute(stmt)
        self._seed_default_programs()

    def _seed_default_programs(self) -> None:
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM lyo_programs").fetchone()
            if row and int(row["cnt"]) > 0:
                return
            ins = (
                "INSERT INTO lyo_programs (program_version, lock_epoch, collapse_limit_c, "
                "flux_baseline_gm2h, ramp_lr, max_grad_norm, outlier_z_limit, active, created_at_ms, notes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            self._conn.execute(ins, ("lyo-v1", 1, -24.0, 420.0, 0.08, 2.5, 4.0, 1, now_ms, "Primary drying baseline"))
            self._conn.execute(ins, ("lyo-v2", 1, -27.5, 385.0, 0.05, 1.8, 3.2, 0, now_ms, "Conservative biologic guard"))

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_program(self, r: sqlite3.Row) -> LyoProgramVersion:
        return LyoProgramVersion(
            str(r["program_version"]), int(r["lock_epoch"]), float(r["collapse_limit_c"]),
            float(r["flux_baseline_gm2h"]), float(r["ramp_lr"]), float(r["max_grad_norm"]),
            float(r["outlier_z_limit"]), bool(r["active"]), int(r["created_at_ms"]), str(r["notes"]),
        )

    def _row_to_commit(self, r: sqlite3.Row, deduplicated: bool = False) -> ShelfCommitRecord:
        return ShelfCommitRecord(
            str(r["commit_key"]), str(r["program_version"]), int(r["generation_id"]),
            int(r["watermark_ms"]), int(r["active_count"]), int(r["masked_count"]),
            int(r["isolated_count"]), int(r["retracted_count"]), str(r["digest_hex"]),
            json.loads(str(r["payload_json"])), int(r["committed_at_ms"]), deduplicated,
        )

    def _row_to_checkpoint(self, r: sqlite3.Row) -> SublimCheckpointRecord:
        return SublimCheckpointRecord(
            int(r["checkpoint_id"]), str(r["program_version"]), int(r["generation_id"]),
            int(r["step_index"]), int(r["lock_epoch"]), json.loads(str(r["state_json"])),
            str(r["digest_hex"]), int(r["created_at_ms"]),
        )

    def get_active_program(self) -> LyoProgramVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if row is None:
                raise ProgramVersionNotFoundError("no active lyophilization program found")
            return self._row_to_program(row)

    def list_programs(self) -> list[LyoProgramVersion]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM lyo_programs ORDER BY program_version ASC").fetchall()
            return [self._row_to_program(r) for r in rows]

    def register_program(
        self, program_version: str, collapse_limit_c: float, flux_baseline_gm2h: float,
        ramp_lr: float, max_grad_norm: float, outlier_z_limit: float = 4.0,
        notes: str = "", activate: bool = False,
    ) -> LyoProgramVersion:
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            if activate:
                self._conn.execute("UPDATE lyo_programs SET active = 0")
            self._conn.execute(
                "INSERT OR REPLACE INTO lyo_programs (program_version, lock_epoch, collapse_limit_c, "
                "flux_baseline_gm2h, ramp_lr, max_grad_norm, outlier_z_limit, active, created_at_ms, notes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (program_version, 1, float(collapse_limit_c), float(flux_baseline_gm2h),
                 float(ramp_lr), float(max_grad_norm), float(outlier_z_limit), int(activate), now_ms, notes),
            )
            row = self._conn.execute("SELECT * FROM lyo_programs WHERE program_version = ?", (program_version,)).fetchone()
            return self._row_to_program(row)

    def record_commit_and_checkpoint(
        self, commit_key: str, program_version: str, generation_id: int, expected_epoch: int,
        watermark_ms: int, active_count: int, masked_count: int, isolated_count: int,
        retracted_count: int, digest_hex: str, payload: dict[str, Any],
        shard_state: ShardAccumulatorState, ramp_state: RampAccumulatorState,
    ) -> tuple[ShelfCommitRecord, SublimCheckpointRecord | None, int]:
        """Atomically persist an idempotent shelf commit and checkpoint under BEGIN IMMEDIATE."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx():
            existing = self._conn.execute("SELECT * FROM shelf_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            if existing is not None:
                prog_row = self._conn.execute("SELECT lock_epoch FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
                cur_epoch = int(prog_row["lock_epoch"]) if prog_row else expected_epoch
                ckpt_row = self._conn.execute("SELECT * FROM sublim_checkpoints ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
                return self._row_to_commit(existing, deduplicated=True), (self._row_to_checkpoint(ckpt_row) if ckpt_row else None), cur_epoch

            prog_row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if prog_row is None:
                raise ProgramVersionNotFoundError("no active program")
            if str(prog_row["program_version"]) != program_version:
                raise OptimisticLockConflictError(f"active program is {prog_row['program_version']!r}, got {program_version!r}")
            current_epoch = int(prog_row["lock_epoch"])
            if current_epoch != expected_epoch:
                raise OptimisticLockConflictError(f"expected lock_epoch={expected_epoch}, observed {current_epoch}")

            next_epoch = current_epoch + 1
            self._conn.execute("UPDATE lyo_programs SET lock_epoch = ? WHERE program_version = ?", (next_epoch, program_version))
            self._conn.execute(
                "INSERT INTO shelf_commits (commit_key, program_version, generation_id, watermark_ms, "
                "active_count, masked_count, isolated_count, retracted_count, digest_hex, payload_json, committed_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (commit_key, program_version, generation_id, watermark_ms, active_count, masked_count,
                 isolated_count, retracted_count, digest_hex, json.dumps(payload, sort_keys=True), now_ms),
            )
            snapshot = {
                "shard_state": shard_state.to_serializable(),
                "ramp_state": ramp_state.to_serializable(),
                "shard_reconcile_meta": {"watermark_ms": watermark_ms},
            }
            cur = self._conn.execute(
                "INSERT INTO sublim_checkpoints (program_version, generation_id, step_index, lock_epoch, "
                "state_json, digest_hex, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (program_version, generation_id, ramp_state.step_index, next_epoch,
                 json.dumps(snapshot, sort_keys=True), digest_hex, now_ms),
            )
            commit_row = self._conn.execute("SELECT * FROM shelf_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            ckpt_row = self._conn.execute("SELECT * FROM sublim_checkpoints WHERE checkpoint_id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_commit(commit_row), self._row_to_checkpoint(ckpt_row), next_epoch

    def rollback_to_version(
        self, target_version: str, expected_epoch: int | None = None, reason: str = "operator_rollback",
    ) -> RollbackReceipt:
        """Atomically activate target_version and locate its latest isolated checkpoint."""
        with self._immediate_tx():
            active_row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise ProgramVersionNotFoundError("no active program")
            prev_version, cur_epoch = str(active_row["program_version"]), int(active_row["lock_epoch"])
            if expected_epoch is not None and cur_epoch != expected_epoch:
                raise OptimisticLockConflictError(f"rollback lock_epoch mismatch: expected {expected_epoch}, got {cur_epoch}")
            target_row = self._conn.execute("SELECT * FROM lyo_programs WHERE program_version = ?", (target_version,)).fetchone()
            if target_row is None:
                raise ProgramVersionNotFoundError(f"unknown program version {target_version!r}")

            new_epoch = max(cur_epoch, int(target_row["lock_epoch"])) + 1
            self._conn.execute("UPDATE lyo_programs SET active = 0")
            self._conn.execute("UPDATE lyo_programs SET active = 1, lock_epoch = ? WHERE program_version = ?", (new_epoch, target_version))
            max_gen_row = self._conn.execute("SELECT COALESCE(MAX(generation_id), 0) AS max_gen FROM sublim_checkpoints").fetchone()
            new_gen = int(max_gen_row["max_gen"]) + 1 if max_gen_row else 1
            restored_row = self._conn.execute(
                "SELECT * FROM sublim_checkpoints WHERE program_version = ? ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            updated_target = self._conn.execute("SELECT * FROM lyo_programs WHERE program_version = ?", (target_version,)).fetchone()
            return RollbackReceipt(
                prev_version, self._row_to_program(updated_target), new_gen,
                (self._row_to_checkpoint(restored_row) if restored_row else None), reason,
            )

    def get_latest_checkpoint(self, program_version: str | None = None) -> SublimCheckpointRecord | None:
        with self._lock:
            if program_version is not None:
                row = self._conn.execute(
                    "SELECT * FROM sublim_checkpoints WHERE program_version = ? ORDER BY checkpoint_id DESC LIMIT 1",
                    (program_version,),
                ).fetchone()
            else:
                row = self._conn.execute("SELECT * FROM sublim_checkpoints ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            return self._row_to_checkpoint(row) if row else None

    def list_recent_commits(self, limit: int = 20) -> list[ShelfCommitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM shelf_commits ORDER BY committed_at_ms DESC, commit_key DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]
