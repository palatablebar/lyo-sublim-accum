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
    ShadowTransitionReceipt,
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
    """CREATE TABLE IF NOT EXISTS shadow_trials (
        trial_seq INTEGER PRIMARY KEY AUTOINCREMENT, trial_key TEXT NOT NULL UNIQUE,
        trial_program_version TEXT NOT NULL, production_program_version TEXT NOT NULL,
        generation_id INTEGER NOT NULL, started_lock_epoch INTEGER NOT NULL,
        started_at_ms INTEGER NOT NULL, status TEXT NOT NULL,
        state_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS audit_events (
        event_seq INTEGER PRIMARY KEY AUTOINCREMENT, event_key TEXT NOT NULL UNIQUE,
        event_type TEXT NOT NULL, production_program_version TEXT NOT NULL,
        trial_program_version TEXT NOT NULL DEFAULT '', generation_id INTEGER NOT NULL,
        commit_key TEXT NOT NULL DEFAULT '', payload_json TEXT NOT NULL,
        prev_digest TEXT NOT NULL, digest_hex TEXT NOT NULL, created_at_ms INTEGER NOT NULL)""",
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

    # ------------------------------------------------------------------ programs

    def get_active_program(self) -> LyoProgramVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if row is None:
                raise ProgramVersionNotFoundError("no active lyophilization program found")
            return self._row_to_program(row)

    def get_program(self, program_version: str) -> LyoProgramVersion:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM lyo_programs WHERE program_version = ?", (program_version,)
            ).fetchone()
            if row is None:
                raise ProgramVersionNotFoundError(f"unknown program version {program_version!r}")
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

    # ------------------------------------------------------------------- commits

    def record_commit_and_checkpoint(
        self, commit_key: str, program_version: str, generation_id: int, expected_epoch: int,
        watermark_ms: int, active_count: int, masked_count: int, isolated_count: int,
        retracted_count: int, digest_hex: str, payload: dict[str, Any],
        shard_state: ShardAccumulatorState, ramp_state: RampAccumulatorState,
        shadow_state: dict[str, Any] | None = None,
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

            trial_key = ""
            if shadow_state is not None:
                trial_key = str(shadow_state.get("trial_key", ""))
                updated = self._conn.execute(
                    "UPDATE shadow_trials SET state_json = ?, status = ?, updated_at_ms = ? "
                    "WHERE trial_key = ? AND status = 'active'",
                    (json.dumps(shadow_state, sort_keys=True), str(shadow_state.get("status", "active")),
                     now_ms, trial_key),
                )
                if updated.rowcount == 0:
                    raise OptimisticLockConflictError(f"shadow trial {trial_key!r} is no longer active")

            snapshot = {
                "shard_state": shard_state.to_serializable(),
                "ramp_state": ramp_state.to_serializable(),
                "shadow_trial_state": shadow_state,
                "shard_reconcile_meta": {"watermark_ms": watermark_ms, "commit_key": commit_key},
            }
            cur = self._conn.execute(
                "INSERT INTO sublim_checkpoints (program_version, generation_id, step_index, lock_epoch, "
                "state_json, digest_hex, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (program_version, generation_id, ramp_state.step_index, next_epoch,
                 json.dumps(snapshot, sort_keys=True), digest_hex, now_ms),
            )

            self._append_audit_event(
                event_key=f"commit:{commit_key}",
                event_type="shelf_commit",
                production_program_version=program_version,
                trial_program_version=str(shadow_state.get("trial_program_version", "")) if shadow_state else "",
                generation_id=generation_id,
                commit_key=commit_key,
                payload={
                    "digest_hex": digest_hex,
                    "watermark_ms": watermark_ms,
                    "active_count": active_count,
                    "masked_count": masked_count,
                    "isolated_count": isolated_count,
                    "retracted_count": retracted_count,
                    "trial_key": trial_key,
                },
            )

            commit_row = self._conn.execute("SELECT * FROM shelf_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            ckpt_row = self._conn.execute("SELECT * FROM sublim_checkpoints WHERE checkpoint_id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_commit(commit_row), self._row_to_checkpoint(ckpt_row), next_epoch

    # ------------------------------------------------------------- audit chain

    def _last_audit_digest(self) -> str:
        row = self._conn.execute(
            "SELECT digest_hex FROM audit_events ORDER BY event_seq DESC LIMIT 1"
        ).fetchone()
        return str(row["digest_hex"]) if row else "GENESIS"

    def _append_audit_event(
        self, event_key: str, event_type: str, production_program_version: str,
        trial_program_version: str, generation_id: int, commit_key: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Append one chained audit event inside the caller's IMMEDIATE transaction."""
        existing = self._conn.execute(
            "SELECT * FROM audit_events WHERE event_key = ?", (event_key,)
        ).fetchone()
        if existing is not None:
            return {
                "event_seq": int(existing["event_seq"]),
                "event_key": str(existing["event_key"]),
                "event_type": str(existing["event_type"]),
                "prev_digest": str(existing["prev_digest"]),
                "digest_hex": str(existing["digest_hex"]),
                "created_at_ms": int(existing["created_at_ms"]),
                "deduplicated": True,
            }

        import hashlib

        prev_digest = self._last_audit_digest()
        now_ms = int(time.time() * 1000)
        canonical = json.dumps(
            {
                "event_key": event_key,
                "event_type": event_type,
                "production_program_version": production_program_version,
                "trial_program_version": trial_program_version,
                "generation_id": int(generation_id),
                "commit_key": commit_key,
                "payload": payload,
                "prev_digest": prev_digest,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest_hex = hashlib.sha256(canonical).hexdigest()[:32]
        cur = self._conn.execute(
            "INSERT INTO audit_events (event_key, event_type, production_program_version, "
            "trial_program_version, generation_id, commit_key, payload_json, prev_digest, digest_hex, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (event_key, event_type, production_program_version, trial_program_version, int(generation_id),
             commit_key, json.dumps(payload, sort_keys=True), prev_digest, digest_hex, now_ms),
        )
        return {
            "event_seq": int(cur.lastrowid),
            "event_key": event_key,
            "event_type": event_type,
            "prev_digest": prev_digest,
            "digest_hex": digest_hex,
            "created_at_ms": now_ms,
            "deduplicated": False,
        }

    def list_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_events ORDER BY event_seq DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
            return [self._row_to_audit_event(r) for r in rows]

    def audit_chain_head(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM audit_events ORDER BY event_seq DESC LIMIT 1"
            ).fetchone()
            count_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM audit_events").fetchone()
            if row is None:
                return {"event_count": 0, "head_event_key": "", "head_digest": "GENESIS"}
            return {
                "event_count": int(count_row["cnt"]) if count_row else 0,
                "head_event_key": str(row["event_key"]),
                "head_digest": str(row["digest_hex"]),
                "head_event_seq": int(row["event_seq"]),
            }

    def _row_to_audit_event(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "event_seq": int(r["event_seq"]),
            "event_key": str(r["event_key"]),
            "event_type": str(r["event_type"]),
            "production_program_version": str(r["production_program_version"]),
            "trial_program_version": str(r["trial_program_version"]),
            "generation_id": int(r["generation_id"]),
            "commit_key": str(r["commit_key"]),
            "payload": json.loads(str(r["payload_json"])),
            "prev_digest": str(r["prev_digest"]),
            "digest_hex": str(r["digest_hex"]),
            "created_at_ms": int(r["created_at_ms"]),
        }

    # -------------------------------------------------------------- shadow trials

    def _row_to_shadow(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "trial_seq": int(r["trial_seq"]),
            "trial_key": str(r["trial_key"]),
            "trial_program_version": str(r["trial_program_version"]),
            "production_program_version": str(r["production_program_version"]),
            "generation_id": int(r["generation_id"]),
            "started_lock_epoch": int(r["started_lock_epoch"]),
            "started_at_ms": int(r["started_at_ms"]),
            "status": str(r["status"]),
            "state": json.loads(str(r["state_json"])) if r["state_json"] else {},
            "updated_at_ms": int(r["updated_at_ms"]),
        }

    def get_shadow_trial(self, trial_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE trial_key = ?", (trial_key,)
            ).fetchone()
            return self._row_to_shadow(row) if row else None

    def get_active_shadow_trial(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE status = 'active' ORDER BY trial_seq DESC LIMIT 1"
            ).fetchone()
            return self._row_to_shadow(row) if row else None

    def start_shadow_trial(
        self, trial_key: str, trial_program_version: str, production_program_version: str,
        expected_epoch: int, state: dict[str, Any], started_at_ms: int | None = None,
    ) -> dict[str, Any]:
        """Register an isolated-generation shadow trial without touching production output."""
        now_ms = started_at_ms if started_at_ms is not None else int(time.time() * 1000)
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE trial_key = ?", (trial_key,)
            ).fetchone()
            if existing is not None:
                row = self._row_to_shadow(existing)
                if (
                    row["status"] == "active"
                    and row["trial_program_version"] == trial_program_version
                    and row["production_program_version"] == production_program_version
                ):
                    return row
                raise OptimisticLockConflictError(f"shadow trial {trial_key!r} already exists with status {row['status']!r}")

            active_row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise ProgramVersionNotFoundError("no active program")
            if str(active_row["program_version"]) != production_program_version:
                raise OptimisticLockConflictError(
                    f"shadow trial targets production {production_program_version!r}, active is {active_row['program_version']!r}"
                )
            if int(active_row["lock_epoch"]) != int(expected_epoch):
                raise OptimisticLockConflictError(
                    f"expected lock_epoch={expected_epoch}, observed {active_row['lock_epoch']}"
                )
            if trial_program_version == production_program_version:
                raise OptimisticLockConflictError("shadow trial must target a different program than production")
            target_row = self._conn.execute(
                "SELECT * FROM lyo_programs WHERE program_version = ?", (trial_program_version,)
            ).fetchone()
            if target_row is None:
                raise ProgramVersionNotFoundError(f"unknown program version {trial_program_version!r}")
            clash = self._conn.execute("SELECT trial_key FROM shadow_trials WHERE status = 'active' LIMIT 1").fetchone()
            if clash is not None:
                raise OptimisticLockConflictError(
                    f"an active shadow trial {str(clash['trial_key'])!r} is already running"
                )

            cur = self._conn.execute(
                "INSERT INTO shadow_trials (trial_key, trial_program_version, production_program_version, "
                "generation_id, started_lock_epoch, started_at_ms, status, state_json, updated_at_ms) "
                "VALUES (?, ?, ?, 0, ?, ?, 'active', ?, ?)",
                (trial_key, trial_program_version, production_program_version,
                 int(expected_epoch), now_ms, json.dumps(state, sort_keys=True), now_ms),
            )
            # Dedicated negative generation namespace keeps trial digests/checkpoints
            # from ever colliding with positive in-production generations.
            trial_seq = int(cur.lastrowid)
            generation_id = -trial_seq
            self._conn.execute(
                "UPDATE shadow_trials SET generation_id = ? WHERE trial_seq = ?", (generation_id, trial_seq)
            )
            persisted_state = dict(state)
            persisted_state["generation_id"] = generation_id
            self._conn.execute(
                "UPDATE shadow_trials SET state_json = ? WHERE trial_seq = ?",
                (json.dumps(persisted_state, sort_keys=True), trial_seq),
            )
            self._append_audit_event(
                event_key=f"shadow_trial_started:{trial_key}",
                event_type="shadow_trial_started",
                production_program_version=production_program_version,
                trial_program_version=trial_program_version,
                generation_id=generation_id,
                commit_key="",
                payload={"trial_key": trial_key, "started_at_ms": now_ms},
            )
            row = self._conn.execute("SELECT * FROM shadow_trials WHERE trial_seq = ?", (trial_seq,)).fetchone()
            return self._row_to_shadow(row)

    def promote_shadow_trial(
        self, trial_key: str, expected_epoch: int, evidence_digest: str,
        reason_codes: list[str], metrics: dict[str, Any],
        shard_state: ShardAccumulatorState | None = None,
        ramp_state: RampAccumulatorState | None = None,
        reduction_digest: str = "",
    ) -> ShadowTransitionReceipt:
        """Atomically activate the trial program as production and bump its generation."""
        with self._immediate_tx():
            trial_row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE trial_key = ?", (trial_key,)
            ).fetchone()
            if trial_row is None:
                raise ProgramVersionNotFoundError(f"unknown shadow trial {trial_key!r}")
            trial = self._row_to_shadow(trial_row)
            if trial["status"] != "active":
                raise OptimisticLockConflictError(f"shadow trial {trial_key!r} is {trial['status']!r}, not active")

            active_row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise ProgramVersionNotFoundError("no active program")
            if str(active_row["program_version"]) != trial["production_program_version"]:
                raise OptimisticLockConflictError(
                    f"shadow trial {trial_key!r} belongs to production {trial['production_program_version']!r}, "
                    f"active is {active_row['program_version']!r}"
                )
            cur_epoch = int(active_row["lock_epoch"])
            if int(expected_epoch) != cur_epoch:
                raise OptimisticLockConflictError(f"expected lock_epoch={expected_epoch}, observed {cur_epoch}")
            target_row = self._conn.execute(
                "SELECT * FROM lyo_programs WHERE program_version = ?", (trial["trial_program_version"],)
            ).fetchone()
            if target_row is None:
                raise ProgramVersionNotFoundError(f"unknown program version {trial['trial_program_version']!r}")

            new_epoch = max(cur_epoch, int(target_row["lock_epoch"])) + 1
            max_gen_row = self._conn.execute("SELECT COALESCE(MAX(generation_id), 0) AS max_gen FROM sublim_checkpoints").fetchone()
            new_gen = max(int(max_gen_row["max_gen"]), 0) + 1
            self._conn.execute("UPDATE lyo_programs SET active = 0")
            self._conn.execute(
                "UPDATE lyo_programs SET active = 1, lock_epoch = ? WHERE program_version = ?",
                (new_epoch, trial["trial_program_version"]),
            )
            self._conn.execute(
                "UPDATE shadow_trials SET status = 'promoted', updated_at_ms = ? WHERE trial_key = ?",
                (int(time.time() * 1000), trial_key),
            )
            # Persist the adopted trial accumulators as the new production checkpoint so
            # a restart resumes exactly from the state that was promoted.
            if shard_state is not None and ramp_state is not None:
                adopted_shard = shard_state.to_serializable()
                adopted_shard["program_version"] = trial["trial_program_version"]
                adopted_shard["generation_id"] = new_gen
                adopted_ramp = ramp_state.to_serializable()
                adopted_ramp["program_version"] = trial["trial_program_version"]
                adopted_ramp["generation_id"] = new_gen
                snapshot = {
                    "shard_state": adopted_shard,
                    "ramp_state": adopted_ramp,
                    "promotion": {
                        "trial_key": trial_key,
                        "evidence_digest": evidence_digest,
                        "previous_program_version": trial["production_program_version"],
                    },
                    "shard_reconcile_meta": {"promoted_from_trial": trial_key},
                }
                self._conn.execute(
                    "INSERT INTO sublim_checkpoints (program_version, generation_id, step_index, lock_epoch, "
                    "state_json, digest_hex, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (trial["trial_program_version"], new_gen, int(adopted_ramp.get("step_index", 0)),
                     new_epoch, json.dumps(snapshot, sort_keys=True), reduction_digest or evidence_digest,
                     int(time.time() * 1000)),
                )
            audit = self._append_audit_event(
                event_key=f"shadow_trial_promoted:{trial_key}",
                event_type="shadow_trial_promoted",
                production_program_version=trial["trial_program_version"],
                trial_program_version=trial["production_program_version"],
                generation_id=new_gen,
                commit_key="",
                payload={
                    "trial_key": trial_key,
                    "previous_program_version": trial["production_program_version"],
                    "evidence_digest": evidence_digest,
                    "reason_codes": list(reason_codes),
                    "metrics": metrics,
                    "new_lock_epoch": new_epoch,
                    "new_generation_id": new_gen,
                },
            )
            updated_target = self._conn.execute(
                "SELECT * FROM lyo_programs WHERE program_version = ?", (trial["trial_program_version"],)
            ).fetchone()
            return ShadowTransitionReceipt(
                action="promote",
                trial_key=trial_key,
                trial_program_version=trial["trial_program_version"],
                previous_program_version=trial["production_program_version"],
                active_program=self._row_to_program(updated_target),
                new_generation_id=new_gen,
                lock_epoch=new_epoch,
                evidence_digest=evidence_digest,
                reason_codes=tuple(reason_codes),
                metrics=dict(metrics),
                audit_digest=str(audit["digest_hex"]),
            )

    def abort_shadow_trial(
        self, trial_key: str, expected_epoch: int, reason: str,
        evidence_digest: str = "", reason_codes: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> ShadowTransitionReceipt:
        """Atomically stop a trial while leaving production untouched."""
        with self._immediate_tx():
            trial_row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE trial_key = ?", (trial_key,)
            ).fetchone()
            if trial_row is None:
                raise ProgramVersionNotFoundError(f"unknown shadow trial {trial_key!r}")
            trial = self._row_to_shadow(trial_row)
            if trial["status"] != "active":
                raise OptimisticLockConflictError(f"shadow trial {trial_key!r} is {trial['status']!r}, not active")

            active_row = self._conn.execute("SELECT * FROM lyo_programs WHERE active = 1 LIMIT 1").fetchone()
            if active_row is None:
                raise ProgramVersionNotFoundError("no active program")
            cur_epoch = int(active_row["lock_epoch"])
            if int(expected_epoch) != cur_epoch:
                raise OptimisticLockConflictError(f"expected lock_epoch={expected_epoch}, observed {cur_epoch}")
            if str(active_row["program_version"]) != trial["production_program_version"]:
                raise OptimisticLockConflictError(
                    f"shadow trial {trial_key!r} belongs to production {trial['production_program_version']!r}, "
                    f"active is {active_row['program_version']!r}"
                )

            self._conn.execute(
                "UPDATE shadow_trials SET status = 'aborted', updated_at_ms = ? WHERE trial_key = ?",
                (int(time.time() * 1000), trial_key),
            )
            audit = self._append_audit_event(
                event_key=f"shadow_trial_aborted:{trial_key}",
                event_type="shadow_trial_aborted",
                production_program_version=trial["production_program_version"],
                trial_program_version=trial["trial_program_version"],
                generation_id=trial["generation_id"],
                commit_key="",
                payload={
                    "trial_key": trial_key,
                    "reason": reason,
                    "evidence_digest": evidence_digest,
                    "reason_codes": list(reason_codes or []),
                    "metrics": dict(metrics or {}),
                    "new_lock_epoch": cur_epoch,
                },
            )
            return ShadowTransitionReceipt(
                action="abort",
                trial_key=trial_key,
                trial_program_version=trial["trial_program_version"],
                previous_program_version=trial["production_program_version"],
                active_program=self._row_to_program(active_row),
                new_generation_id=trial["generation_id"],
                lock_epoch=cur_epoch,
                evidence_digest=evidence_digest,
                reason_codes=tuple(reason_codes or []),
                metrics=dict(metrics or {}),
                audit_digest=str(audit["digest_hex"]),
            )

    def verify_audit_chain(self, limit: int | None = None) -> dict[str, Any]:
        """Re-walk the audit chain from GENESIS and detect breaks or duplicate keys."""
        with self._lock:
            if limit is None:
                rows = self._conn.execute("SELECT * FROM audit_events ORDER BY event_seq ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_events ORDER BY event_seq DESC LIMIT ?", (max(1, int(limit)),)
                ).fetchall()[::-1]
            if not rows:
                return {
                    "valid": True, "event_count": 0, "checked_events": 0,
                    "head_digest": "GENESIS", "first_broken_event_key": "",
                }

            import hashlib

            # Verify linkage across whatever prefix is available. When limited, the first
            # checked event's prev_digest is validated against its own canonical digest
            # rather than the (unseen) earlier chain, so truncation never fakes a break.
            valid = True
            first_broken = ""
            prev_expected: str | None = None
            for r in rows:
                event = self._row_to_audit_event(r)
                canonical = json.dumps(
                    {
                        "event_key": event["event_key"],
                        "event_type": event["event_type"],
                        "production_program_version": event["production_program_version"],
                        "trial_program_version": event["trial_program_version"],
                        "generation_id": event["generation_id"],
                        "commit_key": event["commit_key"],
                        "payload": event["payload"],
                        "prev_digest": event["prev_digest"],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                recomputed = hashlib.sha256(canonical).hexdigest()[:32]
                if recomputed != event["digest_hex"]:
                    valid, first_broken = False, event["event_key"]
                    break
                if prev_expected is not None and event["prev_digest"] != prev_expected:
                    valid, first_broken = False, event["event_key"]
                    break
                prev_expected = event["digest_hex"]

            head = rows[-1]
            seq_rows = self._conn.execute(
                "SELECT event_key, COUNT(*) AS cnt FROM audit_events GROUP BY event_key HAVING cnt > 1"
            ).fetchall()
            duplicates = [str(r["event_key"]) for r in seq_rows]
            if duplicates:
                valid, first_broken = False, first_broken or duplicates[0]

            return {
                "valid": valid,
                "event_count": int(self._conn.execute("SELECT COUNT(*) AS cnt FROM audit_events").fetchone()["cnt"]),
                "checked_events": len(rows),
                "head_digest": str(head["digest_hex"]),
                "first_broken_event_key": first_broken,
                "duplicate_event_keys": duplicates,
            }

    # ------------------------------------------------------------------ rollback

    def rollback_to_version(
        self, target_version: str, expected_epoch: int | None = None, reason: str = "operator_rollback",
    ) -> RollbackReceipt:
        """Atomically activate target_version, isolate its generation, and abort any live trial."""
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

            aborted_trial_key = ""
            trial_row = self._conn.execute(
                "SELECT * FROM shadow_trials WHERE status = 'active' LIMIT 1"
            ).fetchone()
            if trial_row is not None:
                aborted_trial_key = str(trial_row["trial_key"])
                self._conn.execute(
                    "UPDATE shadow_trials SET status = 'aborted', updated_at_ms = ? WHERE trial_key = ?",
                    (int(time.time() * 1000), aborted_trial_key),
                )
                self._append_audit_event(
                    event_key=f"shadow_trial_aborted:{aborted_trial_key}",
                    event_type="shadow_trial_aborted",
                    production_program_version=prev_version,
                    trial_program_version=str(trial_row["trial_program_version"]),
                    generation_id=int(trial_row["generation_id"]),
                    commit_key="",
                    payload={"trial_key": aborted_trial_key, "reason": f"rollback:{reason}"},
                )

            new_epoch = max(cur_epoch, int(target_row["lock_epoch"])) + 1
            self._conn.execute("UPDATE lyo_programs SET active = 0")
            self._conn.execute("UPDATE lyo_programs SET active = 1, lock_epoch = ? WHERE program_version = ?", (new_epoch, target_version))
            max_gen_row = self._conn.execute("SELECT COALESCE(MAX(generation_id), 0) AS max_gen FROM sublim_checkpoints").fetchone()
            new_gen = int(max_gen_row["max_gen"]) + 1 if max_gen_row else 1
            restored_row = self._conn.execute(
                "SELECT * FROM sublim_checkpoints WHERE program_version = ? ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            audit = self._append_audit_event(
                event_key=f"rollback:{prev_version}->{target_version}:{new_epoch}",
                event_type="program_rollback",
                production_program_version=target_version,
                trial_program_version="",
                generation_id=new_gen,
                commit_key="",
                payload={
                    "previous_program_version": prev_version,
                    "target_program_version": target_version,
                    "reason": reason,
                    "aborted_trial_key": aborted_trial_key,
                    "new_lock_epoch": new_epoch,
                },
            )
            updated_target = self._conn.execute("SELECT * FROM lyo_programs WHERE program_version = ?", (target_version,)).fetchone()
            return RollbackReceipt(
                prev_version, self._row_to_program(updated_target), new_gen,
                (self._row_to_checkpoint(restored_row) if restored_row else None), reason,
                aborted_trial_key=aborted_trial_key,
                audit_digest=str(audit["digest_hex"]),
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
