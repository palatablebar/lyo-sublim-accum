"""Top-level lyophilization sublimation accumulation and version orchestration engine."""

from __future__ import annotations

import copy
import threading
from typing import Any, Sequence

from .collapse_risk_gate.models import CollapseGateConfig
from .collapse_risk_gate.service import CollapseRiskGateService
from .condenser_shard_sum.models import ShardAccumulatorState
from .condenser_shard_sum.service import CondenserShardSumService
from .lyo_version_store.models import (
    LyoProgramVersion,
    OptimisticLockConflictError,
    RollbackReceipt,
)
from .lyo_version_store.service import LyoVersionStoreService
from .shelf_ramp_step.models import RampAccumulatorState, RampStepConfig, StaleGenerationError
from .shelf_ramp_step.service import ShelfRampStepService
from .sublim_flux_align.models import FluxAlignSpec
from .sublim_flux_align.service import SublimFluxAlignService
from .sublim_parity_probe.models import SyntheticWorkloadSpec
from .sublim_parity_probe.service import SublimParityProbeService
from .vial_shelf_intake.models import IntakeWatermarkPolicy, VialShelfSample
from .vial_shelf_intake.service import VialShelfIntakeService


class LyoSublimAccumEngine:
    """Coordinates intake, alignment, fixed-point reduction, gating, ramping, and SQLite state."""

    def __init__(self, db_path: str = ":memory:", max_ledger_entries: int = 2048) -> None:
        self._lock = threading.RLock()
        self._store = LyoVersionStoreService(db_path=db_path)
        self._intake = VialShelfIntakeService()
        self._align = SublimFluxAlignService()
        self._shard_sum = CondenserShardSumService()
        self._risk_gate = CollapseRiskGateService()
        self._ramp_step = ShelfRampStepService()
        self._probe = SublimParityProbeService()
        self._max_ledger_entries = max_ledger_entries

        active_prog = self._store.get_active_program()
        latest_ckpt = self._store.get_latest_checkpoint(active_prog.program_version)
        if latest_ckpt is not None:
            snap = latest_ckpt.state_snapshot
            self._generation_id = latest_ckpt.generation_id
            self._shard_state = ShardAccumulatorState.from_serializable(snap.get("shard_state", {}))
            self._shard_state.max_ledger_entries = self._max_ledger_entries
            self._ramp_state = RampAccumulatorState.from_serializable(snap.get("ramp_state", {}))
        else:
            self._generation_id = 1
            self._shard_state = self._shard_sum.create_state(active_prog.program_version, 1, self._max_ledger_entries)
            self._ramp_state = self._ramp_step.create_state(active_prog.program_version, 1)

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def build_versioned_configs(
        self, program: LyoProgramVersion, watermark_ms: int,
    ) -> tuple[IntakeWatermarkPolicy, FluxAlignSpec, CollapseGateConfig, RampStepConfig]:
        """Propagate the active lyophilization program across four downstream modules."""
        ver = program.program_version
        return (
            IntakeWatermarkPolicy(watermark_ms=watermark_ms, program_version=ver),
            FluxAlignSpec(program_version=ver, flux_baseline_gm2h=program.flux_baseline_gm2h),
            CollapseGateConfig(program_version=ver, collapse_limit_c=program.collapse_limit_c, outlier_z_limit=program.outlier_z_limit),
            RampStepConfig(program_version=ver, ramp_lr=program.ramp_lr, max_grad_norm=program.max_grad_norm),
        )

    def submit_shelf_batch(
        self, samples: Sequence[VialShelfSample], watermark_ms: int, commit_key: str,
        expected_epoch: int | None = None, program_version: str | None = None,
    ) -> dict[str, Any]:
        """Process a shelf telemetry batch transactionally with idempotency and optimistic lock."""
        if not commit_key or not commit_key.strip():
            raise ValueError("commit_key must be a non-empty string")

        with self._lock:
            active_prog = self._store.get_active_program()
            if program_version is not None and program_version != active_prog.program_version:
                raise StaleGenerationError(f"batch targets {program_version!r}, active is {active_prog.program_version!r}")

            target_epoch = active_prog.lock_epoch if expected_epoch is None else int(expected_epoch)
            policy, align_spec, gate_cfg, ramp_cfg = self.build_versioned_configs(active_prog, watermark_ms)

            intake_res = self._intake.ingest(samples, policy)
            aligned = self._align.align_batch(intake_res.records, align_spec)
            gate_dec = self._risk_gate.evaluate_batch(aligned.frames, gate_cfg)

            candidate_shard = copy.deepcopy(self._shard_state)
            candidate_ramp = copy.deepcopy(self._ramp_state)
            retract_res = self._shard_sum.apply_retractions(candidate_shard, intake_res.retraction_ids)

            batch_shard = self._shard_sum.create_state(active_prog.program_version, self._generation_id, self._max_ledger_entries)
            self._shard_sum.apply_frames(batch_shard, aligned.frames, isolated_sample_ids=gate_dec.isolated_sample_ids)
            batch_report = self._shard_sum.finalize_report(batch_shard)

            candidate_shard = self._shard_sum.merge_states([candidate_shard, batch_shard], active_prog.program_version, self._generation_id)
            global_report = self._shard_sum.finalize_report(candidate_shard)
            self._ramp_step.accumulate_from_report(candidate_ramp, batch_report)
            step_res = self._ramp_step.finalize_step(candidate_ramp, ramp_cfg, gate_decision=gate_dec)

            payload_summary = {
                "intake": intake_res.to_summary(),
                "alignment": aligned.to_summary(),
                "collapse_gate": gate_dec.to_summary(),
                "batch_reduction": batch_report.to_dict(),
                "global_reduction": global_report.to_dict(),
                "ramp_step": step_res.to_dict(),
                "retracted_ids": list(retract_res.retracted_ids),
            }
            commit_rec, ckpt_rec, next_epoch = self._store.record_commit_and_checkpoint(
                commit_key, active_prog.program_version, self._generation_id, target_epoch,
                watermark_ms, batch_report.active_count, batch_report.masked_count,
                len(gate_dec.isolated_sample_ids), retract_res.retracted_count,
                global_report.digest_hex, payload_summary, candidate_shard, candidate_ramp,
            )
            if not commit_rec.deduplicated:
                self._shard_state, self._ramp_state = candidate_shard, candidate_ramp

            return {
                "commit_key": commit_rec.commit_key,
                "deduplicated": commit_rec.deduplicated,
                "program_version": commit_rec.program_version,
                "generation_id": commit_rec.generation_id,
                "lock_epoch": next_epoch,
                "checkpoint_id": ckpt_rec.checkpoint_id if ckpt_rec else None,
                "digest_hex": commit_rec.digest_hex,
                "summary": commit_rec.payload,
            }

    def rollback_program(
        self, target_version: str, expected_epoch: int | None = None, reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        """Switch or roll back the active lyophilization program and isolate stale accumulators."""
        with self._lock:
            receipt: RollbackReceipt = self._store.rollback_to_version(target_version, expected_epoch, reason)
            self._generation_id = receipt.new_generation_id
            ver = receipt.active_program.program_version
            if receipt.restored_checkpoint is not None:
                snap = receipt.restored_checkpoint.state_snapshot
                restored_shard = ShardAccumulatorState.from_serializable(snap.get("shard_state", {}))
                restored_shard.program_version = ver
                restored_shard.generation_id = self._generation_id
                restored_shard.max_ledger_entries = self._max_ledger_entries
                self._shard_state = restored_shard
                restored_ramp = RampAccumulatorState.from_serializable(snap.get("ramp_state", {}))
                reset_ev = self._ramp_step.switch_generation(
                    self._ramp_state, ver, self._generation_id, False,
                    restored_ramp.ramp_weights, restored_ramp.step_index,
                )
            else:
                self._shard_state = self._shard_sum.create_state(ver, self._generation_id, self._max_ledger_entries)
                reset_ev = self._ramp_step.switch_generation(self._ramp_state, ver, self._generation_id, True)
            return {
                "rollback": receipt.to_dict(),
                "generation_reset": {
                    "previous_version": reset_ev.previous_version,
                    "previous_generation": reset_ev.previous_generation,
                    "new_version": reset_ev.new_version,
                    "new_generation": reset_ev.new_generation,
                    "discarded_pending_samples": reset_ev.discarded_pending_samples,
                },
            }

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return active program version, fixed-point accumulator report, and latest checkpoint."""
        with self._lock:
            prog = self._store.get_active_program()
            latest_ckpt = self._store.get_latest_checkpoint(prog.program_version)
            return {
                "active_program": prog.to_dict(),
                "generation_id": self._generation_id,
                "reduction": self._shard_sum.finalize_report(self._shard_state).to_dict(),
                "ramp_state": self._ramp_state.to_serializable(),
                "latest_checkpoint": latest_ckpt.to_dict() if latest_ckpt else None,
                "available_programs": [p.program_version for p in self._store.list_programs()],
            }

    def get_audit_report(self, limit: int = 20) -> dict[str, Any]:
        """Return recent commit audit logs and aggregated quarantine/isolation totals."""
        with self._lock:
            commits = self._store.list_recent_commits(limit=limit)
            prog = self._store.get_active_program()
            return {
                "active_program_version": prog.program_version,
                "lock_epoch": prog.lock_epoch,
                "generation_id": self._generation_id,
                "commit_count": len(commits),
                "totals": {
                    "active": sum(c.active_count for c in commits),
                    "masked": sum(c.masked_count for c in commits),
                    "isolated": sum(c.isolated_count for c in commits),
                    "retracted": sum(c.retracted_count for c in commits),
                },
                "commits": [c.to_dict() for c in commits],
            }

    def run_demo(self, sample_count: int = 48, seed: int = 9912) -> dict[str, Any]:
        """Execute a complete lyophilization batch demo with five-mode parity verification."""
        prog = self._store.get_active_program()
        spec = SyntheticWorkloadSpec(sample_count=sample_count, seed=seed, program_version=prog.program_version)
        samples = self._probe.generate_synthetic_samples(spec)
        policy, align_spec, gate_cfg, ramp_cfg = self.build_versioned_configs(prog, spec.watermark_ms)
        parity = self._probe.verify_five_mode_parity(samples, policy, align_spec, gate_cfg, ramp_cfg, seed=seed)
        commit_res = self.submit_shelf_batch(samples, spec.watermark_ms, f"demo-{seed}-{sample_count}")
        return {
            "active_program_version": commit_res["program_version"],
            "watermark_ms": spec.watermark_ms,
            "checkpoint_digest": commit_res["digest_hex"],
            "batch_parity_max_delta": parity.max_abs_diff,
            "batch_parity_passed": parity.passed,
            "isolated_count": commit_res["summary"]["collapse_gate"]["isolated_count"],
            "masked_count": commit_res["summary"]["intake"]["masked_count"],
            "future_quarantined_count": commit_res["summary"]["intake"]["future_quarantined_count"],
            "recommended_ramp_c_per_min": commit_res["summary"]["ramp_step"]["recommended_ramp_c_per_min"],
        }

    def run_fault_replay(self, seed: int = 9912, sample_count: int = 36) -> dict[str, Any]:
        """Replay five-mode parity, lock conflict, idempotency, rollback, and late retraction."""
        prog = self._store.get_active_program()
        spec = SyntheticWorkloadSpec(sample_count=sample_count, seed=seed, program_version=prog.program_version, high_baseline_offset=1e8)
        samples = self._probe.generate_synthetic_samples(spec)
        policy, _, gate_cfg, ramp_cfg = self.build_versioned_configs(prog, spec.watermark_ms)
        high_align = FluxAlignSpec(program_version=prog.program_version, flux_baseline_gm2h=1e8 + prog.flux_baseline_gm2h)
        parity = self._probe.verify_five_mode_parity(samples, policy, high_align, gate_cfg, ramp_cfg, seed=seed)

        normal_spec = SyntheticWorkloadSpec(sample_count=16, seed=seed + 1, program_version=prog.program_version, include_future=False, include_collapse_outlier=False)
        batch_samples = self._probe.generate_synthetic_samples(normal_spec)
        first = self.submit_shelf_batch(batch_samples, normal_spec.watermark_ms, f"fault-commit-{seed}")
        replay = self.submit_shelf_batch(batch_samples, normal_spec.watermark_ms, f"fault-commit-{seed}")

        lock_conflict_caught = False
        try:
            self.submit_shelf_batch(batch_samples, normal_spec.watermark_ms, f"fault-stale-epoch-{seed}", expected_epoch=0)
        except OptimisticLockConflictError:
            lock_conflict_caught = True

        t0 = batch_samples[0]
        retract_sample = VialShelfSample(**{**t0.to_dict(), "retract": True})
        retract_res = self.submit_shelf_batch([retract_sample], normal_spec.watermark_ms, f"fault-retract-{seed}")

        rb_v2 = self.rollback_program("lyo-v2", reason="fault_replay_switch")
        stale_ver_rejected = False
        try:
            self.submit_shelf_batch(batch_samples, normal_spec.watermark_ms, f"fault-stale-ver-{seed}", program_version="lyo-v1")
        except StaleGenerationError:
            stale_ver_rejected = True
        rb_v1 = self.rollback_program("lyo-v1", reason="fault_replay_restore")

        passed = (
            parity.passed and (not first["deduplicated"]) and replay["deduplicated"]
            and lock_conflict_caught and len(retract_res["summary"]["retracted_ids"]) == 1
            and stale_ver_rejected and rb_v2["rollback"]["active_program"]["program_version"] == "lyo-v2"
            and rb_v1["rollback"]["active_program"]["program_version"] == "lyo-v1"
        )
        return {
            "passed": passed,
            "parity_max_abs_diff": parity.max_abs_diff,
            "parity_all_digests_match": parity.all_digests_match,
            "idempotent_replay_deduplicated": replay["deduplicated"],
            "optimistic_lock_conflict_caught": lock_conflict_caught,
            "late_retraction_applied": retract_res["summary"]["retracted_ids"],
            "stale_version_rejected": stale_ver_rejected,
            "restored_version": rb_v1["rollback"]["active_program"]["program_version"],
        }
