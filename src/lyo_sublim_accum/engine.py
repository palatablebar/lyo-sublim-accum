"""Top-level lyophilization sublimation accumulation and version orchestration engine."""

from __future__ import annotations

import copy
import threading
import time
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
from .shadow_release.models import (
    ShadowPromotionDecision,
    ShadowPromotionNotReadyError,
    ShadowTrialPolicy,
    ShadowTrialState,
    ShadowTrialStateError,
)
from .shadow_release.service import ShadowReleaseDecider
from .sublim_flux_align.models import FluxAlignSpec
from .sublim_flux_align.service import SublimFluxAlignService
from .sublim_parity_probe.models import SyntheticWorkloadSpec
from .sublim_parity_probe.service import SublimParityProbeService
from .vial_shelf_intake.models import IntakeWatermarkPolicy, VialShelfSample
from .vial_shelf_intake.service import VialShelfIntakeService


def _now_ms() -> int:
    return int(time.time() * 1000)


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
        self._decider = ShadowReleaseDecider()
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

        # An in-flight shadow trial survives restarts through the trial table, which is
        # the source of truth; its accumulators live inside the persisted state JSON.
        self._shadow_trial: ShadowTrialState | None = None
        self._last_shadow_decision: dict[str, Any] | None = None
        trial_row = self._store.get_active_shadow_trial()
        if trial_row is not None:
            self._restore_shadow_from_row(trial_row)

    def _restore_shadow_from_row(self, trial_row: dict[str, Any]) -> None:
        trial = ShadowTrialState.from_serializable(
            trial_row["state"], max_ledger_entries=self._max_ledger_entries
        )
        trial.shard_state.program_version = trial_row["trial_program_version"]
        trial.shard_state.generation_id = trial_row["generation_id"]
        trial.ramp_state.program_version = trial_row["trial_program_version"]
        trial.ramp_state.generation_id = trial_row["generation_id"]
        self._shadow_trial = trial
        last = trial_row["state"].get("last_decision")
        self._last_shadow_decision = dict(last) if isinstance(last, dict) else None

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

    # ------------------------------------------------------------- shadow lifecycle

    def start_shadow_trial(
        self, trial_program_version: str, trial_key: str, expected_epoch: int | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start an online shadow trial of a program without interrupting production."""
        if not trial_key or not trial_key.strip():
            raise ValueError("trial_key must be a non-empty string")
        with self._lock:
            active_prog = self._store.get_active_program()
            if trial_program_version == active_prog.program_version:
                raise ShadowTrialStateError(
                    "shadow trial must target a program other than the active production program"
                )
            epoch = active_prog.lock_epoch if expected_epoch is None else int(expected_epoch)
            target_prog = self._store.get_program(trial_program_version)
            trial_policy = ShadowTrialPolicy.from_dict(policy or {}, trial_program_version)
            now_ms = _now_ms()
            trial_state = ShadowTrialState(
                trial_key=trial_key,
                trial_program_version=trial_program_version,
                production_program_version=active_prog.program_version,
                generation_id=0,
                started_lock_epoch=epoch,
                started_at_ms=now_ms,
                policy=trial_policy,
                shard_state=self._shard_sum.create_state(trial_program_version, 0, self._max_ledger_entries),
                ramp_state=self._ramp_step.create_state(trial_program_version, 0),
            )
            row = self._store.start_shadow_trial(
                trial_key, trial_program_version, active_prog.program_version, epoch,
                trial_state.to_serializable(), started_at_ms=now_ms,
            )
            generation_id = row["generation_id"]
            trial_state.generation_id = generation_id
            trial_state.shard_state.generation_id = generation_id
            trial_state.ramp_state.generation_id = generation_id
            self._shadow_trial = trial_state
            self._last_shadow_decision = None
            return {
                "shadow_trial": trial_state.to_summary(),
                "target_program": target_prog.to_dict(),
                "production_program_version": active_prog.program_version,
                "generation_id": generation_id,
                "lock_epoch": epoch,
            }

    def get_shadow_status(self) -> dict[str, Any]:
        """Return the live shadow trial, its policy, evidence, and last verdict."""
        with self._lock:
            active_prog = self._store.get_active_program()
            trial = self._shadow_trial
            return {
                "active_program_version": active_prog.program_version,
                "lock_epoch": active_prog.lock_epoch,
                "production_generation_id": self._generation_id,
                "shadow_trial": trial.to_summary() if trial else None,
                "last_decision": self._last_shadow_decision,
                "audit_chain_head": self._store.audit_chain_head(),
            }

    def _evaluate_shadow_decision(
        self, production_program_version: str, now_ms: int | None = None,
    ) -> ShadowPromotionDecision | None:
        if self._shadow_trial is None:
            return None
        return self._decider.evaluate(
            self._shadow_trial.trial_program_version,
            production_program_version,
            self._shadow_trial.stats,
            self._shadow_trial.policy,
            now_ms if now_ms is not None else _now_ms(),
        )

    def evaluate_shadow_decision(self) -> dict[str, Any]:
        """Expose the system's current promote/hold/abort verdict without acting on it."""
        with self._lock:
            active_prog = self._store.get_active_program()
            decision = self._evaluate_shadow_decision(active_prog.program_version)
            return {
                "decision": decision.to_dict() if decision else None,
                "shadow_trial": self._shadow_trial.to_summary() if self._shadow_trial else None,
            }

    def promote_shadow_trial(self, expected_epoch: int | None = None) -> dict[str, Any]:
        """Promote a trial only when the system verdict is ``promote``."""
        with self._lock:
            if self._shadow_trial is None:
                raise ShadowTrialStateError("no active shadow trial to promote")
            active_prog = self._store.get_active_program()
            decision = self._evaluate_shadow_decision(active_prog.program_version)
            assert decision is not None
            if not decision.should_promote:
                raise ShadowPromotionNotReadyError(
                    f"shadow trial {self._shadow_trial.trial_key!r} is not promotable: "
                    f"{', '.join(decision.reason_codes)}"
                )
            epoch = active_prog.lock_epoch if expected_epoch is None else int(expected_epoch)
            return self._apply_shadow_promotion(decision, epoch)

    def abort_shadow_trial(self, reason: str = "operator_abort", expected_epoch: int | None = None) -> dict[str, Any]:
        """Stop a shadow trial, leaving in-production output untouched."""
        with self._lock:
            if self._shadow_trial is None:
                raise ShadowTrialStateError("no active shadow trial to abort")
            active_prog = self._store.get_active_program()
            epoch = active_prog.lock_epoch if expected_epoch is None else int(expected_epoch)
            decision = self._evaluate_shadow_decision(active_prog.program_version)
            receipt = self._store.abort_shadow_trial(
                self._shadow_trial.trial_key, epoch, reason,
                evidence_digest=decision.evidence_digest if decision else "",
                reason_codes=list(decision.reason_codes) if decision else [],
                metrics=decision.metrics if decision else {},
            )
            if decision is not None:
                self._last_shadow_decision = decision.to_dict()
            self._shadow_trial = None
            return {"shadow_transition": receipt.to_dict(), "production_unchanged": True}

    def _apply_shadow_promotion(self, decision: ShadowPromotionDecision, epoch: int) -> dict[str, Any]:
        """Adopt trial accumulators as the new production generation, audited atomically."""
        trial = self._shadow_trial
        assert trial is not None
        receipt = self._store.promote_shadow_trial(
            trial.trial_key, epoch, decision.evidence_digest,
            list(decision.reason_codes), decision.metrics,
            shard_state=trial.shard_state, ramp_state=trial.ramp_state,
            reduction_digest=self._shard_sum.finalize_report(trial.shard_state).digest_hex,
        )
        new_gen = receipt.new_generation_id
        new_ver = receipt.trial_program_version
        self._generation_id = new_gen
        adopted_shard = copy.deepcopy(trial.shard_state)
        adopted_shard.program_version = new_ver
        adopted_shard.generation_id = new_gen
        adopted_shard.max_ledger_entries = self._max_ledger_entries
        self._shard_state = adopted_shard
        adopted_ramp = copy.deepcopy(trial.ramp_state)
        adopted_ramp.program_version = new_ver
        adopted_ramp.generation_id = new_gen
        self._ramp_state = adopted_ramp
        self._last_shadow_decision = decision.to_dict()
        self._shadow_trial = None
        return {
            "shadow_transition": receipt.to_dict(),
            "decision": decision.to_dict(),
            "generation_reset": {
                "new_version": new_ver,
                "new_generation": new_gen,
                "adopted_active_samples": adopted_shard.active_count,
                "adopted_step_index": adopted_ramp.step_index,
            },
        }

    # ------------------------------------------------------------------ ingestion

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

            # ---- In-production pipeline. Computed exclusively from production state and
            # production configs; the shadow trial below never feeds back into it.
            prod_cand = copy.deepcopy(self._shard_state)
            retract_res = self._shard_sum.apply_retractions(prod_cand, intake_res.retraction_ids)
            prod_batch_shard = self._shard_sum.create_state(
                active_prog.program_version, self._generation_id, self._max_ledger_entries
            )
            self._shard_sum.apply_frames(
                prod_batch_shard, aligned.frames, isolated_sample_ids=gate_dec.isolated_sample_ids
            )
            prod_batch_report = self._shard_sum.finalize_report(prod_batch_shard)
            prod_cand = self._shard_sum.merge_states(
                [prod_cand, prod_batch_shard], active_prog.program_version, self._generation_id
            )
            global_report = self._shard_sum.finalize_report(prod_cand)
            prod_ramp_cand = copy.deepcopy(self._ramp_state)
            self._ramp_step.accumulate_from_report(prod_ramp_cand, prod_batch_report)
            prod_step = self._ramp_step.finalize_step(prod_ramp_cand, ramp_cfg, gate_decision=gate_dec)

            # ---- Isolated shadow pipeline for the trial program, if one is running.
            shadow_payload: dict[str, Any] | None = None
            shadow_summary: dict[str, Any] | None = None
            trial_candidate: ShadowTrialState | None = None
            pending_decision: ShadowPromotionDecision | None = None

            trial_row = self._store.get_active_shadow_trial()
            if trial_row is not None:
                if self._shadow_trial is None or self._shadow_trial.trial_key != trial_row["trial_key"]:
                    self._restore_shadow_from_row(trial_row)
                trial = self._shadow_trial
                assert trial is not None
                trial_prog = self._store.get_program(trial.trial_program_version)
                _, trial_align_spec, trial_gate_cfg, trial_ramp_cfg = self.build_versioned_configs(
                    trial_prog, watermark_ms
                )
                trial_aligned = self._align.align_batch(intake_res.records, trial_align_spec)
                trial_gate = self._risk_gate.evaluate_batch(trial_aligned.frames, trial_gate_cfg)

                trial_candidate = copy.deepcopy(trial)
                trial_cand_shard = copy.deepcopy(trial.shard_state)
                trial_retract = self._shard_sum.apply_retractions(
                    trial_cand_shard, intake_res.retraction_ids
                )
                trial_batch_shard = self._shard_sum.create_state(
                    trial.trial_program_version, trial.generation_id, self._max_ledger_entries
                )
                self._shard_sum.apply_frames(
                    trial_batch_shard, trial_aligned.frames,
                    isolated_sample_ids=trial_gate.isolated_sample_ids,
                )
                trial_batch_report = self._shard_sum.finalize_report(trial_batch_shard)
                trial_cand_shard = self._shard_sum.merge_states(
                    [trial_cand_shard, trial_batch_shard], trial.trial_program_version, trial.generation_id
                )
                trial_ramp_cand = copy.deepcopy(trial.ramp_state)
                self._ramp_step.accumulate_from_report(trial_ramp_cand, trial_batch_report)
                trial_step = self._ramp_step.finalize_step(
                    trial_ramp_cand, trial_ramp_cfg, gate_decision=trial_gate
                )

                new_samples = trial_batch_report.active_count
                retracted_n = len(trial_retract.retracted_ids)
                # Physical cake risk is judged against the *production* collapse limits
                # (the currently active protection), never against the trial's own limit,
                # so a more permissive trial program cannot self-certify itself.
                max_excess = 0.0
                collapse_breaches = 0
                for frame in trial_aligned.active_frames():
                    temp = frame.record.sample.product_temp_c
                    excess = max(0.0, temp - active_prog.collapse_limit_c)
                    max_excess = max(max_excess, excess)
                    if excess > gate_cfg.hard_collapse_tol_c:
                        collapse_breaches += 1
                condenser_delta = abs(
                    prod_batch_report.mean_condenser_delta - trial_batch_report.mean_condenser_delta
                )
                ramp_delta = abs(
                    prod_step.recommended_ramp_c_per_min - trial_step.recommended_ramp_c_per_min
                )

                stats = trial_candidate.stats
                if new_samples > 0 or retracted_n > 0:
                    stats.batches_observed += 1
                stats.observe(watermark_ms)
                # active_samples is the exact cumulative active count of the trial
                # accumulator (not a batch sum), so retractions net out correctly.
                stats.active_samples = trial_cand_shard.active_count
                stats.masked_samples += trial_batch_report.masked_count
                stats.max_product_temp_excess_c = max(stats.max_product_temp_excess_c, max_excess)
                stats.collapse_breach_count += collapse_breaches
                stats.trial_isolated_count += len(trial_gate.isolated_sample_ids)
                if trial_gate.gate_alert_level == "critical":
                    stats.trial_critical_batch_count += 1
                stats.latest_condenser_mean_delta_c = condenser_delta
                stats.max_condenser_mean_delta_c = max(stats.max_condenser_mean_delta_c, condenser_delta)
                stats.latest_ramp_deviation_c_per_min = ramp_delta
                stats.max_ramp_deviation_c_per_min = max(stats.max_ramp_deviation_c_per_min, ramp_delta)
                stats.last_production_ramp_c_per_min = prod_step.recommended_ramp_c_per_min
                stats.last_trial_ramp_c_per_min = trial_step.recommended_ramp_c_per_min
                stats.append_evidence(
                    {
                        "commit_key": commit_key,
                        "watermark_ms": int(watermark_ms),
                        "production_digest": global_report.digest_hex,
                        "trial_digest": self._shard_sum.finalize_report(trial_cand_shard).digest_hex,
                        "new_active_samples": new_samples,
                        "retracted_samples": retracted_n,
                        "trial_isolated_count": len(trial_gate.isolated_sample_ids),
                        "collapse_breaches": collapse_breaches,
                        "max_product_temp_excess_c": max_excess,
                        "condenser_mean_delta_c": condenser_delta,
                        "ramp_deviation_c_per_min": ramp_delta,
                    },
                    trial.policy.max_evidence_entries,
                )
                trial_candidate.stats = stats
                trial_candidate.shard_state = trial_cand_shard
                trial_candidate.ramp_state = trial_ramp_cand
                pending_decision = self._decider.evaluate(
                    trial.trial_program_version, active_prog.program_version,
                    stats, trial.policy, _now_ms(),
                )
                shadow_payload = trial_candidate.to_serializable()
                shadow_payload["last_decision"] = pending_decision.to_dict()
                shadow_payload["status"] = "active"
                shadow_summary = {
                    "trial_key": trial.trial_key,
                    "trial_program_version": trial.trial_program_version,
                    "production_program_version": trial.production_program_version,
                    "generation_id": trial.generation_id,
                    "stats": stats.to_dict(),
                    "decision": pending_decision.to_dict(),
                }

            payload_summary = {
                "intake": intake_res.to_summary(),
                "alignment": aligned.to_summary(),
                "collapse_gate": gate_dec.to_summary(),
                "batch_reduction": prod_batch_report.to_dict(),
                "global_reduction": global_report.to_dict(),
                "ramp_step": prod_step.to_dict(),
                "retracted_ids": list(retract_res.retracted_ids),
                "missing_retraction_ids": list(retract_res.missing_ids),
                "shadow": shadow_summary,
            }
            commit_rec, ckpt_rec, next_epoch = self._store.record_commit_and_checkpoint(
                commit_key, active_prog.program_version, self._generation_id, target_epoch,
                watermark_ms, prod_batch_report.active_count, prod_batch_report.masked_count,
                len(gate_dec.isolated_sample_ids), retract_res.retracted_count,
                global_report.digest_hex, payload_summary, prod_cand, prod_ramp_cand,
                shadow_state=shadow_payload,
            )
            if not commit_rec.deduplicated:
                self._shard_state, self._ramp_state = prod_cand, prod_ramp_cand
                if trial_candidate is not None:
                    self._shadow_trial = trial_candidate
                    self._last_shadow_decision = pending_decision.to_dict() if pending_decision else None

            result: dict[str, Any] = {
                "commit_key": commit_rec.commit_key,
                "deduplicated": commit_rec.deduplicated,
                "program_version": commit_rec.program_version,
                "generation_id": commit_rec.generation_id,
                "lock_epoch": next_epoch,
                "checkpoint_id": ckpt_rec.checkpoint_id if ckpt_rec else None,
                "digest_hex": commit_rec.digest_hex,
                "summary": commit_rec.payload,
                "shadow": commit_rec.payload.get("shadow"),
                "shadow_transition": None,
            }

            # System-driven release action: promote, abort, or keep observing.
            if not commit_rec.deduplicated and pending_decision is not None and self._shadow_trial is not None:
                trial_policy = self._shadow_trial.policy
                if pending_decision.action == "promote" and trial_policy.auto_promote:
                    promotion = self._apply_shadow_promotion(pending_decision, next_epoch)
                    result["shadow_transition"] = promotion["shadow_transition"]
                    result["lock_epoch"] = promotion["shadow_transition"]["lock_epoch"]
                    result["program_version"] = promotion["shadow_transition"]["trial_program_version"]
                    result["generation_id"] = promotion["shadow_transition"]["new_generation_id"]
                    result["decision"] = pending_decision.to_dict()
                elif pending_decision.action == "abort" and trial_policy.auto_abort_on_breach:
                    receipt = self._store.abort_shadow_trial(
                        self._shadow_trial.trial_key, next_epoch, "auto_abort",
                        evidence_digest=pending_decision.evidence_digest,
                        reason_codes=list(pending_decision.reason_codes),
                        metrics=pending_decision.metrics,
                    )
                    self._shadow_trial = None
                    self._last_shadow_decision = pending_decision.to_dict()
                    result["shadow_transition"] = receipt.to_dict()
                    result["decision"] = pending_decision.to_dict()

            return result

    # ---------------------------------------------------------------- rollback/state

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
            # A rollback aborts any live shadow trial (the store does so atomically).
            self._shadow_trial = None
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
                "shadow_trial": self._shadow_trial.to_summary() if self._shadow_trial else None,
                "audit_chain_head": self._store.audit_chain_head(),
            }

    def get_audit_report(self, limit: int = 20, audit_limit: int = 20) -> dict[str, Any]:
        """Return recent commit audit logs, shadow evidence, and chained audit events."""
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
                "audit_chain_head": self._store.audit_chain_head(),
                "audit_events": self._store.list_audit_events(limit=audit_limit),
                "audit_chain_verify": self._store.verify_audit_chain(limit=max(1, int(audit_limit))),
                "shadow_trial": self._shadow_trial.to_summary() if self._shadow_trial else None,
            }

    # ------------------------------------------------------------------- demo/probe

    def run_shadow_release_replay(self, seed: int = 9912, batches: int = 8, sample_count: int = 8) -> dict[str, Any]:
        """Replay an online shadow trial from start through system promotion or abort."""
        batches = max(1, int(batches))
        start = self.start_shadow_trial(
            "lyo-v2",
            f"shadow-replay-{seed}",
            policy={
                "min_trial_batches": 2,
                "min_trial_active_samples": 6,
                "max_condenser_mean_delta_c": 2.0,
                "max_ramp_deviation_c_per_min": 2.0,
            },
        )
        # A control engine without any trial proves the in-production path is untouched.
        control = LyoSublimAccumEngine(db_path=":memory:")
        active_version = self.get_state_snapshot()["active_program"]["program_version"]
        timeline: list[dict[str, Any]] = []
        transition: dict[str, Any] | None = None
        production_invariant_until_decision = True

        try:
            for i in range(batches):
                spec = SyntheticWorkloadSpec(
                    sample_count=sample_count,
                    seed=seed + i * 13,
                    watermark_ms=1_730_000_060_000 + i * 5_000,
                    base_ts_ms=1_730_000_000_000 + i * 4_000,
                    program_version=active_version,
                    include_collapse_outlier=False,
                    include_future=False,
                )
                samples = self._probe.generate_synthetic_samples(spec)
                trial_res = self.submit_shelf_batch(samples, spec.watermark_ms, f"shadow-replay-{seed}-{i}")
                control_res = control.submit_shelf_batch(samples, spec.watermark_ms,
                                                         f"control-replay-{seed}-{i}")
                same_digest = trial_res["digest_hex"] == control_res["digest_hex"]
                same_ramp = (
                    trial_res["summary"]["ramp_step"]["recommended_ramp_c_per_min"]
                    == control_res["summary"]["ramp_step"]["recommended_ramp_c_per_min"]
                )
                production_invariant_until_decision = (
                    production_invariant_until_decision and same_digest and same_ramp
                )
                timeline.append(
                    {
                        "batch": i,
                        "program_version": trial_res["program_version"],
                        "generation_id": trial_res["generation_id"],
                        "lock_epoch": trial_res["lock_epoch"],
                        "deduplicated": trial_res["deduplicated"],
                        "shadow_decision": (trial_res["shadow"] or {}).get("decision", {}).get("action"),
                        "shadow_reason_codes": (trial_res["shadow"] or {}).get("decision", {}).get("reason_codes", []),
                        "production_digest_matches_control": same_digest,
                        "production_ramp_matches_control": same_ramp,
                    }
                )
                if trial_res["shadow_transition"] is not None:
                    transition = trial_res["shadow_transition"]
                    break
        finally:
            control.close()

        state = self.get_state_snapshot()
        audit = self.get_audit_report()
        return {
            "trial_start": start,
            "production_invariant_until_decision": production_invariant_until_decision,
            "timeline": timeline,
            "transition": transition,
            "final_active_program_version": state["active_program"]["program_version"],
            "final_generation_id": state["generation_id"],
            "audit_chain_verify": audit["audit_chain_verify"],
            "audit_events": [e["event_type"] for e in audit["audit_events"]],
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
