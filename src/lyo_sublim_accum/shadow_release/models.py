"""Data contracts for online shadow-trial release and promotion of lyophilization programs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..condenser_shard_sum.models import ShardAccumulatorState
from ..shelf_ramp_step.models import RampAccumulatorState


class ShadowPromotionNotReadyError(RuntimeError):
    """Raised when an operator asks to promote a trial the system still holds."""


class ShadowTrialStateError(RuntimeError):
    """Raised when shadow trial lifecycle transitions are invalid."""


@dataclass(frozen=True)
class ShadowTrialPolicy:
    """Promotion gates derived from collapse risk and in-production deviation evidence.

    A trial becomes *promotable* once it has observed enough batches and active
    samples, no shelf exceeded the in-production collapse limit beyond
    ``max_collapse_drift_c``, and per-batch condenser sums and shelf ramp
    recommendations stayed within the deviation bounds.  ``max_trial_batches``
    and ``max_trial_watermark_span_ms`` bound how long a trial may postpone the
    conservative program: a trial that exhausts its budget without becoming
    promotable is aborted by the system instead of extending forever.
    """

    program_version: str
    min_trial_batches: int = 3
    min_trial_active_samples: int = 12
    max_trial_batches: int = 64
    min_trial_watermark_span_ms: int = 0
    max_trial_watermark_span_ms: int = 86_400_000
    max_collapse_drift_c: float = 1.5
    max_condenser_mean_delta_c: float = 0.25
    max_ramp_deviation_c_per_min: float = 0.2
    max_evidence_entries: int = 256
    auto_promote: bool = True
    auto_abort_on_breach: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], program_version: str) -> ShadowTrialPolicy:
        defaults = cls(program_version=program_version)
        return cls(
            program_version=program_version,
            min_trial_batches=max(0, int(raw.get("min_trial_batches", defaults.min_trial_batches))),
            min_trial_active_samples=max(0, int(raw.get("min_trial_active_samples", defaults.min_trial_active_samples))),
            max_trial_batches=max(1, int(raw.get("max_trial_batches", defaults.max_trial_batches))),
            min_trial_watermark_span_ms=max(0, int(raw.get("min_trial_watermark_span_ms", defaults.min_trial_watermark_span_ms))),
            max_trial_watermark_span_ms=max(1, int(raw.get("max_trial_watermark_span_ms", defaults.max_trial_watermark_span_ms))),
            max_collapse_drift_c=max(0.0, float(raw.get("max_collapse_drift_c", defaults.max_collapse_drift_c))),
            max_condenser_mean_delta_c=max(0.0, float(raw.get("max_condenser_mean_delta_c", defaults.max_condenser_mean_delta_c))),
            max_ramp_deviation_c_per_min=max(0.0, float(raw.get("max_ramp_deviation_c_per_min", defaults.max_ramp_deviation_c_per_min))),
            max_evidence_entries=max(0, int(raw.get("max_evidence_entries", defaults.max_evidence_entries))),
            auto_promote=bool(raw.get("auto_promote", defaults.auto_promote)),
            auto_abort_on_breach=bool(raw.get("auto_abort_on_breach", defaults.auto_abort_on_breach)),
            notes=str(raw.get("notes", defaults.notes)),
        )


@dataclass
class ShadowTrialStats:
    """Bounded evidence accumulators for one online shadow trial.

    Only counters, maxima, the latest per-batch deviations and a capped evidence
    ledger are retained, so trial memory stays O(1) with respect to drying duration.
    """

    batches_observed: int = 0
    active_samples: int = 0
    masked_samples: int = 0
    first_watermark_ms: int | None = None
    last_watermark_ms: int | None = None
    # Physical cake risk under the *in-production* collapse limit, program-independent.
    max_product_temp_excess_c: float = 0.0
    collapse_breach_count: int = 0
    # Trial-program side effects, informational.
    trial_isolated_count: int = 0
    trial_critical_batch_count: int = 0
    # In-production deviation evidence (per-batch, not cumulative).
    latest_condenser_mean_delta_c: float = 0.0
    max_condenser_mean_delta_c: float = 0.0
    latest_ramp_deviation_c_per_min: float = 0.0
    max_ramp_deviation_c_per_min: float = 0.0
    last_production_ramp_c_per_min: float = 0.0
    last_trial_ramp_c_per_min: float = 0.0
    evidence_entries: tuple[dict[str, Any], ...] = ()

    @property
    def watermark_span_ms(self) -> int:
        if self.first_watermark_ms is None or self.last_watermark_ms is None:
            return 0
        return max(0, int(self.last_watermark_ms) - int(self.first_watermark_ms))

    def observe(self, watermark_ms: int) -> None:
        if self.first_watermark_ms is None or watermark_ms < self.first_watermark_ms:
            self.first_watermark_ms = int(watermark_ms)
        if self.last_watermark_ms is None or watermark_ms > self.last_watermark_ms:
            self.last_watermark_ms = int(watermark_ms)

    def append_evidence(self, entry: dict[str, Any], max_entries: int) -> None:
        if max_entries <= 0:
            self.evidence_entries = ()
            return
        ledger = list(self.evidence_entries)
        ledger.append(entry)
        if len(ledger) > max_entries:
            ledger = ledger[-max_entries:]
        self.evidence_entries = tuple(ledger)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batches_observed": self.batches_observed,
            "active_samples": self.active_samples,
            "masked_samples": self.masked_samples,
            "first_watermark_ms": self.first_watermark_ms,
            "last_watermark_ms": self.last_watermark_ms,
            "watermark_span_ms": self.watermark_span_ms,
            "max_product_temp_excess_c": self.max_product_temp_excess_c,
            "collapse_breach_count": self.collapse_breach_count,
            "trial_isolated_count": self.trial_isolated_count,
            "trial_critical_batch_count": self.trial_critical_batch_count,
            "latest_condenser_mean_delta_c": self.latest_condenser_mean_delta_c,
            "max_condenser_mean_delta_c": self.max_condenser_mean_delta_c,
            "latest_ramp_deviation_c_per_min": self.latest_ramp_deviation_c_per_min,
            "max_ramp_deviation_c_per_min": self.max_ramp_deviation_c_per_min,
            "last_production_ramp_c_per_min": self.last_production_ramp_c_per_min,
            "last_trial_ramp_c_per_min": self.last_trial_ramp_c_per_min,
            "evidence_entry_count": len(self.evidence_entries),
        }

    def to_serializable(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["evidence_entries"] = [dict(item) for item in self.evidence_entries]
        return payload

    @classmethod
    def from_serializable(cls, raw: dict[str, Any]) -> ShadowTrialStats:
        return cls(
            batches_observed=int(raw.get("batches_observed", 0)),
            active_samples=int(raw.get("active_samples", 0)),
            masked_samples=int(raw.get("masked_samples", 0)),
            first_watermark_ms=(
                int(raw["first_watermark_ms"]) if raw.get("first_watermark_ms") is not None else None
            ),
            last_watermark_ms=(
                int(raw["last_watermark_ms"]) if raw.get("last_watermark_ms") is not None else None
            ),
            max_product_temp_excess_c=float(raw.get("max_product_temp_excess_c", 0.0)),
            collapse_breach_count=int(raw.get("collapse_breach_count", 0)),
            trial_isolated_count=int(raw.get("trial_isolated_count", 0)),
            trial_critical_batch_count=int(raw.get("trial_critical_batch_count", 0)),
            latest_condenser_mean_delta_c=float(raw.get("latest_condenser_mean_delta_c", 0.0)),
            max_condenser_mean_delta_c=float(raw.get("max_condenser_mean_delta_c", 0.0)),
            latest_ramp_deviation_c_per_min=float(raw.get("latest_ramp_deviation_c_per_min", 0.0)),
            max_ramp_deviation_c_per_min=float(raw.get("max_ramp_deviation_c_per_min", 0.0)),
            last_production_ramp_c_per_min=float(raw.get("last_production_ramp_c_per_min", 0.0)),
            last_trial_ramp_c_per_min=float(raw.get("last_trial_ramp_c_per_min", 0.0)),
            evidence_entries=tuple(dict(item) for item in raw.get("evidence_entries", []) or []),
        )


@dataclass
class ShadowTrialState:
    """Mutable shadow accumulators and evidence for an in-flight program trial."""

    trial_key: str
    trial_program_version: str
    production_program_version: str
    generation_id: int
    started_lock_epoch: int
    started_at_ms: int
    policy: ShadowTrialPolicy
    stats: ShadowTrialStats = field(default_factory=ShadowTrialStats)
    shard_state: ShardAccumulatorState = field(default_factory=ShardAccumulatorState)
    ramp_state: RampAccumulatorState = field(default_factory=RampAccumulatorState)
    status: str = "active"

    def to_serializable(self) -> dict[str, Any]:
        return {
            "trial_key": self.trial_key,
            "trial_program_version": self.trial_program_version,
            "production_program_version": self.production_program_version,
            "generation_id": self.generation_id,
            "started_lock_epoch": self.started_lock_epoch,
            "started_at_ms": self.started_at_ms,
            "status": self.status,
            "policy": self.policy.to_dict(),
            "stats": self.stats.to_serializable(),
            "shard_state": self.shard_state.to_serializable(),
            "ramp_state": self.ramp_state.to_serializable(),
        }

    def to_summary(self) -> dict[str, Any]:
        return {
            "trial_key": self.trial_key,
            "trial_program_version": self.trial_program_version,
            "production_program_version": self.production_program_version,
            "generation_id": self.generation_id,
            "status": self.status,
            "stats": self.stats.to_dict(),
            "policy": self.policy.to_dict(),
        }

    @classmethod
    def from_serializable(
        cls, raw: dict[str, Any], max_ledger_entries: int = 4096,
    ) -> ShadowTrialState:
        trial_version = str(raw.get("trial_program_version", "lyo-v1"))
        generation_id = int(raw.get("generation_id", 1))
        shard = ShardAccumulatorState.from_serializable(raw.get("shard_state", {}))
        shard.program_version = trial_version
        shard.generation_id = generation_id
        shard.max_ledger_entries = max(0, int(max_ledger_entries))
        ramp = RampAccumulatorState.from_serializable(raw.get("ramp_state", {}))
        ramp.program_version = trial_version
        ramp.generation_id = generation_id
        return cls(
            trial_key=str(raw.get("trial_key", f"{trial_version}:{generation_id}")),
            trial_program_version=trial_version,
            production_program_version=str(raw.get("production_program_version", "lyo-v1")),
            generation_id=generation_id,
            started_lock_epoch=int(raw.get("started_lock_epoch", 0)),
            started_at_ms=int(raw.get("started_at_ms", 0)),
            policy=ShadowTrialPolicy.from_dict(raw.get("policy", {}), trial_version),
            stats=ShadowTrialStats.from_serializable(raw.get("stats", {})),
            shard_state=shard,
            ramp_state=ramp,
            status=str(raw.get("status", "active")),
        )


@dataclass(frozen=True)
class ShadowPromotionDecision:
    """System-computed promotion verdict with auditable evidence and reason codes."""

    trial_program_version: str
    production_program_version: str
    action: str
    reason_codes: tuple[str, ...]
    metrics: dict[str, Any]
    evidence_digest: str
    decided_at_ms: int

    @property
    def should_promote(self) -> bool:
        return self.action == "promote"

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_program_version": self.trial_program_version,
            "production_program_version": self.production_program_version,
            "action": self.action,
            "reason_codes": list(self.reason_codes),
            "metrics": dict(self.metrics),
            "evidence_digest": self.evidence_digest,
            "decided_at_ms": self.decided_at_ms,
        }
