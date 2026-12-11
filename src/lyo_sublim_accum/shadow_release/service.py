"""Evidence-based promotion/abort decisions for online shadow program trials."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from .models import ShadowPromotionDecision, ShadowTrialPolicy, ShadowTrialStats


class ShadowReleaseDecider:
    """Turns collapse-risk and in-production deviation evidence into a release verdict."""

    @staticmethod
    def compute_evidence_digest(
        trial_program_version: str,
        production_program_version: str,
        stats: ShadowTrialStats,
        reason_codes: Sequence[str],
        metrics: dict[str, Any],
    ) -> str:
        """Canonical SHA-256 digest binding the verdict to the evidence that produced it."""
        payload = {
            "trial_program_version": trial_program_version,
            "production_program_version": production_program_version,
            "reason_codes": list(reason_codes),
            "metrics": metrics,
            "stats": stats.to_dict(),
            "evidence": [dict(item) for item in stats.evidence_entries],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:24]

    def evaluate(
        self,
        trial_program_version: str,
        production_program_version: str,
        stats: ShadowTrialStats,
        policy: ShadowTrialPolicy,
        now_ms: int,
    ) -> ShadowPromotionDecision:
        """Compute a promote/hold/abort verdict from bounded trial evidence."""
        reasons: list[str] = []

        # Collapse risk is judged against the in-production protection, not against
        # the trial's own (possibly more permissive) collapse limit.
        collapse_breached = (
            stats.collapse_breach_count > 0
            or stats.max_product_temp_excess_c > policy.max_collapse_drift_c
        )
        condenser_bounded = stats.max_condenser_mean_delta_c <= policy.max_condenser_mean_delta_c
        ramp_bounded = stats.max_ramp_deviation_c_per_min <= policy.max_ramp_deviation_c_per_min
        enough_batches = stats.batches_observed >= policy.min_trial_batches
        enough_samples = stats.active_samples >= policy.min_trial_active_samples
        enough_span = stats.watermark_span_ms >= policy.min_trial_watermark_span_ms
        over_batch_budget = stats.batches_observed >= policy.max_trial_batches
        over_span_budget = (
            policy.max_trial_watermark_span_ms > 0
            and stats.watermark_span_ms >= policy.max_trial_watermark_span_ms
        )

        if collapse_breached:
            reasons.append("collapse_breach_observed")
        if not condenser_bounded:
            reasons.append("condenser_summary_deviation_exceeded")
        if not ramp_bounded:
            reasons.append("shelf_ramp_deviation_exceeded")
        if not enough_batches:
            reasons.append("insufficient_batches")
        if not enough_samples:
            reasons.append("insufficient_active_samples")
        if not enough_span:
            reasons.append("insufficient_watermark_span")

        metrics: dict[str, Any] = {
            "batches_observed": stats.batches_observed,
            "active_samples": stats.active_samples,
            "watermark_span_ms": stats.watermark_span_ms,
            "max_product_temp_excess_c": stats.max_product_temp_excess_c,
            "collapse_breach_count": stats.collapse_breach_count,
            "trial_isolated_count": stats.trial_isolated_count,
            "max_condenser_mean_delta_c": stats.max_condenser_mean_delta_c,
            "max_ramp_deviation_c_per_min": stats.max_ramp_deviation_c_per_min,
            "last_production_ramp_c_per_min": stats.last_production_ramp_c_per_min,
            "last_trial_ramp_c_per_min": stats.last_trial_ramp_c_per_min,
            "min_trial_batches": policy.min_trial_batches,
            "min_trial_active_samples": policy.min_trial_active_samples,
            "max_trial_batches": policy.max_trial_batches,
            "max_trial_watermark_span_ms": policy.max_trial_watermark_span_ms,
            "max_collapse_drift_c": policy.max_collapse_drift_c,
            "max_condenser_mean_delta_c": policy.max_condenser_mean_delta_c,
            "max_ramp_deviation_c_per_min": policy.max_ramp_deviation_c_per_min,
        }

        if policy.auto_abort_on_breach and collapse_breached:
            action = "abort"
            reasons.append("auto_abort_collapse_breach")
        elif over_batch_budget or over_span_budget:
            action = "abort"
            reasons.append("trial_budget_exhausted")
        elif not reasons:
            action = "promote" if policy.auto_promote else "hold"
            if action == "promote":
                reasons.append("gates_satisfied")
        else:
            action = "hold"

        digest = self.compute_evidence_digest(
            trial_program_version, production_program_version, stats, reasons, metrics
        )
        return ShadowPromotionDecision(
            trial_program_version=trial_program_version,
            production_program_version=production_program_version,
            action=action,
            reason_codes=tuple(reasons),
            metrics=metrics,
            evidence_digest=digest,
            decided_at_ms=int(now_ms),
        )
