"""Cake collapse temperature drift detector and overflow-safe weight normalizer."""

from __future__ import annotations

import math
from typing import Sequence

from ..sublim_flux_align.models import AlignedFluxFrame
from .models import (
    CollapseGateConfig,
    CollapseGateDecision,
    RiskPartitionStats,
    ShelfRiskAssessment,
)


class CollapseRiskGateService:
    """Detects lyophilization collapse drift and isolates extreme outlier shelves."""

    def score_frame_logit(
        self,
        frame: AlignedFluxFrame,
        config: CollapseGateConfig,
    ) -> tuple[float, float, float, bool, str]:
        """Compute collapse margin, drift, raw logit, and isolation verdict for one frame."""
        if not frame.active_mask:
            return 0.0, 0.0, 0.0, False, "masked"

        sample = frame.record.sample
        margin_c = config.collapse_limit_c - sample.product_temp_c
        drift_c = max(0.0, sample.product_temp_c - config.collapse_limit_c)
        condenser_excess = max(0.0, sample.condenser_temp_c - config.condenser_overload_c)

        isolated = False
        reason = "ok"
        if drift_c > config.hard_collapse_tol_c:
            isolated = True
            reason = "cake_collapse_breach"
        elif sample.condenser_temp_c > config.condenser_overload_c:
            isolated = True
            reason = "condenser_overload"
        elif abs(frame.flux_zscore) > config.outlier_z_limit:
            isolated = True
            reason = "sublimation_flux_outlier"

        temp_scale = max(config.logit_temperature, 1e-6)
        raw_logit = (
            1.8 * drift_c
            + 0.45 * abs(frame.flux_zscore)
            + 0.30 * abs(frame.pressure_zscore)
            + 0.90 * condenser_excess
            - 0.15 * max(0.0, margin_c)
        ) / temp_scale

        return margin_c, drift_c, raw_logit, isolated, reason

    def normalize_masked_logits(
        self,
        logits: Sequence[float],
        active_flags: Sequence[bool],
    ) -> tuple[tuple[float, ...], RiskPartitionStats, bool]:
        """Compute overflow/underflow-safe weights with exact zero weight on masked slots."""
        if len(logits) != len(active_flags):
            raise ValueError("logits and active_flags must have identical length")

        active_values = [
            float(val)
            for val, flag in zip(logits, active_flags)
            if flag and math.isfinite(val)
        ]
        if not active_values:
            return (
                tuple(0.0 for _ in logits),
                RiskPartitionStats(active_count=0, max_logit=0.0, sum_exp_shifted=0.0),
                True,
            )

        max_val = max(active_values)
        shifted_exps: list[float] = []
        total_exp = 0.0
        for val, flag in zip(logits, active_flags):
            if not flag or not math.isfinite(val):
                shifted_exps.append(0.0)
                continue
            delta = float(val) - max_val
            exp_val = 0.0 if delta < -745.0 else math.exp(delta)
            shifted_exps.append(exp_val)
            total_exp += exp_val

        if total_exp <= 0.0 or not math.isfinite(total_exp):
            uniform = 1.0 / float(len(active_values))
            weights = tuple(
                uniform if (flag and math.isfinite(val)) else 0.0
                for val, flag in zip(logits, active_flags)
            )
            return (
                weights,
                RiskPartitionStats(
                    active_count=len(active_values),
                    max_logit=max_val,
                    sum_exp_shifted=float(len(active_values)),
                ),
                False,
            )

        weights = tuple(val / total_exp for val in shifted_exps)
        stats = RiskPartitionStats(
            active_count=len(active_values),
            max_logit=max_val,
            sum_exp_shifted=total_exp,
        )
        return weights, stats, False

    def merge_risk_partitions(
        self,
        partitions: Sequence[RiskPartitionStats],
    ) -> RiskPartitionStats:
        """Combine shifted-max exponential partition stats without overflow."""
        non_empty = [p for p in partitions if p.active_count > 0]
        if not non_empty:
            return RiskPartitionStats()

        global_max = max(p.max_logit for p in non_empty)
        total_count = 0
        total_sum = 0.0
        for part in non_empty:
            total_count += part.active_count
            shift = part.max_logit - global_max
            scale = 0.0 if shift < -745.0 else math.exp(shift)
            total_sum += part.sum_exp_shifted * scale

        return RiskPartitionStats(
            active_count=total_count,
            max_logit=global_max,
            sum_exp_shifted=total_sum,
        )

    def evaluate_batch(
        self,
        frames: Sequence[AlignedFluxFrame],
        config: CollapseGateConfig,
    ) -> CollapseGateDecision:
        """Assess cake collapse risk across a batch and identify shelves to isolate."""
        raw_rows: list[tuple[AlignedFluxFrame, float, float, float, bool, str]] = []
        logits: list[float] = []
        active_flags: list[bool] = []
        isolated_samples: set[str] = set()
        isolated_shelves: set[int] = set()
        max_drift = 0.0

        for frame in frames:
            margin_c, drift_c, logit, isolated, reason = self.score_frame_logit(frame, config)
            raw_rows.append((frame, margin_c, drift_c, logit, isolated, reason))
            logits.append(logit)
            active_flags.append(frame.active_mask)
            if frame.active_mask:
                max_drift = max(max_drift, drift_c)
            if isolated:
                isolated_samples.add(frame.sample_id)
                isolated_shelves.add(frame.shelf_idx)

        weights, part_stats, all_masked = self.normalize_masked_logits(logits, active_flags)

        assessments: list[ShelfRiskAssessment] = []
        for (frame, margin_c, drift_c, logit, isolated, reason), weight in zip(raw_rows, weights):
            assessments.append(
                ShelfRiskAssessment(
                    sample_id=frame.sample_id,
                    shelf_idx=frame.shelf_idx,
                    active_mask=frame.active_mask,
                    collapse_margin_c=margin_c,
                    collapse_drift_c=drift_c,
                    raw_risk_logit=logit,
                    normalized_weight=weight,
                    isolated=isolated,
                    isolation_reason=reason,
                )
            )

        if all_masked:
            alert = "idle"
        elif isolated_samples:
            alert = "critical" if max_drift > config.hard_collapse_tol_c else "elevated"
        elif max_drift > 0.0:
            alert = "watch"
        else:
            alert = "normal"

        return CollapseGateDecision(
            program_version=config.program_version,
            assessments=tuple(assessments),
            isolated_sample_ids=frozenset(isolated_samples),
            isolated_shelf_indices=tuple(sorted(isolated_shelves)),
            max_collapse_drift_c=max_drift,
            partition_stats=part_stats,
            all_masked_guarded=all_masked,
            gate_alert_level=alert,
        )
