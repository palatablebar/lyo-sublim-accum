"""Data models for lyophilization cake collapse risk gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CollapseGateConfig:
    """Versioned lyophilization collapse temperature and outlier isolation settings."""

    program_version: str = "lyo-v1"
    collapse_limit_c: float = -24.0
    hard_collapse_tol_c: float = 1.5
    condenser_overload_c: float = -45.0
    outlier_z_limit: float = 4.0
    logit_temperature: float = 1.0
    soft_downweight_alpha: float = 0.0


@dataclass(frozen=True)
class ShelfRiskAssessment:
    """Per-frame collapse drift evaluation and normalized attention weight."""

    sample_id: str
    shelf_idx: int
    active_mask: bool
    collapse_margin_c: float
    collapse_drift_c: float
    raw_risk_logit: float
    normalized_weight: float
    isolated: bool
    isolation_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "shelf_idx": self.shelf_idx,
            "active_mask": self.active_mask,
            "collapse_margin_c": self.collapse_margin_c,
            "collapse_drift_c": self.collapse_drift_c,
            "raw_risk_logit": self.raw_risk_logit,
            "normalized_weight": self.normalized_weight,
            "isolated": self.isolated,
            "isolation_reason": self.isolation_reason,
        }


@dataclass(frozen=True)
class RiskPartitionStats:
    """Shifted-maximum exponential statistics for associative risk normalization."""

    active_count: int = 0
    max_logit: float = 0.0
    sum_exp_shifted: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "max_logit": self.max_logit,
            "sum_exp_shifted": self.sum_exp_shifted,
        }


@dataclass(frozen=True)
class CollapseGateDecision:
    """Batch-level cake collapse gating output and isolated shelf identifiers."""

    program_version: str
    assessments: tuple[ShelfRiskAssessment, ...] = field(default_factory=tuple)
    isolated_sample_ids: frozenset[str] = field(default_factory=frozenset)
    isolated_shelf_indices: tuple[int, ...] = field(default_factory=tuple)
    max_collapse_drift_c: float = 0.0
    partition_stats: RiskPartitionStats = field(default_factory=RiskPartitionStats)
    all_masked_guarded: bool = False
    gate_alert_level: str = "normal"

    def to_summary(self) -> dict[str, Any]:
        return {
            "program_version": self.program_version,
            "evaluated_count": len(self.assessments),
            "isolated_count": len(self.isolated_sample_ids),
            "isolated_shelf_indices": list(self.isolated_shelf_indices),
            "max_collapse_drift_c": self.max_collapse_drift_c,
            "all_masked_guarded": self.all_masked_guarded,
            "gate_alert_level": self.gate_alert_level,
        }
