"""Data contracts for lyophilizer vial shelf telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MISSING_SENTINEL: float = -9999.0


@dataclass(frozen=True)
class VialShelfSample:
    """Single telemetry reading from a vacuum freeze-dryer shelf zone."""

    sample_id: str
    chamber_id: str
    shelf_idx: int
    vial_zone: str
    event_ts_ms: int
    chamber_pa: float
    sublim_flux_gm2h: float
    product_temp_c: float
    shelf_inlet_c: float
    condenser_temp_c: float
    is_empty_shelf: bool = False
    is_test_vial: bool = False
    is_padding: bool = False
    shard_id: str = "cond-a"
    batch_key: str = ""
    program_version: str = "lyo-v1"
    retract: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VialShelfSample:
        return cls(
            sample_id=str(raw["sample_id"]),
            chamber_id=str(raw.get("chamber_id", "LYO-01")),
            shelf_idx=int(raw["shelf_idx"]),
            vial_zone=str(raw.get("vial_zone", "center")),
            event_ts_ms=int(raw["event_ts_ms"]),
            chamber_pa=float(raw["chamber_pa"]),
            sublim_flux_gm2h=float(raw["sublim_flux_gm2h"]),
            product_temp_c=float(raw["product_temp_c"]),
            shelf_inlet_c=float(raw["shelf_inlet_c"]),
            condenser_temp_c=float(raw.get("condenser_temp_c", -62.0)),
            is_empty_shelf=bool(raw.get("is_empty_shelf", False)),
            is_test_vial=bool(raw.get("is_test_vial", False)),
            is_padding=bool(raw.get("is_padding", False)),
            shard_id=str(raw.get("shard_id", "cond-a")),
            batch_key=str(raw.get("batch_key", "")),
            program_version=str(raw.get("program_version", "lyo-v1")),
            retract=bool(raw.get("retract", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "chamber_id": self.chamber_id,
            "shelf_idx": self.shelf_idx,
            "vial_zone": self.vial_zone,
            "event_ts_ms": self.event_ts_ms,
            "chamber_pa": self.chamber_pa,
            "sublim_flux_gm2h": self.sublim_flux_gm2h,
            "product_temp_c": self.product_temp_c,
            "shelf_inlet_c": self.shelf_inlet_c,
            "condenser_temp_c": self.condenser_temp_c,
            "is_empty_shelf": self.is_empty_shelf,
            "is_test_vial": self.is_test_vial,
            "is_padding": self.is_padding,
            "shard_id": self.shard_id,
            "batch_key": self.batch_key,
            "program_version": self.program_version,
            "retract": self.retract,
        }


@dataclass(frozen=True)
class IntakeWatermarkPolicy:
    """Causal watermark fence and masking policy for incoming shelf frames."""

    watermark_ms: int
    program_version: str = "lyo-v1"
    min_chamber_pa: float = 0.05
    max_chamber_pa: float = 2_000_000_000.0
    missing_sentinel: float = MISSING_SENTINEL
    allow_retractions: bool = True
    pack_strategy: str = "fixed"


@dataclass(frozen=True)
class CanonicalShelfRecord:
    """Normalized shelf record carrying explicit active mask and canonical key."""

    sample: VialShelfSample
    active_mask: bool
    mask_reason: str
    canonical_order: tuple[int, int, str, str]
    is_retraction: bool = False

    @property
    def effective_weight(self) -> float:
        return 1.0 if self.active_mask and not self.is_retraction else 0.0


@dataclass(frozen=True)
class IntakeBatchResult:
    """Deterministic intake output partitioned by causal fence and masking rules."""

    watermark_ms: int
    program_version: str
    records: tuple[CanonicalShelfRecord, ...] = field(default_factory=tuple)
    retraction_ids: tuple[str, ...] = field(default_factory=tuple)
    future_quarantined_ids: tuple[str, ...] = field(default_factory=tuple)
    active_count: int = 0
    masked_count: int = 0
    dedup_dropped_count: int = 0

    def active_records(self) -> tuple[CanonicalShelfRecord, ...]:
        return tuple(rec for rec in self.records if rec.active_mask and not rec.is_retraction)

    def to_summary(self) -> dict[str, Any]:
        return {
            "watermark_ms": self.watermark_ms,
            "program_version": self.program_version,
            "total_accepted": len(self.records),
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "retraction_count": len(self.retraction_ids),
            "future_quarantined_count": len(self.future_quarantined_ids),
            "dedup_dropped_count": self.dedup_dropped_count,
        }
