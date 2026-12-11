"""Fixed-point (10^9) integer reduction contracts for condenser shards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FIXED_SCALE: int = 10**9


class VersionMismatchError(ValueError):
    """Raised when attempting to merge or apply states from mismatched versions."""


@dataclass(frozen=True)
class FixedPointVec:
    """Four-channel scaled integer vector guaranteeing associative addition."""

    flux_q: int = 0
    pressure_q: int = 0
    thermal_q: int = 0
    condenser_q: int = 0

    def add(self, other: FixedPointVec) -> FixedPointVec:
        return FixedPointVec(
            flux_q=self.flux_q + other.flux_q,
            pressure_q=self.pressure_q + other.pressure_q,
            thermal_q=self.thermal_q + other.thermal_q,
            condenser_q=self.condenser_q + other.condenser_q,
        )

    def sub(self, other: FixedPointVec) -> FixedPointVec:
        return FixedPointVec(
            flux_q=self.flux_q - other.flux_q,
            pressure_q=self.pressure_q - other.pressure_q,
            thermal_q=self.thermal_q - other.thermal_q,
            condenser_q=self.condenser_q - other.condenser_q,
        )

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        return (self.flux_q, self.pressure_q, self.thermal_q, self.condenser_q)

    def to_float_tuple(self, divisor: int = 1) -> tuple[float, float, float, float]:
        if divisor <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        denom = float(FIXED_SCALE * divisor)
        return (
            self.flux_q / denom,
            self.pressure_q / denom,
            self.thermal_q / denom,
            self.condenser_q / denom,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "flux_q": self.flux_q,
            "pressure_q": self.pressure_q,
            "thermal_q": self.thermal_q,
            "condenser_q": self.condenser_q,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FixedPointVec:
        return cls(
            flux_q=int(raw.get("flux_q", 0)),
            pressure_q=int(raw.get("pressure_q", 0)),
            thermal_q=int(raw.get("thermal_q", 0)),
            condenser_q=int(raw.get("condenser_q", 0)),
        )


@dataclass
class ShardAccumulatorState:
    """Mutable fixed-point accumulator state for one condenser shard or global fold."""

    program_version: str = "lyo-v1"
    generation_id: int = 1
    active_count: int = 0
    masked_count: int = 0
    retracted_count: int = 0
    sum_vec: FixedPointVec = field(default_factory=FixedPointVec)
    shard_active_counts: dict[str, int] = field(default_factory=dict)
    applied_ledger: dict[str, tuple[str, FixedPointVec]] = field(default_factory=dict)
    max_ledger_entries: int = 4096

    def to_serializable(self) -> dict[str, Any]:
        return {
            "program_version": self.program_version,
            "generation_id": self.generation_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "retracted_count": self.retracted_count,
            "sum_vec": self.sum_vec.to_dict(),
            "shard_active_counts": dict(sorted(self.shard_active_counts.items())),
            # Persisting the bounded ledger lets late retractions survive an
            # interrupted run without ever exceeding max_ledger_entries.
            "applied_ledger": {
                sample_id: [shard_id, q_vec.to_dict()]
                for sample_id, (shard_id, q_vec) in self.applied_ledger.items()
            },
        }

    @classmethod
    def from_serializable(cls, raw: dict[str, Any]) -> ShardAccumulatorState:
        ledger_raw = raw.get("applied_ledger") or {}
        applied_ledger: dict[str, tuple[str, FixedPointVec]] = {}
        for sample_id, entry in ledger_raw.items():
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                applied_ledger[str(sample_id)] = (
                    str(entry[0]), FixedPointVec.from_dict(dict(entry[1]))
                )
        return cls(
            program_version=str(raw.get("program_version", "lyo-v1")),
            generation_id=int(raw.get("generation_id", 1)),
            active_count=int(raw.get("active_count", 0)),
            masked_count=int(raw.get("masked_count", 0)),
            retracted_count=int(raw.get("retracted_count", 0)),
            sum_vec=FixedPointVec.from_dict(raw.get("sum_vec", {})),
            shard_active_counts={
                str(k): int(v) for k, v in dict(raw.get("shard_active_counts", {})).items()
            },
            applied_ledger=applied_ledger,
            max_ledger_entries=max(0, int(raw.get("max_ledger_entries", 4096))),
        )


@dataclass(frozen=True)
class RetractionResult:
    """Outcome summary of applying late-shelf retractions to an accumulator."""

    retracted_ids: tuple[str, ...]
    missing_ids: tuple[str, ...]
    retracted_count: int


@dataclass(frozen=True)
class ShardReductionReport:
    """Deterministic floating-point summary and SHA-256 digest of fixed-point state."""

    program_version: str
    generation_id: int
    active_count: int
    masked_count: int
    retracted_count: int
    mean_flux: float
    mean_pressure: float
    mean_thermal_drive: float
    mean_condenser_delta: float
    sum_vec: FixedPointVec
    shard_active_counts: dict[str, int]
    digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_version": self.program_version,
            "generation_id": self.generation_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "retracted_count": self.retracted_count,
            "mean_flux": self.mean_flux,
            "mean_pressure": self.mean_pressure,
            "mean_thermal_drive": self.mean_thermal_drive,
            "mean_condenser_delta": self.mean_condenser_delta,
            "sum_vec": self.sum_vec.to_dict(),
            "shard_active_counts": dict(sorted(self.shard_active_counts.items())),
            "digest_hex": self.digest_hex,
        }
