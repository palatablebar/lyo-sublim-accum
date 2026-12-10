"""Data models for shifted-anchor sublimation flux and pressure alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..vial_shelf_intake.models import CanonicalShelfRecord


@dataclass(frozen=True)
class FluxAlignSpec:
    """Versioned reference baseline and variance floor configuration."""

    program_version: str = "lyo-v1"
    flux_baseline_gm2h: float = 420.0
    flux_scale_gm2h: float = 85.0
    pressure_baseline_pa: float = 18.0
    pressure_scale_pa: float = 6.0
    min_variance_floor: float = 1e-12
    z_clip_limit: float = 12.0


@dataclass(frozen=True)
class ChannelMomentState:
    """Shifted-anchor running statistics supporting associative partition merges."""

    count: int = 0
    anchor: float = 0.0
    mean_offset: float = 0.0
    m2: float = 0.0

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor + self.mean_offset

    @property
    def variance(self) -> float:
        if self.count == 0:
            return 0.0
        return max(0.0, self.m2 / float(self.count))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "anchor": self.anchor,
            "mean_offset": self.mean_offset,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "m2": self.m2,
        }


@dataclass(frozen=True)
class AlignedFluxFrame:
    """Aligned physical features for one shelf telemetry frame."""

    record: CanonicalShelfRecord
    program_version: str
    active_mask: bool
    centered_flux: float
    centered_pressure: float
    thermal_drive_c: float
    condenser_delta_c: float
    flux_zscore: float
    pressure_zscore: float

    @property
    def sample_id(self) -> str:
        return self.record.sample.sample_id

    @property
    def shelf_idx(self) -> int:
        return self.record.sample.shelf_idx

    @property
    def shard_id(self) -> str:
        return self.record.sample.shard_id

    def feature_vector(self) -> tuple[float, float, float, float]:
        if not self.active_mask:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            self.centered_flux,
            self.centered_pressure,
            self.thermal_drive_c,
            self.condenser_delta_c,
        )


@dataclass(frozen=True)
class AlignedFluxBatch:
    """Collection of aligned shelf frames with channel-level shifted moments."""

    program_version: str
    frames: tuple[AlignedFluxFrame, ...] = field(default_factory=tuple)
    flux_moments: ChannelMomentState = field(default_factory=ChannelMomentState)
    pressure_moments: ChannelMomentState = field(default_factory=ChannelMomentState)
    zero_variance_guarded: bool = False
    empty_batch_guarded: bool = False

    def active_frames(self) -> tuple[AlignedFluxFrame, ...]:
        return tuple(f for f in self.frames if f.active_mask)

    def to_summary(self) -> dict[str, Any]:
        return {
            "program_version": self.program_version,
            "frame_count": len(self.frames),
            "active_count": self.flux_moments.count,
            "flux_mean": self.flux_moments.mean,
            "flux_std": self.flux_moments.std,
            "pressure_mean": self.pressure_moments.mean,
            "pressure_std": self.pressure_moments.std,
            "zero_variance_guarded": self.zero_variance_guarded,
            "empty_batch_guarded": self.empty_batch_guarded,
        }
