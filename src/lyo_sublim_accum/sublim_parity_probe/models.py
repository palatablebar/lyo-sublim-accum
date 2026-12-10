"""Data contracts for five-mode parity verification and streaming benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SyntheticWorkloadSpec:
    """Parameters governing deterministic lyophilization chamber workload synthesis."""

    sample_count: int = 36
    seed: int = 9912
    base_ts_ms: int = 1_730_000_000_000
    watermark_ms: int = 1_730_000_060_000
    program_version: str = "lyo-v1"
    include_masked: bool = True
    include_future: bool = True
    include_collapse_outlier: bool = True
    high_baseline_offset: float = 0.0
    shard_ids: tuple[str, ...] = ("cond-a", "cond-b", "cond-c")


@dataclass(frozen=True)
class ModeExecutionOutcome:
    """Numerical output captured from one execution topology (single/micro/full/etc.)."""

    mode_name: str
    active_count: int
    masked_count: int
    isolated_count: int
    mean_flux: float
    mean_pressure: float
    updated_weights: tuple[float, float, float, float]
    recommended_ramp_c_per_min: float
    reduction_digest: str
    weights_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "isolated_count": self.isolated_count,
            "mean_flux": self.mean_flux,
            "mean_pressure": self.mean_pressure,
            "updated_weights": list(self.updated_weights),
            "recommended_ramp_c_per_min": self.recommended_ramp_c_per_min,
            "reduction_digest": self.reduction_digest,
            "weights_digest": self.weights_digest,
        }


@dataclass(frozen=True)
class ParityProbeReport:
    """Aggregate five-mode + padded batch equivalence verification result."""

    seed: int
    sample_count: int
    micro_batch_size: int
    max_abs_diff: float
    tolerance: float
    all_digests_match: bool
    passed: bool
    outcomes: tuple[ModeExecutionOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "sample_count": self.sample_count,
            "micro_batch_size": self.micro_batch_size,
            "max_abs_diff": self.max_abs_diff,
            "tolerance": self.tolerance,
            "all_digests_match": self.all_digests_match,
            "passed": self.passed,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class StreamingBenchReport:
    """Throughput, P95 batch latency, and tracemalloc peak memory metrics."""

    total_items: int
    batches: int
    active_processed: int
    elapsed_sec: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    final_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batches": self.batches,
            "active_processed": self.active_processed,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "final_digest": self.final_digest,
        }
