"""Data models and exceptions for SQLite WAL lyophilization version storage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class OptimisticLockConflictError(RuntimeError):
    """Raised when a write transaction observes a stale lock_epoch."""


class ProgramVersionNotFoundError(KeyError):
    """Raised when a requested freeze-drying program version does not exist."""


@dataclass(frozen=True)
class LyoProgramVersion:
    """Versioned lyophilization primary-drying program parameters."""

    program_version: str
    lock_epoch: int
    collapse_limit_c: float
    flux_baseline_gm2h: float
    ramp_lr: float
    max_grad_norm: float
    outlier_z_limit: float = 4.0
    active: bool = False
    created_at_ms: int = 0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShelfCommitRecord:
    """Idempotent audit log entry for one committed shelf batch."""

    commit_key: str
    program_version: str
    generation_id: int
    watermark_ms: int
    active_count: int
    masked_count: int
    isolated_count: int
    retracted_count: int
    digest_hex: str
    payload: dict[str, Any] = field(default_factory=dict)
    committed_at_ms: int = 0
    deduplicated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SublimCheckpointRecord:
    """Persisted checkpoint capturing shard accumulator and ramp weights."""

    checkpoint_id: int
    program_version: str
    generation_id: int
    step_index: int
    lock_epoch: int
    state_snapshot: dict[str, Any]
    digest_hex: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReceipt:
    """Atomic receipt returned after switching or rolling back a program version."""

    previous_version: str
    active_program: LyoProgramVersion
    new_generation_id: int
    restored_checkpoint: SublimCheckpointRecord | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "active_program": self.active_program.to_dict(),
            "new_generation_id": self.new_generation_id,
            "restored_checkpoint": self.restored_checkpoint.to_dict() if self.restored_checkpoint else None,
            "reason": self.reason,
        }
