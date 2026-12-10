"""Thermal fluid shelf ramp slope gradient accumulation and step scheduling subpackage."""

from .models import (
    GenerationResetEvent,
    RampAccumulatorState,
    RampStepConfig,
    RampStepResult,
    StaleGenerationError,
)
from .service import ShelfRampStepService

__all__ = [
    "StaleGenerationError",
    "RampStepConfig",
    "RampAccumulatorState",
    "RampStepResult",
    "GenerationResetEvent",
    "ShelfRampStepService",
]
