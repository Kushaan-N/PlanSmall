"""Frozen public interface (SCHEMA_VERSION = 1). See CLAUDE.md section 3."""
from __future__ import annotations

from .generator import generate
from .planner import optimal_plan
from .scene import (
    ADJACENT,
    COLORS,
    DIFFICULTIES,
    HELDOUT_PAIRS,
    KINDS,
    REGIONS,
    SCHEMA_VERSION,
    Obj,
    Scene,
)
from .simulator import Result, execute

__all__ = [
    "SCHEMA_VERSION", "COLORS", "KINDS", "REGIONS", "ADJACENT", "DIFFICULTIES", "HELDOUT_PAIRS",
    "Obj", "Scene", "Result", "generate", "execute", "optimal_plan",
]
