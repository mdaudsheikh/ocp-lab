from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SolveResult:
    """Base container for solver outputs.

    Solvers may return richer application-specific results, but this provides
    a common shape for status/metadata.
    """

    solver_name: str
    success: bool = True
    objective_value: float | None = None
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
