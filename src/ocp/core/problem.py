from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class Problem(Protocol):
    """Base interface for an optimization/control problem.

    Concrete applications (e.g. raceline minimum curvature) should define
    a problem object that carries the data/parameters needed by a solver.
    The exact shape is intentionally minimal for now.
    """

    name: str
