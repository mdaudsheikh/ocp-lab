# Architecture

## Purpose
Record problem formulations, solver interfaces, and design decisions for ocp-lab.

## Structure
- src/ocp/: reusable optimization/control/planning library
- src/raceline/: raceline application built on top of ocp

## Notes
- Solvers should depend on generic ocp.core problem/result interfaces.
- Application-specific geometry/data stays under src/raceline/.
