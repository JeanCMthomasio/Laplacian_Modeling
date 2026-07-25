# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Lagrangian mechanics simulator for physical systems (harmonic oscillator, rigid bodies, drones) built on JAX with automatic differentiation. Part of an undergraduate thesis on Euler-Lagrange modeling and control.

## Running Simulations

There are no tests — simulations are verified by running the example functions in `main.py`, dispatched by name through argparse:

```bash
python main.py <simulation>
```

Available simulations (see the `SIMULATIONS` dict at the bottom of `main.py`): `harmonic`, `top`, `propeller`, `drone`, `constraint`, `pendulum`.

`propeller` and `drone` start a blocking NiceGUI server; the rest open matplotlib windows. To exercise them headlessly, set `MPLBACKEND=Agg` and stub `TrajectoryAnalyser.run`.

Force CPU execution is set via `environ['JAX_PLATFORMS'] = 'cpu'`, which must stay above the JAX import in `main.py`.

## Architecture

### Core Pattern: AbstractLagrangianSystem

All physical systems inherit from `AbstractLagrangianSystem` (`modules/system.py`). Subclasses only need to implement:
- `lagrangian(t, generalizedCoordinates, generalizedVelocities)` — the scalar Lagrangian L = K - T
- `dynamics(t, state, controlInput)` — optional generalized forces (defaults to zero)

The base class automatically derives equations of motion via JAX autodiff (jacfwd/jacrev on the Lagrangian), following Structure and Interpretation of Classical Mechanics Eq. 1.128.

State convention: `state = [generalizedCoordinates | generalizedVelocities]` (split in half).

### System Integration with Diffrax

Systems are passed directly to `dfx.diffeqsolve` as `dfx.ODETerm`. The `args` parameter passes control inputs (typically a `dfx.LinearInterpolation` object). Systems expose `__call__(t, state, controlInput)` following the diffrax interface.

```python
xs = dfx.diffeqsolve(dfx.ODETerm(system), solver=dfx.Dopri5(), ..., args=controlInterpolator)
```

### Drone-Specific Architecture

`Drone` (in `modules/system.py`) extends `AbstractLagrangianSystem` with:
- **propellerThrustPolar / propellerTorquePolar**: `dfx.LinearInterpolation` objects mapping advance ratio J → CT/CQ coefficients (UIUC data)
- **motorMixingMatrix**: converts [thrust, pitch, roll, yaw] commands → per-motor rotation speeds
- `dynamics()` uses `jax.vmap` over 4 motors. The control input may be either a diffrax interpolator or an already-evaluated array; `evaluateControl()` in `modules/system.py` resolves whichever arrives. Regulators produce arrays, replayed commands produce interpolators.
- Geometry fields (`motorPositions`, `motorMixingMatrix`, `propellerDiameters`, `motorOrientation`, `motorRotationDirection`) are all annotated equinox fields with defaults, so they can be overridden per instance.

### Control (`modules/control.py`)

- `KalmanFilter` / `ExtendedKalmanFilter` — state estimation; EKF linearizes via JAX jacobians at each step
- `LinearQuadraticRegulator` — forward-time Riccati integration
- `ObserverBasedController` — composes EKF + LQR

`Q` and `R` are covariance matrices throughout this module, never root factors. `ExtendedKalmanFilter.__call__` takes interpolators and delegates to `.step()`, which takes already-evaluated arrays; `ObserverBasedController` uses `.step()` because the regulator produces an instantaneous command.

### Visualization (`modules/visualization.py`)

`TrajectoryAnalyser` launches a NiceGUI web interface with 3D STL rendering (`static/propeller.stl`) and interactive 2D plot generation. Call `vis.run()` to start the server. Accepts either one trajectory as a list-of-lists or several as a list of those; `labels` holds **one legend label per trajectory**, not per state dimension.

### Utilities (`modules/utilities.py`)

- `rotationMatrix(euler_angles)` — ZYX Euler → rotation matrix
- `bodyRate2EulerRate(euler_angles)` — converts body-frame angular rates to Euler angle rates
- `computeTrim(sys, t, state, args)` — finds equilibrium control inputs via Optimistix root-finding
- `ISA` — International Standard Atmosphere model (JAX-compatible)

## Key Dependencies

| Package | Purpose |
|---|---|
| `jax` / `jax.numpy` | Autodiff, JIT, vmap |
| `diffrax` | ODE solvers, interpolators |
| `equinox` | Module/parameter system (replaces dataclasses) |
| `optimistix` | Root-finding for trim computation |
| `nicegui` | 3D visualization web UI |
| `matplotlib` | 2D plots (uses `styles/scientific_bw.mplstyle`, vendored in the repo) |

Pinned versions live in `requirements.txt`.

## Legacy Classes

Classes prefixed with `__` (double underscore, e.g., `__RigidBodySS`, `__Drone`) are kept as reference implementations. Do not use or modify them — they predate the `AbstractLagrangianSystem` refactor.
