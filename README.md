# Lagrangian Modeling

A simulator for rigid-body and multibody systems whose equations of motion are derived
automatically from a Lagrangian, using JAX automatic differentiation.

You write the scalar Lagrangian `L = K - V`; the solver derives the accelerations. No
hand-derived equations of motion, no symbolic algebra step.

Developed as part of an undergraduate thesis on Euler-Lagrange modeling and control
by Jean Carlos Matter Thomasio.

## How it works

Every system subclasses `AbstractLagrangianSystem` and implements a single method:

```python
class HarmonicOscillator(AbstractLagrangianSystem):
    mass: float
    spring: float

    def lagrangian(self, t, generalizedCoordinates, generalizedVelocities):
        K = 0.5 * self.mass   * (generalizedVelocities.T @ generalizedVelocities)
        V = 0.5 * self.spring * (generalizedCoordinates.T @ generalizedCoordinates)
        return K - V
```

The base class computes the accelerations from the Lagrangian's partial derivatives,
following *Structure and Interpretation of Classical Mechanics*, Eq. 1.128:

```
q̈ = (∂²L/∂q̇²)⁻¹ · (∂L/∂q - ∂²L/∂t∂q̇ - (∂²L/∂q∂q̇) q̇ + Q)
```

where `Q` is the generalized force returned by the optional `dynamics()` method.

Systems expose a diffrax-compatible `__call__(t, state, controlInput)`, so they can be
handed straight to the solver:

```python
xs = dfx.diffeqsolve(dfx.ODETerm(system), solver=dfx.Dopri5(), ..., args=controlInput)
```

The state is always `[generalizedCoordinates | generalizedVelocities]`, split in half.

## Installation

Requires Python 3.10 or newer.

```bash
git clone <repository-url>
cd 02_Laplacian_Modeling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running the examples

```bash
python main.py <simulation>
```

| Simulation | What it shows |
|---|---|
| `harmonic` | 3D harmonic oscillator checked against the analytic solution |
| `top` | Axis-symmetric top reproducing SICM figures 2.5 - 2.7 |
| `propeller` | Unbalanced rigid body demonstrating the intermediate axis theorem |
| `drone` | Quadrotor tracking a keyframe trajectory under LQR control |
| `constraint` | Double pendulum energy drift under constraint stabilization |
| `pendulum` | Animated double pendulum in Cartesian coordinates |

`propeller` and `drone` open a NiceGUI web interface in the browser with a 3D scene and
interactive 2D plots. The others open matplotlib windows.

Execution is forced onto the CPU via `JAX_PLATFORMS=cpu` at the top of `main.py`.

## Repository layout

```
main.py                  Runnable example simulations
modules/
  system.py              Lagrangian systems: base classes, rigid body, drone, pendulum
  control.py             Kalman filters, LQR, observer-based controller
  utilities.py           Rotations, Euler-rate conversion, trim solving, ISA atmosphere
  visualization.py       NiceGUI trajectory viewer and trajectory generators
static/propeller.stl     Mesh rendered in the 3D scene
styles/                  Matplotlib style used by the plots
```

### Systems (`modules/system.py`)

| Class | Description |
|---|---|
| `AbstractLagrangianSystem` | Base class; derives accelerations from `lagrangian()` |
| `ConstrainedLagrangianSystem` | Adds holonomic constraints `C(q) = 0` via Lagrange multipliers |
| `HarmonicOscillator` | 3D mass-spring system |
| `AxisSymmetricTop` | Spinning top in Euler angles |
| `RigidBody` | Free rigid body with external generalized forces |
| `Drone` | Quadrotor; thrust and torque from advance-ratio polars, `vmap`ped over 4 motors |
| `DoublePendulum` | Double pendulum in Cartesian coordinates with distance constraints |
| `LTISystem` / `NonLTISystem` | State-space forms consumed by the control module |

Constrained systems follow Witkin's formulation (*Constrained Dynamics*), with Baumgarte
feedback terms `ks`, `kd` stabilizing constraint drift.

### Control (`modules/control.py`)

`KalmanFilter` and `ExtendedKalmanFilter` provide continuous-time state estimation, the
latter linearizing the system with JAX jacobians at each step. `LinearQuadraticRegulator`
integrates the Riccati equation forward in time. `ObserverBasedController` composes the
two. Throughout this module, `Q` and `R` are covariance matrices rather than root factors.

The regulator is itself a diffrax term whose state is the pair
`(systemState, riccatiMatrix)`, so closing the loop means integrating the vehicle and the
Riccati equation together:

```python
regulator = LinearQuadraticRegulator(drone, Q_kc, R_kc, trimControl)
solution  = dfx.diffeqsolve(dfx.ODETerm(regulator), ...,
                            y0=(initState, jnp.zeros((12, 12))),
                            args=referenceInterpolator)
```

It re-linearizes about the current state at every step rather than once about trim, and
the Riccati matrix is integrated forward from zero using the dual of the Kalman covariance
flow, converging on the stabilizing solution as the simulation runs. The gain therefore
starts at zero, so the vehicle holds trim for the first instants. Being a pure
proportional state-feedback law, it leaves a small steady-state offset; the `drone`
example settles roughly 0.05 m from its reference.

The reference itself comes from `KeyframeTrajectory.sample()`, which returns
`[x, y, z, roll, pitch, yaw]` followed by their time derivatives — exactly the drone's
twelve-element state, so it can be wrapped in a `dfx.LinearInterpolation` and fed straight
to the regulator.

### Visualization (`modules/visualization.py`)

`TrajectoryAnalyser` launches a NiceGUI server with an STL-rendered 3D scene and a panel
for building 2D plots of any state against any other. Call `.run()` to start it.

## Legacy classes

Classes prefixed with a double underscore (`__RigidBodySS`, `__Drone`,
`__AxisSymmetricTopStateSpace`, `__HarmonicOscillator`) are pre-refactor reference
implementations, kept for comparison against the `AbstractLagrangianSystem` versions.
They are not used by any example.

## References

The derivations in this repository follow:

- Sussman & Wisdom, *Structure and Interpretation of Classical Mechanics*
- Witkin & Baraff, *Physically Based Modeling: Principles and Practice*
- Witkin, *Constrained Dynamics*
- Lewis, Xie & Popa, *Optimal and Robust Estimation*, 2nd ed.
- Ogata, *Modern Control Engineering*, 5th ed.
- Morelli & Klein, *Generic Nonlinear Aerodynamic Model for Aircraft*
- UIUC Propeller Data Site, for the thrust and torque coefficient polars

The PDFs of these works are not redistributed with this repository.

## License

MIT — see [LICENSE](LICENSE).
