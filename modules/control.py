"""
Defines classes for system control tasks.

- KalmanFilter;
    TODO: Re-work to not rely on sys having properties A, B and C; the matrices should be passed explicitly.
- ExtendedKalmanFilter;
- LinearQuadraticRegulator;
    TODO: Evaluate if the dependence on the trim control is really necessary.
- ObserverBasedController;
    NOTE: Take care not to break compatibility when working on the Kalman filters or the observer controller.

Convention: Q and R are covariance matrices (not root factors) in every estimator here.
"""

import equinox as eqx    # https://github.com/patrick-kidger/equinox
import jax               # https://github.com/jax-ml/jax
import jax.numpy as jnp

# Kalman Filter 
class KalmanFilter(eqx.Module):

    """Continuous-time Kalman Filter

    Ref:
        [1] Optimal and robust estimation. 2nd edition. Page 154.
        https://lewisgroup.uta.edu/ee5322/lectures/CTKalmanFilterNew.pdf
    """

    # System Derived
    sys: eqx.Module    # f(t,x,u) = A @ x + B @ u
    x0: jnp.ndarray
    P: jnp.ndarray

    # Trim control  
    Q: jnp.ndarray     # Covariance of the Noise for observer 
    R: jnp.ndarray     # Covariance of the residuals for observer
    invR: jnp.ndarray  # Pre-computes R inv


    def __init__(self, sys, x0, P, Q, R):
        self.sys = sys
        self.x0 = x0
        self.P = P

        self.Q = Q
        self.R = R

        # Pre-compute some values
        self.invR = jnp.linalg.inv(R)

    def __call__(self, t, y, args):
        A, B, C = self.sys.A, self.sys.B, self.sys.C
        (y_t, u_t) = args
        x, P = y

        # eq 3.22 of Ref [1]
        K = P @ C.transpose() @ self.invR

        # eq 3.21 of Ref [1]
        dPdt = A @ P + P @ A.transpose() + self.Q - P @ C.transpose() @ self.invR @ C @ P
        
        # eq 3.23 of Ref [1]
        dxdt = A @ x + B @ u_t.evaluate(t) + K @ (y_t.evaluate(t) - C @ x)

        return (dxdt, dPdt)


# Extended Kalman Filter 
class ExtendedKalmanFilter(eqx.Module):

    """Continuous-time Kalman Filter

    Given a system and a noisy measurement updates the most probable state.

    Ref:
        [1] Optimal and robust estimation. 2nd edition. Page 154.
        https://lewisgroup.uta.edu/ee5322/lectures/CTKalmanFilterNew.pdf

    """

    # System Derived
    sys: eqx.Module # f(t,x,u)
    x0: jnp.ndarray
    P: jnp.ndarray

    # Trim control  
    Q: jnp.ndarray  # Covariance of the Noise for observer 
    R: jnp.ndarray  # Covariance of the residuals for observer
    invR: jnp.ndarray  # Pre-computes R inv

    def __init__(self, sys, x0, P, Q, R):
        self.sys = sys
        self.x0 = x0
        self.P = P

        self.Q = Q
        self.R = R

        # Pre-compute some values
        self.invR = jnp.linalg.inv(R)

    def __call__(self, t, state, args):
        """Diffrax-facing entry point: unpacks interpolators and delegates to step()."""
        (measuredTrajectory, recordedInput) = args

        return self.step(t, state, measuredTrajectory.evaluate(t), recordedInput.evaluate(t))

    def step(self, t, state, measurement, controllerInput):
        """
        Observer derivative for an already-evaluated measurement and control input.

        Kept separate from __call__ so that ObserverBasedController, whose control
        input is computed instantaneously by the regulator rather than replayed from
        an interpolator, can reuse the same equations.
        """
        # Broadcasts predicted states
        x_tilde, P = state

        # Evaluates Jacobians
        A = jax.jacobian(self.sys, argnums=1)(t, x_tilde, controllerInput)
        C = jax.jacobian(self.sys.observe, argnums=1)(t, x_tilde)

        # Uses Continuous Kalman filter for state estimation (Observer):
        # eq 3.22 of Ref [1] for observer
        K = P @ C.transpose() @ self.invR 

        # eq 3.21 of Ref [1]
        dPodt = A @ P + P @ A.transpose() + self.Q - P @ C.transpose() @ self.invR @ C @ P

        # Observer update (Ogata 10-71)
        dx_tildedt = self.sys(t, x_tilde, controllerInput) - K @ (C @ x_tilde - measurement)

        return (dx_tildedt, dPodt)


# Linear Quadratic Regulator 
class LinearQuadraticRegulator(eqx.Module):

    """ Linear Quadratic Controller

    Ref:
        [1]Levine, W.S. (Ed.). (2011). The Control Systems Handbook: Control System Advanced Methods, Chapter 14 https://doi.org/10.1201/b10384.
        [2]Ogata, Katsuhiko. (2010). Modern control engineering. Chapter 10. https://www.researchgate.net/publication/317415439_Modern_control_engineering

        
    The continuous time LQR controller was defined according to the description on [2], but the 
    forward in time Differential Riccati equation formulation was based on [1]
    """

    # System Derived
    sys: eqx.Module # f(t,x,u)

    # Trim control
    trimControl: jnp.ndarray # f(t0, x0, trimControl) ~= 0

    # Controller setup
    Q_kc: jnp.ndarray  # Covariance of the Noise for controller
    R_kc: jnp.ndarray  # Covariance of the residuals for controller
    invR_kc : jnp.ndarray
    

    def __init__(self, sys, Q_kc, R_kc, trimControl):
        self.sys = sys
        self.Q_kc = Q_kc
        self.R_kc = R_kc
        self.trimControl = trimControl

        # Pre-compute some values
        self.invR_kc = jnp.linalg.inv(self.R_kc)
        
    @eqx.filter_jit
    def __call__(self, t, state, args):
        """Integrand for controled system"""
        x, _ = state 

        (trajectoryInput) = args

        correctedControl, dQdt = self.controlInput(t, state, trajectoryInput)

        # State dynamics 
        dxdt = self.sys(t, x, correctedControl)
        
        return (dxdt, dQdt)
    
    def controlInput(self, t, state, args):
        """
        Compute the required control input by solving dual 
        filtering problem for forward in time integration
        """
        (trajectoryInput) = args
        x, Q = state  # Q is the dual of P
        
        # Evaluate Jacobians with dual transformations
        A_dual = jax.jacfwd(self.sys, argnums=1)(t, x, self.trimControl).T
        B_orig = jax.jacfwd(self.sys, argnums=2)(t, x, self.trimControl)
        
        # Forward integration (note the sign change from control version)
        dQdt = Q @ A_dual.T + A_dual @ Q - Q @ B_orig @ self.invR_kc @ B_orig.T @ Q + self.Q_kc
        
        # Compute control gain from Q
        Kc = self.invR_kc @ B_orig.T @ Q
        
        # State dynamics (forward in time)
        correctedControl = self.trimControl - Kc @ (x - trajectoryInput.evaluate(t))

        return correctedControl, dQdt
    

# Observer Based Controller 
class ObserverBasedController(eqx.Module):

    """Observer based controller

     Control system with observer controller in the feedforward path;
     Gains are determined by Quadratic Optimal Regulator, using the continuous from of the Algebraic Riccati Equation

    Ref:
        [1] Optimal and robust estimation. 2nd edition. Page 154.
        https://lewisgroup.uta.edu/ee5322/lectures/CTKalmanFilterNew.pdf
        [2]Error-State LQR Formulation for Quadrotor UAV Trajectory Tracking
        https://arxiv.org/pdf/2501.15768
        [3]Modern Control Engineering; Ogata 5th Ed.;    
        [4]Lecture notes on LQR/LQG Controller Design; Hespana 2005;
    """
    # System inputs
    controller: LinearQuadraticRegulator
    observer: ExtendedKalmanFilter

    def __init__(self, sys, x0, P0, trimControl, Q_ko, R_ko, Q_kc, R_kc):
        self.observer = ExtendedKalmanFilter(sys, x0, P0, Q_ko, R_ko)
        self.controller = LinearQuadraticRegulator(sys, Q_kc, R_kc, trimControl)

    def __call__(self, t, state, args):

        x_tilde, P_observer, Q_controller = state

        observedOutputs, trajectoryInput = args

        controlInput, dQ_controllerdt = self.controller.controlInput(t, (x_tilde, Q_controller), (trajectoryInput))

        # The regulator returns an evaluated command, so step() is used instead of __call__
        dx_tildedt, dP_observerdt = self.observer.step(t, (x_tilde, P_observer), observedOutputs.evaluate(t), controlInput)

        return (dx_tildedt, dP_observerdt, dQ_controllerdt)
