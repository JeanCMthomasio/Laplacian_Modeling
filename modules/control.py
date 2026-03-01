import equinox as eqx    # https://github.com/patrick-kidger/equinox
import jax               # https://github.com/jax-ml/jax
import jax.numpy as jnp

"""
Defines classes for system control tasks
- Kalman Filter;
    TODO: Re-work to not rely on sys having property A, B and C, the matrices must be passed explicitly
- Extended Kalaman Filter;
- Linear Quadratic Controler;
    TODO: Evaluate if dependance in the trim control is really necessary;
- Observer Based Controler;
    OBS: Take care to not break compatibility when working in the Kalman Filters or the Observer Controler;
"""

# Kalman Filter implementation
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
        R_inv = jnp.linalg.inv(self.R_root.T @ self.R_root)
        K = P @ C.transpose() @ R_inv

        # eq 3.21 of Ref [1]
        Q = self.Q_root.T @ self.Q_root
        dPdt = A @ P + P @ A.transpose()+ Q - P @ C.transpose() @ R_inv @ C @ P
        
        # eq 3.23 of Ref [1]
        dxdt = A @ x + B @ u_t.evaluate(t) + K @ (y_t.evaluate(t) - C @ x)

        return (dxdt, dPdt)


# Extended Kalman Filter implementation
class ExtendedKalmanFilter(eqx.Module):

    """Continuous-time Kalman Filter

    Given a sistem and a noisy measurement updates the most probable state.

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

        (measuredTrajectory, recordedInput) = args
        
        controlerInput = recordedInput.evaluate(t)

        # Broadcasts predicted states 
        x_tilde, P = state

        # Evaluates Jacobians
        A = jax.jacobian(self.sys, argnums=1)(t, x_tilde, controlerInput)
        C = jax.jacobian(self.sys.observe, argnums=1)(t, x_tilde)

        # Uses Continuous Kalman filter for state estimation (Observer):
        # eq 3.22 of Ref [1] for observer
        K = P @ C.transpose() @ self.invR 

        # eq 3.21 of Ref [1]
        Q = self.Q.T @ self.Q
        dPodt = A @ P + P @ A.transpose() + Q - P @ C.transpose() @ self.invR @ C @ P

        # Calculo do observador (Ogata 10-71) 
        dx_tildedt = self.sys(t, x_tilde, controlerInput) - K @ (C @ x_tilde - measuredTrajectory.evaluate(t))

        return (dx_tildedt, dPodt)


# Linear Quadractic Regulator implementation
class LinearQuadracticRegulator(eqx.Module):

    """ Linear Quadratic Controler

    Ref:
        [1]Levine, W.S. (Ed.). (2011). The Control Systems Handbook: Control System Advanced Methods, Chapter 14 https://doi.org/10.1201/b10384.
        [2]Ogata, Katsuhiko. (2010). Modern control engineering. Chapter 10. https://www.researchgate.net/publication/317415439_Modern_control_engineering

        
    The continuous time LQR controler was defined according to the description on [2], but the 
    forward in time Differenctial Ricatti Equarti equation formulation was based on [1]
    """

    # System Derived
    sys: eqx.Module # f(t,x,u)

    # Trim control
    trimControl: jnp.ndarray # f(t0, x0, trimControl) ~= 0

    # Controler setup
    Q_kc: jnp.ndarray  # Covariance of the Noise for controler
    R_kc: jnp.ndarray  # Covariance of the residuals for controler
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

        correctedControl, dQdt = self.controlInput(t, state, trajectoryInput.evaluate(t))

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
        correctedControl = self.trimControl - Kc @ (x - trajectoryInput)

        return correctedControl, dQdt
    

# Observer Based Controler implementation
class ObserverBasedControler(eqx.Module):

    """Observer based controler

     Control system with observer controller in the feedforward path;
     Gains are determined by Quadratic Optimal Regulator, using the continuous from of the Algebraic Ricatti Equation

    Ref:
        [1] Optimal and robust estimation. 2nd edition. Page 154.
        https://lewisgroup.uta.edu/ee5322/lectures/CTKalmanFilterNew.pdf
        [2]Error-State LQR Formulation for Quadrotor UAV Trajectory Tracking
        https://arxiv.org/pdf/2501.15768
        [3]Modern Controle Engineering; Ogata 5th Ed.;    
        [4]Lecture notes on LQR/LQG Controler Design; Hespana 2005;
    """
    # System inputs
    controler: LinearQuadracticRegulator
    observer: ExtendedKalmanFilter

    def __init__(self, sys, trimControl, Q_ko, R_ko, Q_kc, R_kc):
        self.observer = ExtendedKalmanFilter(sys, Q_ko, R_ko)
        self.controler = LinearQuadracticRegulator(sys, Q_kc, R_kc, trimControl)

    
    def __call__(self, t, state, args):
        
        x_tilde, P_observer, Q_controler = state

        observedOutputs, trajectoryInput = args

        controlInput, dQ_controlerdt = self.controler.controlInput(t, (x_tilde, Q_controler), (trajectoryInput.evaluate(t)))

        dx_tildedt, dP_observerdt = self.observer(t, (x_tilde, P_observer), (observedOutputs.evaluate(t), controlInput.evaluate(t)))

        return (dx_tildedt, dP_observerdt, dQ_controlerdt)
