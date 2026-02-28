import diffrax as dfx  # https://github.com/patrick-kidger/diffrax
import equinox as eqx  # https://github.com/patrick-kidger/equinox
import optimistix as optx # https://docs.kidger.site/optimistix/
import jax             # https://github.com/jax-ml/jax
import jax.random as jr
from nicegui import app, ui
import jax.numpy as jnp
from functools import partial
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from matplotlib import pyplot as plt


# Euler rotation matrix
def rotationMatrix(orientationArray):
    roll, pitch, yaw = orientationArray
    return  jnp.array([
                        [jnp.cos(yaw) * jnp.cos(pitch), jnp.cos(yaw) * jnp.sin(pitch) * jnp.sin(roll) - jnp.sin(yaw) * jnp.cos(roll), jnp.cos(yaw) * jnp.sin(pitch) * jnp.cos(roll) + jnp.sin(yaw) * jnp.sin(roll)],
                        [jnp.sin(yaw) * jnp.cos(pitch), jnp.sin(yaw) * jnp.sin(pitch) * jnp.sin(roll) + jnp.cos(yaw) * jnp.cos(roll), jnp.sin(yaw) * jnp.sin(pitch) * jnp.cos(roll) - jnp.cos(yaw) * jnp.sin(roll)],
                        [-jnp.sin(pitch), jnp.cos(pitch) * jnp.sin(roll), jnp.cos(pitch) * jnp.cos(roll)]
                     ])

# Body rate to Euler angles rate 
def bodyRate2EulerRate(orientationArray):
    phi, theta, _ = orientationArray
    return jnp.array([[1, jnp.sin(phi)*jnp.tan(theta), jnp.cos(phi)*jnp.tan(theta)],
                      [0,                jnp.cos(phi),               -jnp.sin(phi)],
                      [0, jnp.sin(phi)/jnp.cos(theta), jnp.cos(phi)/jnp.cos(theta)]])

# Trajectory visualization on matplotlib
def plotTrajectory(timeSpan, trajectory, save=False):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    positions   = trajectory[:,0:3]
    orientation = trajectory[:,3:6]

    # Quadrotor body definition in body coordinates
    arm_length = 0.4
    prop_size = 0.1
    arms = [
        (np.array([0,0,0]), np.array([ arm_length, 0, 0])),
        (np.array([0,0,0]), np.array([-arm_length, 0, 0])),
        (np.array([0,0,0]), np.array([0, arm_length, 0])),
        (np.array([0,0,0]), np.array([0,-arm_length, 0]))
    ]

    # Setup figure
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.set_xlim(-1, +10)
    ax.set_ylim(-1, +10)
    ax.set_zlim(-1, +10)

    # Path line
    path_line, = ax.plot([], [], [], lw=1, color="blue")

    # Drone arms
    drone_arms = [ax.plot([], [], [], color="black", lw=2)[0] for _ in arms]

    # Propeller markers
    props = [ax.plot([], [], [], "ro")[0] for _ in arms]

    def init():
        path_line.set_data([], [])
        path_line.set_3d_properties([])
        for a in drone_arms:
            a.set_data([], [])
            a.set_3d_properties([])
        for p in props:
            p.set_data([], [])
            p.set_3d_properties([])
        return [path_line] + drone_arms + props

    def update(i):
        # Update path
        path_line.set_data(positions[:i,0], positions[:i, 1])
        path_line.set_3d_properties(positions[:i, 2])

        # Position and orientation
        pos = np.array(positions[i])
        R = rotationMatrix(orientation[i])

        # Draw arms and propellers
        for j, (p0, p1) in enumerate(arms):
            P0 = pos + R @ p0
            P1 = pos + R @ p1
            drone_arms[j].set_data([P0[0], P1[0]], [P0[1], P1[1]])
            drone_arms[j].set_3d_properties([P0[2], P1[2]])

            # Propeller as a red dot
            props[j].set_data([P1[0]], [P1[1]])
            props[j].set_3d_properties([P1[2]])

        return [path_line] + drone_arms + props

    ani = FuncAnimation(fig, update, frames=len(timeSpan), init_func=init, interval=10, blit=False)

    if save:
        # Save to MP4 (requires ffmpeg installed)
        ani.save("drone_animation.mp4", writer="ffmpeg", fps=30)

    plt.show()

# Trim calculation
def computeTrim(sys, t, state, args):
    '''
    Compute the trim command or an aproximation for it
    '''

    (initialControlInput) = args

    # Returns the acceleration components
    def residual_fn(u, args):
        t_, x_ = args
        return sys(t_, x_, u)[6:]
        
    # Root find f(u) = 0 for u
    sol = optx.root_find(
        residual_fn,
        optx.Newton(rtol=1e-6, atol=1e-6),
        initialControlInput,
        args=(t, state),
    )

    # Return trim solution
    return sol.value

# Create a class for Linear Time Invariant systems
class LTISystem(eqx.Module):
    A: jnp.ndarray
    B: jnp.ndarray
    C: jnp.ndarray
    
    def __call__(self, t: float, state: jnp.ndarray, control: dfx.LinearInterpolation, *args, **kwds):
        return self.A @ state + self.B @ control.evaluate(t)
    
    def observe(self, state: jnp.ndarray):
        return (self.C @ state)


# Create a class for representing Non-Linear Time Invariant System
class NonLTISystem(eqx.Module):
    f=None
    g=None

    def __call__(self, t: float, state: jnp.ndarray, control: dfx.LinearInterpolation, *args, **kwds):
        return self.f(t, state, control.evaluate(t))
    
    def observe(self, t: float, state: jnp.ndarray, control: dfx.LinearInterpolation, *args, **kwds):
        return self.g(t, state, control.evaluate(t))
    
    def linearize(self, t: float, state: jnp.ndarray, control: dfx.LinearInterpolation, *args, **kwds):
        # Gradient of system dynamics with respect to the state
        A = jax.grad(self.f, argnums=1)(t, state, control)
        # Gradient of system dynamics with respect to the control input
        B = jax.grad(self.f, argnums=2)(t, state, control)
        # Gradient of obervation with respect to the state
        C = jax.grad(self.f, argnums=1)(t, state, control)
        return LTISystem(A, B, C)


# Kalman filter implementation
class KalmanFilter(eqx.Module):

    """Continuous-time Kalman Filter

    Ref:
        [1] Optimal and robust estimation. 2nd edition. Page 154.
        https://lewisgroup.uta.edu/ee5322/lectures/CTKalmanFilterNew.pdf
    """

    sys: LTISystem
    x0: jnp.ndarray
    P0: jnp.ndarray
    Q_root: jnp.ndarray  # "matrix roots" to ensure that Q, R are positive definite
    R_root: jnp.ndarray

    def __call__(self, ts, ys, us: jnp.ndarray):

        y_t = dfx.LinearInterpolation(ts, ys)
        u_t = dfx.LinearInterpolation(ts, us)

        y0 = (self.x0, self.P0)

        return dfx.diffeqsolve( dfx.ODETerm(self.KalmanUpdate), 
                                solver = dfx.Dopri5(), 
                                stepsize_controller = dfx.ConstantStepSize(), 
                                t0 = ts[0], 
                                t1 = ts[-1], 
                                y0 = y0, 
                                dt0 = 0.01, 
                                saveat = dfx.SaveAt(ts=ts),
                                args = (y_t, u_t)).ys[0]

    def KalmanUpdate(self, t, y, args):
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


# Kalman filter implementation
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


# LQR implementation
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


# Rigid Body Dynamics using Lagrangian Mechanics in State Space Formulation
# Ref: Physically Based Modeling Rigid Body Simulation by David Baraff
class RigidBodySS(eqx.Module):
    '''
    Class for modeling a rigid body object in a gravitational field in a State Space formulation.

    Properties:
    mass:    float -> Mass of the object
    inertia: array -> Intertia tensor of the object (aligned with the body axis)
    gravity: array -> Gravitational field vector

    Descriptions:

    state: ndarray = [x, y, z, roll, pitch, yaw, u, v, w, p, q, r]
                   = [[generalizedCoordinates], [generalizedVelocities]]

    x, y, z -> Coordinates in the global frame of reference
    roll, pitch, yaw -> Euler angles in the global frame of reference
    u, v, w -> Linear  velocity in the body frame
    p, q, r -> Angular velocity in the body frame
    '''

    mass: float
    inertia: jnp.ndarray
    gravity: jnp.ndarray

    # @partial(jax.jit, static_argnames=['controlInput'])
    def __call__(self, t, state, args):

        # Splits the state into components
        # coordinates      = state[0:3]
        orientation       = state[3:6]
        linearVelocities  = state[6:9]
        angularVelocities = state[9:12]

        controlInput = args

        # Rotates the body linear velocities to ground references
        # coordinatesRate = rotationMatrix(orientationArray = orientation) @ linearVelocities
        coordinatesRate = linearVelocities
        # Turn body angular rates into euler rates
        orientationRate = bodyRate2EulerRate(orientationArray=orientation) @ angularVelocities

        # Computes resultant forces
        resultantForce = self.dynamics(t, state, controlInput)

        # Compute the linear and angular acelerations
        accelerations  = self.acceleration(t, state, resultantForce)

        # Compute the state rate of change
        dState_dt = jnp.concat([coordinatesRate, orientationRate, accelerations])

        return dState_dt

    def lagrangian(self, t, generalizedCooordinates, generalizedVelocities):
        coordinates      = generalizedCooordinates[0:3]
        orientation      = generalizedCooordinates[3:6]
        linearVelocities = generalizedVelocities[0:3]
        angularVelocities= generalizedVelocities[3:6]

        K = 0.5 * self.mass * (linearVelocities.T @ linearVelocities) + 0.5 * (angularVelocities.T @ self.inertia @ angularVelocities)
        T = -self.mass * (self.gravity.T @ coordinates)
        return K - T
    
    def acceleration(self, t, state, resultantForces):
        '''
        Calculates aceleration based on lagrangian.
        Ref: Structure and interpretation of classical mechanics Eq. 1.128 (pg. 69)
        '''
        generalizedCooordinates = state[0: 6]
        generalizedVelocities   = state[6:12]
        d1L  = jax.jacfwd(self.lagrangian, argnums=1)(t, generalizedCooordinates, generalizedVelocities) 
        d2L  = jax.jacfwd(self.lagrangian, argnums=2)
        d0d2L= jax.jacrev(d2L,  argnums=0)(t, generalizedCooordinates, generalizedVelocities)
        d1d2L= jax.jacrev(d2L,  argnums=1)(t, generalizedCooordinates, generalizedVelocities)
        d2d2L= jax.jacrev(d2L,  argnums=2)(t, generalizedCooordinates, generalizedVelocities)
        return jnp.linalg.inv(d2d2L) @ (d1L - d0d2L - d1d2L @ generalizedVelocities + resultantForces)

    def dynamics(self, t, state, controlInput):
        generalizedCooordinates = state[0: 6]
        generalizedVelocities   = state[6:12]
        return jnp.zeros_like(generalizedCooordinates)
    
    def observe(self, t, state):
        return state


# Derives the drone class from the rigid body class
class Drone(RigidBodySS):

    propelerTrustPolar  : eqx.Module 

    propelerTorquePolar : eqx.Module 
    
    density: float = 1.225 # kg/m³

    # Position of the motors
    motorPositions: jnp.ndarray = jnp.array([
        [ 1.0, 0.0, 0.0],
        [ 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [ 0.0,-1.0, 0.0],
    ])
    # Converts the thrust, pitch, roll and yaw commands into target RPSs for the motors
    motorMixingMatrix = jnp.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0,-1.0, 1.0,-1.0],
        [1.0,-1.0,-1.0, 1.0],
        [1.0, 1.0,-1.0,-1.0],
    ])

    # Propelers caracteristics
    propelerDiameters = jnp.array([1.0, 1.0, 1.0, 1.0])

    motorOrientation  = jnp.array([[0.0, 0.0, 1.0] for _ in propelerDiameters])

    motorRotationDirection = jnp.array([[1.0], [-1.0], [1.0], [-1.0]])

        
    # Computes the forces generated by the propelers
    @partial(jax.vmap, in_axes=(None, 0, 0, 0))
    def propelerForces(self, rotorSpeed, speed, diameter):
        '''
        Ref: UIUC Propeler Data Site
        rotorSpeed: rotations per second
        speed: local speed normal to disk
        density: air density
        '''
        # rotorSpeedCorrected = jnp.abs(rotorSpeed)+0.0001 # Add correction that rotor sped can't be negative and is slightly above zero
        J = speed/(rotorSpeed*diameter)
        CT =  self.propelerTrustPolar.evaluate(J)
        CQ = self.propelerTorquePolar.evaluate(J) 
        T = CT * (self.density * rotorSpeed**2 * diameter**4)
        Q = CQ * (self.density * rotorSpeed**3 * diameter**5)
        return jnp.array([T, Q])
    
    # Computes the resultant forces and torques
    def dynamics(self, t, state, controlInput):
        # coordinates = state[0:3]
        orientation = state[3:6]
        linearVelocities  = state[6:9]
        angularVelocities = state[9:12]

        # Evaluate target RPSs in the 
        propelerRotationSpeeds = self.motorMixingMatrix @ controlInput

        # v_engine = V + omega x r
        engineFlowSpeedVector = linearVelocities + jnp.linalg.cross(angularVelocities, self.motorPositions)
        
        # Takes the norm of the absolute value + small bias to stabelize derivative in near zero
        engineFlowSpeeds = jnp.linalg.norm(jnp.absolute(engineFlowSpeedVector)+1e-12, axis=1)

        # Calculate thrust and torques values
        propelerForce = self.propelerForces(propelerRotationSpeeds, 
                                            engineFlowSpeeds,
                                            self.propelerDiameters)
        thrust, torque = propelerForce.T
        
        # Orientates the trust and torque value
        thrustVector = thrust[:,None] * self.motorOrientation
        thrustTorque = jnp.linalg.cross(self.motorPositions, thrustVector)
        propelerTorque = self.motorRotationDirection * torque[:,None] * self.motorOrientation

        torqueVector = propelerTorque + thrustTorque

        # Sum thrust and torques on global frame of referece
        rotMat = rotationMatrix(orientation)
        resultantThrust = jnp.sum(thrustVector @ rotMat.T, axis=0)
        resultantTorque = jnp.sum(torqueVector @ rotMat.T, axis=0) 

        # Concatenate and returns resultants
        return jnp.concatenate([resultantThrust, resultantTorque])

class DroneVisualizer:
    def __init__(self, trajectory, timeSpan,labels, stl_path='static/drone.stl', update_interval=0.05, target_trajectory=None):
        """
        DroneVisualizer for animating a drone along a trajectory.

        Parameters
        ----------
        trajectory : list[list[float]]
            List of poses in the form [[x, y, z, pitch, roll, yaw], ...]
        stl_path : str
            Path to the STL file of the drone.
        update_interval : float
            Time step in seconds for updating the animation.
        """
        # normalize trajectory input
        if isinstance(trajectory[0][0], (float, int)):  # single trajectory
            self.trajectories = [trajectory]
        else:  # already multiple
            self.trajectories = trajectory

        self.labels = labels
        self.timeSpan = timeSpan
        self.stl_path = stl_path
        self.update_interval = update_interval
        self.index = 0
        self.target_trajectory = target_trajectory

        # mapping from index to human-readable label
        self.columns = {
            "tempo (s)" : 12,
            "x (m)" : 0,
            "y (m)" : 1,
            "z (m)" : 2,
            "pitch (rad)" : 3,
            "roll (rad)" : 4,
            "yaw (rad)" : 5,
            "u (m/s)" : 6,
            "v (m/s)" : 7,
            "w (m/s)" : 8,
            "p (rad/s)" : 9,
            "q (rad/s)" : 10,
            "r (rad/s)" : 11,
        }

        colors = ["#016464", "#FF5733", "#2ECC71", "#E67E22", "#9B59B6", "#3498DB"]

        # serve static files
        app.add_static_files('/stl', 'static')

        # GUI Layout
        with ui.row().classes('w-full h-screen gap-0'):
            # 3D scene
            with ui.card().classes('w-2/3 h-full p-0 border-0'): 
                with ui.scene(background_color="#040508").classes('w-full h-screen') as self.scene:
                    self._add_coordinate_system('origin')

                    self.scene.spot_light(distance=100, intensity=0.5).move(-10, 0, 10)

                    # plot each trajectory
                    for i,traj in enumerate(self.trajectories):
                        color = colors[i%len(colors)]
                        self.scene.point_cloud([item[0:3] for item in traj],
                                               point_size=0.05).material(color)


                    if self.target_trajectory is not None:
                        self.scene.point_cloud([item[0:3] for item in self.target_trajectory[0::5]], point_size=0.05).material("#FFE100")

                    # load drone model
                    self.drone = self.scene.stl(f'/stl/{stl_path.split("/")[-1]}').scale(2).material("#30B8EE")
                    
                ui.label(f"Camera Position:")


            with ui.card().classes('w-1/3 h-full p-2 border-0'):
                ui.label("Trajectory Plots").classes("text-lg font-bold")

                # Dropdowns for selecting x and y
                with ui.row():
                    self.x_axis = ui.select(list(self.columns.keys()), value="tempo (s)", label="X Axis").classes("w-36")
                    self.y_axis = ui.select(list(self.columns.keys()), value="x (m)", label="Y Axis").classes("w-36")
                    # Button to add new plot
                    ui.button("Add Plot", on_click=self._add_plot).classes("mt-2")
                
                # Container for stored plots
                self.plots_container = ui.column()

        # start animation
        ui.timer(self.update_interval, self._update)

    def _add_coordinate_system(self, name: str, length: float = 0.25):
        with ui.scene.group():
            for label, color, rx, ry, rz in [
                ('x', '#ff0000', 0, 0, -jnp.pi / 2),
                ('y', '#00ff00', 0, 0, 0),
                ('z', '#0000ff', jnp.pi / 2, 0, 0),
            ]:
                with ui.scene.group().rotate(rx, ry, rz):
                    ui.scene.cylinder(0.02 * length, 0.02 * length, 0.8 * length) \
                        .move(y=0.4 * length).material(color)
                    ui.scene.cylinder(0, 0.1 * length, 0.2 * length) \
                        .move(y=0.9 * length).material(color)
                    ui.scene.text(label, style=f'color: {color}') \
                        .move(y=1.1 * length)
            ui.scene.text(name, style='color: #808080')

    def _update(self):

        traj = self.trajectories[0]
        x, y, z, pitch, roll, yaw = traj[self.index % len(traj)][0:6]

        # move and rotate drone
        self.drone.move(x, y, z)
        self.drone.rotate(pitch, roll, yaw)

        self.index += 1

    def _add_plot(self):
        """Add current preview as a permanent plot with a remove button"""
        x_idx = self.columns[self.x_axis.value]
        y_idx = self.columns[self.y_axis.value]

        with self.plots_container:
            with ui.card().classes("p-2 relative") as card:

                # remove card button
                ui.button("❌", on_click=card.delete) \
                    .classes("absolute bottom-1 right-1 text-xs p-1 min-w-6 h-6 rounded-full")

                # a placeholder to store the latest figure object
                fig_holder = {}

                # SAVE BUTTON
                def save_plot():
                    if 'fig' in fig_holder:
                        fig = fig_holder['fig']
                        fig.savefig(f"{self.x_axis.value[0]}Vs{self.y_axis.value.split()[0].title()}.png")
                        ui.notify(f"Plot saved to {self.x_axis.value[0]}Vs{self.y_axis.value.title()}.png")
                    else:
                        ui.notify("Figure not generated yet")

                ui.button("💾", on_click=save_plot).classes("absolute bottom-1 left-1 text-xs p-1 min-w-6 h-6 rounded-full")

                # the actual plot
                with ui.pyplot(figsize=(7.5, 3)) as plt_area:
                    fig = plt.gcf()     
                    ax = fig.gca()

                    for i, (trajectory, lable) in enumerate(zip(self.trajectories, self.labels)):
                        trajectory = jnp.array(trajectory)
                        if self.target_trajectory is not None:
                            target_trajectory = jnp.array(self.target_trajectory)

                        if x_idx != 12 and y_idx != 12:
                            ax.plot(trajectory[:, x_idx], trajectory[:, y_idx], label=lable)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(target_trajectory[:, x_idx], target_trajectory[:, y_idx], ':', label='Objetivo')

                        elif x_idx == 12 and y_idx != 12:
                            ax.plot(self.timeSpan, trajectory[:, y_idx], label=lable)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(self.timeSpan, target_trajectory[:, y_idx], ':', label='Objetivo')

                        elif x_idx != 12 and y_idx == 12:
                            ax.plot(trajectory[:, x_idx], self.timeSpan, label=lable)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(target_trajectory[:, y_idx], self.timeSpan, ':', label='Objetivo')

                        elif x_idx == 12 and y_idx == 12:
                            ax.plot(self.timeSpan, self.timeSpan, label=lable)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(self.timeSpan, self.timeSpan, ':', label='Objetivo')

                    ax.set_xlabel(self.x_axis.value)
                    ax.set_ylabel(self.y_axis.value)
                    ax.legend(
                                loc='upper left',
                                bbox_to_anchor=(1.02, 1),
                                borderaxespad=0.,
                                ncol=1
                            )
                    for line in ax.get_lines():
                        line.set_linewidth(1.0)
                    ax.grid()
                    fig.tight_layout()


                    # store reference to this figure for use by Save button
                    fig_holder['fig'] = fig
    def run(self):
        """Start the UI app loop."""
        ui.run()


@dataclass
class Keyframe:
    t: float                   # time [s]
    position: np.ndarray       # shape (3,)
    euler: np.ndarray          # (roll, pitch, yaw) in radians


class KeyframeTrajectory:
    def __init__(self, keyframes: List[Keyframe]):
        if len(keyframes) < 2:
            raise ValueError("At least 2 keyframes are required")

        self.keyframes = sorted(keyframes, key=lambda k: k.t)


    def __interpKeyframe(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return interpolated (position, orientation matrix) at time t"""
        # Clamp to endpoints
        if t <= self.keyframes[0].t:
            kf = self.keyframes[0]
            return jnp.concat([kf.position, kf.euler])

        if t >= self.keyframes[-1].t:
            kf = self.keyframes[-1]
            return jnp.concat([kf.position, kf.euler])

        # Find segment
        for k1, k2 in zip(self.keyframes[:-1], self.keyframes[1:]):
            if k1.t <= t <= k2.t:
                alpha = (t - k1.t) / (k2.t - k1.t)

                pos = (1 - alpha) * k1.position + alpha * k2.position
                euler = (1 - alpha) * k1.euler + alpha * k2.euler  # linear interp
                return jnp.concat([pos, euler])

        raise RuntimeError("Time not in keyframe range")
    
    def sample(self, timeSpan: jnp.ndarray) -> jnp.ndarray:
        state = jnp.array([self.__interpKeyframe(t) for t in timeSpan])
        return jnp.block([state, jnp.gradient(state, timeSpan, axis=0)])

class InterpolatorTrajectory:
    """
    A trajectory defined by a function interp_func(t) -> [x, y, z, roll, pitch, yaw].
    Produces the same output structure as KeyframeTrajectory.sample().
    """
    def __init__(self, interp_func: dfx.LinearInterpolation):
        """
        Parameters
        ----------
        interp_func : function
            A function that takes time t and returns a jnp.ndarray with shape (6,)
            ordered as [x, y, z, roll, pitch, yaw].
        """
        self.interp_func = interp_func

    def sample(self, timeSpan: jnp.ndarray) -> jnp.ndarray:
        """
        Returns
        -------
        jnp.ndarray with shape (N, 12), where:
        - columns 0..5  = [x, y, z, roll, pitch, yaw]
        - columns 6..11 = their time derivatives
        """
        # Evaluate the interpolator over time
        state = jnp.array([self.interp_func.evaluate(t) for t in timeSpan])

        # Append derivatives: dx/dt, dy/dt, ...
        dstate = jnp.gradient(state, timeSpan, axis=0)

        return jnp.hstack([state, dstate]).tolist()
    
def __testeKeyframeTrajectory():

    kf = [
        Keyframe(0.0, np.array([0, 0, 0]), np.radians([0, 0, 0])),
        Keyframe(2.0, np.array([5, 0, 2]), np.radians([0, 0, 90])),
        Keyframe(4.0, np.array([5, 5, 3]), np.radians([45, 30, 180])),
    ]

    traj = KeyframeTrajectory(kf)

    timeSpan = np.linspace(0, 4, 20)
    print(traj.sample(timeSpan=timeSpan).shape)


def __testeVisualizar():
    # generate a circular trajectory
    trajectory = []
    for t in range(500):
        x = jnp.cos(t/20) * 2
        y = jnp.sin(t/20) * 2
        z = 3 + 0.5 * jnp.sin(t/10)
        pitch = 0.3 * jnp.sin(t/25)
        roll  = 0.2 * jnp.sin(t/15)
        yaw   = t / 50
        trajectory.append([x, y, z, pitch, roll, yaw])

    vis = DroneVisualizer(trajectory, stl_path='static/drone.stl')

    vis.run()


if __name__ == "__main__":
    # # --- Configuração Inicial (sem alterações) ---
    # jax.config.update("jax_enable_x64", True)
    # A = jnp.array([[0, 1, 1], [1, -5, 1], [2, 0, 1]], dtype=jnp.float64)
    # B = jnp.array([[1, 1], [-3, 1], [1, 1]], dtype=jnp.float64)
    # n = A.shape[0]
    # m = B.shape[1]

    # desiredVals = jnp.array([-3+4j, -3-4j, -4])
    # coeffs = jnp.poly(desiredVals)

    # # --- CÁLCULO CORRIGIDO DE phiA ---
    # # Usaremos a formulação que você usou originalmente, que estava correta.
    # # phi(A) = c_0*A^n + c_1*A^(n-1) + ... + c_n*I
    # # Onde n = 3 e len(coeffs) = n+1 = 4.
    # # A potência para o coeficiente coeffs[i] é (len(coeffs) - 1 - i).
    # phiA = jnp.sum(jnp.array([
    #     c * jnp.linalg.matrix_power(A, len(coeffs) - 1 - i)
    #     for i, c in enumerate(coeffs)
    # ]), axis=0)

    # print(f"phiA calculado:\n{phiA}\n")

    # # --- VERIFICAÇÃO DE phiA ---
    # # Vamos garantir que nosso phiA corresponde ao valor do artigo (Eq. 57)
    # phiA_artigo = jnp.array([
    #     [129., 27., 69.],
    #     [39., -18., 39.],
    #     [126., 12., 186.]
    # ])
    # assert jnp.allclose(phiA, phiA_artigo), "ERRO: O cálculo de phiA está incorreto!"
    # print("✅ Verificação de phiA bem-sucedida! O valor corresponde ao do artigo.\n")

    # # --- Continuação do Cálculo (sem alterações) ---
    # # Matriz de controlabilidade
    # C = jnp.hstack([jnp.linalg.matrix_power(A, i) @ B for i in range(n)])
    # # Pseudoinversa à direita
    # C_plus = C.T @ jnp.linalg.inv(C @ C.T)

    # # Particionando C_plus para obter as últimas 'm' linhas
    # Cl_plus = C_plus[m*(n-1):, :]
    
    # # Cálculo da solução de norma mínima (y=0)
    # K_solucao = -Cl_plus @ phiA

    # print(f"Solução K (para y=0):\n{K_solucao}\n")

    # # --- VERIFICAÇÃO FINAL --

    # K2_artigo = jnp.array([
    #     [ 0.6807, -2.3477, -2.9052],
    #     [-1.0986, -4.3332, -5.3868]
    # ])


    # A_closed_loop = A + B @ K_solucao
    # eigVals_calculados = jnp.linalg.eigvals(A_closed_loop)
    
    # # Ordenar para facilitar a comparação
    # eigVals_calculados_sorted = eigVals_calculados[jnp.argsort(jnp.real(eigVals_calculados))]
    # desiredVals_sorted = desiredVals[jnp.argsort(jnp.real(desiredVals))]

    # print(f"Autovalores desejados (ordenados):\n{desiredVals_sorted}\n")
    # print(f"Autovalores da malha fechada (ordenados):\n{eigVals_calculados_sorted}\n")

    # assert jnp.allclose(jnp.sort(eigVals_calculados), jnp.sort(desiredVals), rtol=10**-4), "ERRO FINAL: Os autovalores ainda não correspondem!"
    # print("✅ Sucesso! Os autovalores da malha fechada agora correspondem aos valores desejados.")

    import jax
    import jax.numpy as jnp
    from scipy.linalg import solve_continuous_are
    from functools import partial

    # Reutilizando as matrizes A e B
    A = jnp.array([[0, 1, 1], [1, -5, 1], [2, 0, 1]], dtype=jnp.float64)
    B = jnp.array([[1, 1], [-3, 1], [1, 1]], dtype=jnp.float64)

    # @jax.jit
    def solve_lqr(A, B, Q, R):
        """
        Calcula o ganho LQR ótimo K para a lei de controle u = -Kx.
        """
        # 1. Resolve a Equação Algébrica de Riccati Contínua (CARE)
        # A'P + PA - PBR^-1B'P + Q = 0
        P = solve_continuous_are(A, B, Q, R)
        
        # 2. Calcula o ganho K ótimo
        # K = R^-1 B' P
        R_inv = jnp.linalg.inv(R)
        K = R_inv @ B.T @ P
        return K

    # --- Execução ---
    print("\n--- Abordagem 2: Regulador Linear Quadrático (LQR) ---")

    # 1. Definir as matrizes de peso Q e R
    # Q penaliza o desvio dos estados (n x n)
    # Começamos com a matriz identidade, tratando todos os estados com igual importância.
    Q = jnp.eye(A.shape[0]) 

    # R penaliza o esforço de controle (m x m)
    # Um valor baixo em R permite um controle mais agressivo.
    R = jnp.eye(B.shape[1]) * 0.1

    # 2. Calcular o ganho K via LQR
    K_lqr = solve_lqr(A, B, Q, R)

    # 3. Analisar os resultados
    A_closed_loop_lqr = A - B @ K_lqr
    eigvals_lqr = jnp.linalg.eigvals(A_closed_loop_lqr)

    print(f"Matrizes de Peso:\nQ = \n{Q}\nR = \n{R}\n")
    print(f"Matriz de Ganho K_LQR calculada:\n{K_lqr}\n")
    print(f"Polos ótimos obtidos via LQR:\n{jnp.sort(eigvals_lqr)}\n")

    print(f"{jnp.linalg.eigvals(A)}\n{eigvals_lqr}")

    # Verificação de estabilidade (todos os polos devem ter parte real negativa)
    if jnp.all(jnp.real(eigvals_lqr) < 0):
        print("✅ Sucesso! O sistema estabilizado com LQR é estável.")