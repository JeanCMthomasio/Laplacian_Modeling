# Study of system dynamics modeling through the Euler-Lagrange method
# By Jean Carlos Matter Thomasio

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx
from matplotlib import pyplot as plt
import time
from functools import partial
from os import environ
from visulization import DroneVisualizer 
# import aerosandbox as asb


# scientific_style = {
#     # Figure properties
#     'figure.facecolor': 'white',
#     'figure.edgecolor': 'white',
    
#     # Axes properties
#     'axes.facecolor': 'white',
#     'axes.edgecolor': 'black',
#     'axes.linewidth': 1.0,
#     'axes.grid': False,
#     'axes.titlesize': 11,
#     'axes.labelsize': 10,
#     'axes.labelcolor': 'black',
#     'axes.axisbelow': True,
#     'axes.prop_cycle': plt.cycler('color', ['black', 'black', 'black', 'black']) + 
#                        plt.cycler('linestyle', ['-', '--', '-.', ':']),
    
#     # Grid properties (if enabled)
#     'grid.color': 'black',
#     'grid.linestyle': ':',
#     'grid.linewidth': 0.5,
#     'grid.alpha': 0.3,
    
#     # Line properties
#     'lines.linewidth': 1.5,
#     'lines.color': 'black',
#     'lines.markersize': 6,
    
#     # Patch properties
#     'patch.edgecolor': 'black',
#     'patch.facecolor': 'white',
#     'patch.linewidth': 1.0,
    
#     # Font properties
#     'font.family': 'serif',
#     'font.size': 10,
#     'text.color': 'black',
    
#     # Legend properties
#     'legend.frameon': True,
#     'legend.framealpha': 1.0,
#     'legend.facecolor': 'white',
#     'legend.edgecolor': 'black',
#     'legend.fontsize': 9,
    
#     # Tick properties
#     'xtick.color': 'black',
#     'xtick.labelsize': 9,
#     'xtick.direction': 'in',
#     'ytick.color': 'black',
#     'ytick.labelsize': 9,
#     'ytick.direction': 'in',
    
#     # Savefig properties
#     'savefig.facecolor': 'white',
#     'savefig.edgecolor': 'white',
#     'savefig.dpi': 300,
# }

# # Apply the style
# plt.rcParams.update(scientific_style)
plt.style.use('scientific_bw')

environ['JAX_PLATFORMS'] = 'cpu'

# Euler rotation matrix
def rotationMatrix(orientationArray):
    roll, pitch, yaw = orientationArray
    return  jnp.array([
                        [jnp.cos(yaw) * jnp.cos(pitch), jnp.cos(yaw) * jnp.sin(pitch) * jnp.sin(roll) - jnp.sin(yaw) * jnp.cos(roll), jnp.cos(yaw) * jnp.sin(pitch) * jnp.cos(roll) + jnp.sin(yaw) * jnp.sin(roll)],
                        [jnp.sin(yaw) * jnp.cos(pitch), jnp.sin(yaw) * jnp.sin(pitch) * jnp.sin(roll) + jnp.cos(yaw) * jnp.cos(roll), jnp.sin(yaw) * jnp.sin(pitch) * jnp.cos(roll) - jnp.cos(yaw) * jnp.sin(roll)],
                        [-jnp.sin(pitch), jnp.cos(pitch) * jnp.sin(roll), jnp.cos(pitch) * jnp.cos(roll)]
                     ])

def bodyRate2EulerRate(orientationArray):
    phi, theta, _ = orientationArray
    return jnp.array([[1, jnp.sin(phi)*jnp.tan(theta), jnp.cos(phi)*jnp.tan(theta)],
                      [0,                jnp.cos(phi),               -jnp.sin(phi)],
                      [0, jnp.sin(phi)/jnp.cos(theta), jnp.cos(phi)/jnp.cos(theta)]])

# Harmonic Oscialtor Model using Lagrangian Mechanics
# Ref: Structure and interpretation of classical mechanics 2.10 
class HarmonicOscilator(eqx.Module):
    mass: float
    spring: float

    def __call__(self, t, position, velocity):
        K = 0.5 * self.mass  *  (velocity.T @ velocity)
        T = 0.5 * self.spring * (position.T @ position) + 9.81 * self.mass * position[2]
        return K-T
    
    @jax.jit
    def acceleration(self, t, position, velocity):
        d1L  = jax.jacfwd(self, argnums=1)(t, position, velocity) 
        d2L  = jax.jacfwd(self, argnums=2)
        d0d2L= jax.jacrev(d2L,  argnums=0)(t, position, velocity)
        d1d2L= jax.jacrev(d2L,  argnums=1)(t, position, velocity)
        d2d2L= jax.jacrev(d2L,  argnums=2)(t, position, velocity)
        return jnp.linalg.inv(d2d2L) @ (d1L - d0d2L - d1d2L @ velocity )

# Teste harmonic system
def simulateHarmonic():
    positions = [jnp.array([0.0,0.0,0.0]), jnp.array([0.0,0.0,0.0])]
    velocitys = [jnp.array([0.0,0.0,0.0]), jnp.array([0.0,0.0,0.0])]

    projetil = HarmonicOscilator(mass=1.0, spring=100)

    n_time_points = 1000
    t0 = 0.0
    tf = 1.0
    timeSpan = jnp.linspace(t0, tf, n_time_points)
    dt = (tf-t0)/n_time_points

    startTime = time.time()
    for i, t in enumerate(timeSpan, start=1):

        acc = projetil.acceleration(t, positions[i], velocitys[i])

        possition_new =  positions[i] + velocitys[i] * dt +  0.5 * acc * dt**2
        positions.append(possition_new)

        velocitys_new = (4*velocitys[i] - velocitys[i-1] + 2*acc * dt)/3
        velocitys.append(velocitys_new)

    print(f"Time for loop execution: {time.time()-startTime}")

    plt.plot(timeSpan, [z for x,y,z in velocitys][1:-1])
    # plt.plot(timeSpan, [jnp.cos(t*jnp.sqrt(100)) for t in timeSpan])
    plt.show()

# simulateHarmonic()

# Rigid Body Dynamics using Lagrangian Mechanics in State Space Formulation
# Ref: Structure and interpretation of classical mechanics 2.10 
class AxisSymetricTopStateSpace(eqx.Module):
    '''
    Class for modeling a axissymetric top
    '''
    @jax.jit
    def __call__(self, t, state, args):

        # Splits the state into components
        # orientation      = state[0:3]
        angularVelocities = state[3:6]
    
        # Compute the linear and angular aceletations
        accelerations   = self.acceleration(t, state, args)

        # Compute the state rate of change
        dState_dt = jnp.concat([angularVelocities, accelerations])
        return dState_dt

    @jax.jit
    def lagrangian(self, t, generalizedCooordinates, generalizedVelocities):
        theta, phi, psi          = generalizedCooordinates
        thetaDot, phiDot, psiDot = generalizedVelocities
        K = 0.5 * (3.28*10**-4) * (thetaDot**2 + phiDot**2 * jnp.sin(theta)**2) + 0.5 * (6.60*10**-5) * (psiDot + phiDot * jnp.cos(theta))**2
        T = 0.0456 * jnp.cos(theta)
        return K-T
    
    @jax.jit
    def acceleration(self, t, state, generalizedForces):
        '''
        Ref: Structure and interpretation of classical mechanics Eq. 1.128 (pág. 69)
        '''
        generalizedCooordinates = state[0: 3]
        generalizedVelocities   = state[3: 6]
        d1L  = jax.jacfwd(self.lagrangian, argnums=1)(t, generalizedCooordinates, generalizedVelocities) 
        d2L  = jax.jacfwd(self.lagrangian, argnums=2)
        d0d2L= jax.jacrev(d2L,  argnums=0)(t, generalizedCooordinates, generalizedVelocities)
        d1d2L= jax.jacrev(d2L,  argnums=1)(t, generalizedCooordinates, generalizedVelocities)
        d2d2L= jax.jacrev(d2L,  argnums=2)(t, generalizedCooordinates, generalizedVelocities)
        return jnp.linalg.inv(d2d2L) @ (d1L - d0d2L - d1d2L @ generalizedVelocities + generalizedForces)

# Teste axisismetic top
def simulateAxisSymetricTop():
    initialState = jnp.concat([jnp.array([0.1,0.0,0.0]),  # Orientation
                               jnp.array([0.0,-15.0,140.0])]) # Angular Velocity

    axisSymetricTop = AxisSymetricTopStateSpace()

    n_time_points = 1000
    t0 = 0.0
    tf = 2.0
    timeSpan = jnp.linspace(t0, tf, n_time_points)
    dt = (tf-t0)/n_time_points

    startTime = time.time()
    xs = dfx.diffeqsolve(dfx.ODETerm(axisSymetricTop), 
                         solver = dfx.Dopri5(), 
                         stepsize_controller = dfx.ConstantStepSize(), 
                         t0 = timeSpan[0], 
                         t1 = timeSpan[-1], 
                         y0 = initialState, 
                         dt0 = dt, 
                         saveat = dfx.SaveAt(ts=timeSpan),
                         args = (jnp.array([0.0,0.0,0.0])))
    

    print(f"Time for loop execution: {time.time()-startTime}")

    # Structure and interpretation of classical mechanics Figure 2.5
    plt.plot(timeSpan, jnp.pi - xs.ys[:,0], label=r"theta")
    plt.xlabel("Tempo")
    plt.ylabel(r'$\pi - \theta$ (Angulo de Inclinação)')
    plt.ylim(0, jnp.pi)
    plt.grid()
    plt.show()


    # Structure and interpretation of classical mechanics Figure 2.6
    phi = jnp.mod(xs.ys[:,1], 2*jnp.pi)
    mask = jnp.abs(jnp.diff(phi))>5.0
    phi = phi[1:].at[mask].set(jnp.nan)
    plt.plot(timeSpan[1:], phi, label="phi")
    plt.xlabel("Tempo")
    plt.ylabel(r'$\phi$ (Angulo de Precessão)')
    plt.ylim(0, 2*jnp.pi)
    plt.grid()
    plt.show()


    # Structure and interpretation of classical mechanics Figure 2.7
    plt.plot(timeSpan, xs.ys[:,5], label="psiDot")
    plt.xlabel("Tempo")
    plt.ylabel(r'$\dot{\psi}$ (Velocidade de Rotação)')
    plt.ylim(0, 200)
    plt.grid()
    plt.show()

# simulateAxisSymetricTop()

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
    gravity: jnp.ndarray = jnp.array([0.0, 0.0, -9.81])

    @partial(jax.jit, static_argnames=['generalizedForces', 'controlInput'])
    def __call__(self, t, state, generalizedForces, controlInput = None):

        # Splits the state into components
        # coordinates      = state[0:3]
        orientation       = state[3:6]
        linearVelocities  = state[6:9]
        angularVelocities = state[9:12]
        
        # Rotates the body linear velocities to ground references
        # coordinatesRate = rotationMatrix(orientationArray = orientation) @ linearVelocities
        coordinatesRate = linearVelocities
        # Turn body angular rates into euler rates
        orientationRate = bodyRate2EulerRate(orientationArray=orientation) @ angularVelocities

        # Computes resultant forces
        resultantForce = generalizedForces(t, state) + self.dynamics(t, state, controlInput)

        # Compute the linear and angular acelerations
        accelerations  = self.acceleration(t, state, resultantForce)

        # Correct for constrains
        constrainedAccelerations = self.constrainAccelerations(t, state, accelerations)

        # Compute the state rate of change
        dState_dt = jnp.concat([coordinatesRate, orientationRate, constrainedAccelerations])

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

    def constrains (self, state):
        pass
        
    def constrainAccelerations(self, t, state, accelerations):
        '''
        Computes forces due to the geometric constrains imposed
        '''
        return accelerations

    def dynamics(self, t, state, controlInput):
        generalizedCooordinates = state[0: 6]
        generalizedVelocities   = state[6:12]
        return jnp.zeros_like(generalizedCooordinates)


def unbalancedPropeler():
    '''
    Evaluates the RigidBodySS class by investigating the intermediate Axis theorem
    '''
    body = RigidBodySS(mass = 0.104,
                       inertia= jnp.array([[ 4.756,      0.0,   0.389],
                                           [   0.0, 1371.795,      0.0], 
                                           [0.389,      0.0, 1374.817]]),
                       gravity=jnp.array([0.0, 0.0, 0.0]))
    

    rotSpeed =4.0 * (2*jnp.pi)
    initPosition   = jnp.array([  0.0,  0.0, 0.1])
    initOrienttion = jnp.array([  0.0,  0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
    initAngVelocity= jnp.array([  0.0,  0.0, -rotSpeed])
    initState = jnp.concat([initPosition, initOrienttion, initLinVelocity, initAngVelocity])

    PHASE = jnp.pi/2
    def harmonicForce(t, state):
        generalizedCooordinates = state[0: 6]
        # generalizedVelocities   = state[6:12]
        # return -generalizedVelocities
        return jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, -1000.0*jnp.sin(rotSpeed*t/(2*jnp.pi) + PHASE)])
    
    def noForce(t, state):
        # generalizedCooordinates = state[0: 6]
        # generalizedVelocities   = state[6:12]
        # return -generalizedVelocities
        return jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    
    dt = 0.0011
    t0 = 0.0
    tf = 10*(2*jnp.pi)/rotSpeed
    timeSpan = jnp.arange(t0, tf,dt)

    xs = dfx.diffeqsolve(dfx.ODETerm(body), 
                        solver = dfx.Dopri5(), 
                        stepsize_controller = dfx.PIDController(atol=10**(-6), rtol=10**(-6)), 
                        t0 = t0, 
                        t1 = tf, 
                        dt0 = dt,
                        saveat= dfx.SaveAt(ts=timeSpan),
                        y0 = initState, 
                        max_steps= 100_000,
                        args = (harmonicForce))
    
    # Plots the Euler Angle Rates
    rotVel = xs.ys[:,9:12]
    orientation = xs.ys[:,3:6]
    omega = jax.vmap(lambda rot, orientation: bodyRate2EulerRate(orientation) @ rot)(rotVel, orientation)
    

    teste = xs.ys.at[:,5].set(xs.ys[:,5] % (2*jnp.pi))
        
    vis = DroneVisualizer(trajectory = [(jnp.block([teste[:,:]])).tolist()], timeSpan=timeSpan, stl_path='static/propeler.stl', update_interval=dt)

    vis.run()

    # plt.plot(timeSpan, omega[:,0], label=r"$\dot{\theta}$")
    # plt.plot(timeSpan, omega[:,1], label=r"$\dot{\phi}$")
    # plt.plot(timeSpan, omega[:,2], label=r"$\dot{\psi}$")
    # # plt.title("Euler Angle Rates")
    # plt.xlabel("Tempo")
    # plt.ylabel("Velocidades de Rotação")
    # plt.grid()
    # plt.legend()
    # plt.show()

    # plt.plot(timeSpan, orientation[:,0], label=r"${\theta}$")
    # plt.plot(timeSpan, orientation[:,1], label=r"${\phi}$")
    # plt.plot(timeSpan, orientation[:,2], label=r"${\psi}$")
    # # plt.title("Euler Angle Rates")
    # plt.xlabel("Tempo")
    # plt.ylabel("Angulos de Euler")
    # plt.grid()
    # plt.legend()
    # plt.show()


    
unbalancedPropeler()

# Derives the drone class from the rigid body class
# class Drone(RigidBodySS):
    
#     density: float = 1.0

#     # Converts the thrust, pitch, roll and yaw commands into target RPSs for the motors
#     motorMixingMatrix = jnp.array([
#         [1.0, 1.0, 1.0, 1.0],
#         [1.0,-1.0, 1.0,-1.0],
#         [1.0,-1.0,-1.0, 1.0],
#         [1.0, 1.0,-1.0,-1.0],
#     ])

#     # Position of the motors
#     motorPositions = jnp.array([
#         [ 1.0, 0.0, 0.0],
#         [ 0.0, 1.0, 0.0],
#         [-1.0, 0.0, 0.0],
#         [ 0.0,-1.0, 0.0],
#     ])

#     # Propelers caracteristics
#     propelerDiameters = jnp.array([1.0, 1.0, 1.0, 1.0])

#     propelerTrustPolar  = jnp.full_like(propelerDiameters, fill_value=dfx.LinearInterpolation(ts=jnp.linspace(-0.1, 1, 10), ys=jnp.linspace(0.1, -0.02, 10)))
    
#     propelerTorquePolar = jnp.full_like(propelerDiameters, fill_value=dfx.LinearInterpolation(ts=jnp.linspace(-0.1, 1, 10), ys=jnp.linspace(0.1, -0.02, 10)))
    
#     # Computes the forces generated by the propelers
#     def propelerForces(self, rps:float, speed:float, density:float, diameter:float, Ct:dfx.LinearInterpolation, Cq:dfx.LinearInterpolation):
#         '''
#         Ref: UIUC Propeler Data Site
#         '''
#         J = speed/(rps*diameter)
#         T = Ct.evaluate(J) * (density * rps**2 * diameter**4)
#         Q = Cq.evaluate(J) * (density * rps**3 * diameter**5)
#         return jnp.array([T, Q])
    
#     def dynamics(self, t, state, controlInput:dfx.LinearInterpolation):
#         # coordinates      = state[0:3]
#         # orientation       = state[3:6]
#         linearVelocities  = state[6:9]
#         angularVelocities = state[9:12]

#         # Evaluate target RPSs in the 
#         propelerRotationSpeed = self.motorMixingMatrix @ controlInput.evaluate(t)

#         # v_engine = V + omega x r
#         engineSpeed = linearVelocities + jnp.linalg.cross(angularVelocities, self.motorPositions)

#         # Calculate trhust and torques
#         thrusts, torques = self.propelerForces( propelerRotationSpeed, 
#                                                 engineSpeed, 
#                                                 self.density, 
#                                                 self.propelerDiameters, 
#                                                 self.propelerTrustPolar, 
#                                                 self.propelerTorquePolar )

#         # Sum thrust and torques
#         resultantThrust = jnp.sum(thrusts)
#         resultantTorque = jnp.sum(torques)

#         # Concatenate and returns resultants
#         return jnp.concatenate([resultantThrust, resultantTorque])

# # Tests Drone Class
# def droneSimulation():
#     '''
#     Evaluates the RigidBodySS class by investigating the intermediate Axis theorem
#     '''    
#     drone = Drone(mass = 1.0,
#                   inertia= jnp.array([[100.0, 0.0, 0.0],[0.0, 100.0, 0.0], [0.0, 0.0, 100.0]]))

#     initPosition   = jnp.array([  0.0,  0.0, 0.0])
#     initOrienttion = jnp.array([  0.0,  0.0, 0.0])
#     initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
#     initAngVelocity= jnp.array([  0.0,  0.0, 0.0])
#     initState = jnp.concat([initPosition, initOrienttion, initLinVelocity, initAngVelocity])



#     # dt = 0.01
#     # t0 = 0.0
#     # tf = 10.0
#     # timeSpan = jnp.arange(t0, tf,dt)

#     # xs = dfx.diffeqsolve(dfx.ODETerm(drone), 
#     #                     solver = dfx.Dopri5(), 
#     #                     stepsize_controller = dfx.PIDController(atol=10**(-6), rtol=10**(-6)), 
#     #                     t0 = t0, 
#     #                     t1 = tf, 
#     #                     dt0 = dt,
#     #                     saveat= dfx.SaveAt(ts=timeSpan),
#     #                     y0 = initState, 
#     #                     args = (noForce))

#     # # Plots the Euler Angle Rates
#     # rotVel = xs.ys[:,9:12]
#     # orientation = xs.ys[:,3:6]
#     # omega = jax.vmap(lambda rot, orientation: bodyRate2EulerRate(orientation) @ rot)(rotVel, orientation)
    
#     # plt.plot(timeSpan, omega[:,0], label="thetaDot")
#     # plt.plot(timeSpan, omega[:,1], label="phiDot")
#     # plt.plot(timeSpan, omega[:,2], label="psiDOt")
#     # plt.title("Euler Angle Rates")
#     # plt.xlabel("Time (s)")
#     # plt.ylabel("Euler Rates (rad/s)")
#     # plt.grid()
#     # plt.legend()
#     # plt.show()

# Constrained rigid body dynamics
# Ref: Physically Based Modeling: Principles and Practice / Constrained Dynamics (Andrew Witkin)
class ConstrainedRigidBodySS(RigidBodySS):

    def constrains(self, t, generalizedCooordinates):
        linearCoordinates = generalizedCooordinates[0:3]
        angularCoordinates= generalizedCooordinates[3:6]

        linearConstraint  = jnp.dot(linearCoordinates, linearCoordinates) - 1

        return jnp.concat([jnp.array([linearConstraint])])
    
    def constrainAccelerations(self, t, state, accelerations):
        '''
        Computes forces due to the geometric constrains imposed
        '''
        generalizedCooordinates = state[0: 6]
        generalizedVelocities   = state[6:12]
    
        # Jacobian of the constrains
        dCdx    = jax.jacobian(self.constrains, argnums=1)(t, generalizedCooordinates)
        dCDotdx = jax.jacobian(jax.jacfwd(self.constrains, argnums=0), argnums=1)(t, generalizedCooordinates)
        
        A = jnp.linalg.inv(dCdx @ dCdx.T)

        b = -dCDotdx @ generalizedVelocities - dCdx @  accelerations

        return accelerations + dCdx.T @ A @ b

# Tests implementation of constrained simulation
def ConstrainedSimulation():
    body = ConstrainedRigidBodySS(mass = 1.0,
                                  inertia= jnp.array([[1000.0, 0.0, 0.0],[0.0, 100.0, 0.0], [0.0, 0.0, 10.0]]))
    
    initPosition   = jnp.array([  0.0,  0.0, 0.0])
    initOrienttion = jnp.array([  0.0,  0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
    initAngVelocity= jnp.array([  0.0,  0.0, 0.0])
    initState = jnp.concat([initPosition, initOrienttion, initLinVelocity, initAngVelocity])

    def noForce(t, state):
        generalizedCooordinates = state[0: 6]
        generalizedVelocities   = state[6:12]
        # return -generalizedVelocities
        return jnp.zeros_like(generalizedCooordinates)
    
    
    dt = 0.01
    t0 = 0.0
    tf = 10.0
    timeSpan = jnp.arange(t0, tf,dt)

    xs = dfx.diffeqsolve(dfx.ODETerm(body), 
                        solver = dfx.Dopri5(), 
                        stepsize_controller = dfx.ConstantStepSize(),#dfx.PIDController(atol=10**(-6), rtol=10**(-6)), 
                        t0 = t0, 
                        t1 = tf, 
                        dt0 = dt,
                        saveat= dfx.SaveAt(ts=timeSpan),
                        y0 = initState, 
                        args = (noForce),
                        max_steps=100_000)
    

    print(xs.ys)
    

    plt.plot(timeSpan, xs.ys[:,0], label="x")
    plt.plot(timeSpan, xs.ys[:,1], label="y")
    plt.plot(timeSpan, xs.ys[:,2], label="z")
    plt.title("Euler Angle Rates")
    plt.xlabel("Time (s)")
    plt.ylabel("Euler Rates (rad/s)")
    plt.grid()
    plt.legend()
    plt.show()


    # Plots the Euler Angle Rates
    rotVel = xs.ys[:,9:12]
    orientation = xs.ys[:,3:6]
    omega = jax.vmap(lambda rot, orientation: bodyRate2EulerRate(orientation) @ rot)(rotVel, orientation)
    
    # plt.plot(timeSpan, omega[:,0], label="thetaDot")
    # plt.plot(timeSpan, omega[:,1], label="phiDot")
    # plt.plot(timeSpan, omega[:,2], label="psiDOt")
    # plt.title("Euler Angle Rates")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Euler Rates (rad/s)")
    # plt.grid()
    # plt.legend()
    # plt.show()

# ConstrainedSimulation()