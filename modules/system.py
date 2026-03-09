import diffrax as dfx   # https://github.com/patrick-kidger/diffrax
import equinox as eqx   # https://github.com/patrick-kidger/equinox
import jax              # https://github.com/jax-ml/jax
import jax.numpy as jnp
from functools import partial
from .utilities import bodyRate2EulerRate, rotationMatrix
from abc import abstractmethod

"""
Defines classes for system definition tasks
- Abstract Lagrangian System;
- Linear Time Invariant System;
- Non Linear Time Invariant System;
- Rigid Body State Space System;
- Harmonic Oscilator;
- Drone (Derived from RigidBodySS)
    TODO: Test if rotationMatrix function is necessery or if can br post processing step;

"""


#
class AbstractLagrangianSystem(eqx.Module):

    def __call__(self, t: float, state: jnp.ndarray, controlInput: jnp.ndarray):

        # Splits the state into components
        generalizedCooordinates, generalizedVelocities = jnp.split(state, 2)

        # Computes resultant forces
        resultantForce = self.dynamics(t, state, controlInput)

        # Compute the linear and angular acelerations
        accelerations  = self.acceleration(t, state, resultantForce)

        # Compute the state rate of change
        dState_dt = jnp.concat([generalizedVelocities, accelerations])

        return dState_dt
    
    @abstractmethod
    def lagrangian(self, t: float, generalizedCooordinates: jnp.ndarray, generalizedVelocities: jnp.ndarray):
        raise NotImplementedError
    
    def acceleration(self, t, state, resultantForces):
        '''
        Calculates aceleration based on lagrangian.
        Ref: Structure and interpretation of classical mechanics Eq. 1.128 (pg. 69)
        '''
        generalizedCooordinates, generalizedVelocities = jnp.split(state, 2)

        d1L  = jax.jacfwd(self.lagrangian, argnums=1)(t, generalizedCooordinates, generalizedVelocities) 
        d2L  = jax.jacfwd(self.lagrangian, argnums=2)
        d0d2L= jax.jacrev(d2L,  argnums=0)(t, generalizedCooordinates, generalizedVelocities)
        d1d2L= jax.jacrev(d2L,  argnums=1)(t, generalizedCooordinates, generalizedVelocities)
        d2d2L= jax.jacrev(d2L,  argnums=2)(t, generalizedCooordinates, generalizedVelocities)

        return jnp.linalg.inv(d2d2L) @ (d1L - d0d2L - d1d2L @ generalizedVelocities + resultantForces)
    
    def dynamics(self, t, state, controlInput):
        generalizedCooordinates, generalizedVelocities = jnp.split(state, 2)
        return jnp.zeros_like(generalizedCooordinates)
    
    def observe(self, t, state):
        return state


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


# (Legacy) Harmonic Oscialtor Model using Lagrangian Mechanics
class __HarmonicOscilator(eqx.Module):
    # Ref: Structure and interpretation of classical mechanics 2.10 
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


# (Legacy) Rigid Body Dynamics using Lagrangian Mechanics in State Space Formulation
class __AxisSymetricTopStateSpace(eqx.Module):
    '''
    Class for modeling a axissymetric top
    Ref: Structure and interpretation of classical mechanics 2.10 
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


# (Legacy) Rigid Body Dynamics using Lagrangian Mechanics in State Space Formulation
class __RigidBodySS(eqx.Module):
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
class __Drone(__RigidBodySS):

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


# Harmonic Oscialtor Model using Lagrangian Mechanics
class HarmonicOscilator(AbstractLagrangianSystem):
    # Ref: Structure and interpretation of classical mechanics 2.10 
    mass: float
    spring: float

    def lagrangian(self, t, generalizedCooordinates, generalizedVelocities):
        K = 0.5 * self.mass  *  (generalizedVelocities.T @ generalizedVelocities)
        T = 0.5 * self.spring * (generalizedCooordinates.T @ generalizedCooordinates) 
        return K - T


# Rigid body implementation
class RigidBody(AbstractLagrangianSystem):
    mass: float
    inertia: jnp.ndarray
    gravity: jnp.ndarray

    def lagrangian(self, t, generalizedCooordinates, generalizedVelocities):
        coordinates, orientation = jnp.split(generalizedCooordinates, 2)
        linearVelocities, angularVelocities = jnp.split(generalizedVelocities, 2)

        K = 0.5 * self.mass * (linearVelocities.T @ linearVelocities) + 0.5 * (angularVelocities.T @ self.inertia @ angularVelocities)
        T = -self.mass * (self.gravity.T @ coordinates)
        return K - T

    def dynamics(self, t, state, controlInput):
        return controlInput(t,state)
    

class AxisSymetricTop(AbstractLagrangianSystem):
    '''
    Class for modeling a axissymetric top
    '''
    def lagrangian(self, t, generalizedCooordinates, generalizedVelocities):
        theta,       phi,    psi = generalizedCooordinates
        thetaDot, phiDot, psiDot = generalizedVelocities
        K = 0.5 * (3.28*10**-4) * (thetaDot**2 + phiDot**2 * jnp.sin(theta)**2) + 0.5 * (6.60*10**-5) * (psiDot + phiDot * jnp.cos(theta))**2
        T = 0.0456 * jnp.cos(theta)
        return K-T

# Derives the drone class from the Abstract Lagrangian Class
class Drone(AbstractLagrangianSystem):

    mass: float
    inertia: jnp.ndarray
    gravity: jnp.ndarray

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

    # Lagrangian definition for a rigid body
    def lagrangian(self, t, generalizedCooordinates, generalizedVelocities):
        coordinates, orientation = jnp.split(generalizedCooordinates, 2)
        linearVelocities, angularVelocities = jnp.split(generalizedVelocities, 2)

        K = 0.5 * self.mass * (linearVelocities.T @ linearVelocities) + 0.5 * (angularVelocities.T @ self.inertia @ angularVelocities)
        T = -self.mass * (self.gravity.T @ coordinates)
        return K - T
        
    # Computes the forces generated by the propelers
    @partial(jax.vmap, in_axes=(None, 0, 0, 0))
    def propelerForces(self, rotorSpeed, speed, diameter):
        '''
        Ref: UIUC Propeler Data Site
        rotorSpeed: rotations per second
        speed: local speed normal to disk
        density: air density
        '''
        J = speed/((jnp.abs(rotorSpeed) + 1e-12)*diameter)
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
        propelerRotationSpeeds = self.motorMixingMatrix @ controlInput.evaluate(t)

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


# Constrained Lagrangian systems
# Ref: Physically Based Modeling: Principles and Practice / Constrained Dynamics (Andrew Witkin)
class ConstrainedLagrangianSystem(AbstractLagrangianSystem):
    '''
    A Lagrangian system with holonomic constraints.

    The constraint forces enforce: C(q) = 0
    Override the constraint() method in subclasses to define constraints.
    '''

    constraintJacobian: callable = eqx.field(static=True, default=None)  # Precomputed Jacobian of constraint
    constraintHessian: callable = eqx.field(static=True, default=None)   # Precomputed Hessian of constraint
    lagrangianHessian: callable = eqx.field(static=True, default=None)   # Precomputed Hessian of Lagrangian w.r.t. velocities

    def constraint(self, q):
        '''Holonomic constraint C(q) = 0. Override in subclasses with constraints.'''
        return jnp.array([])  # Default: no constraints

    def __post_init__(self):
        '''Initialize precomputed derivative functions.'''
        # Precompute Jacobian and Hessian of constraint
        object.__setattr__(self, 'constraintJacobian', jax.jacobian(self.constraint))
        object.__setattr__(self, 'constraintHessian', jax.hessian(self.constraint))

        # Precompute Hessian of Lagrangian w.r.t. velocities (argnums=2)
        object.__setattr__(self, 'lagrangianHessian', jax.hessian(self.lagrangian, argnums=2))

    def constraintForces(self, t, state, externalForces):
        '''
        Computes constraint forces using Lagrange multipliers (Witkin method).
        Ref: Witkin, Constrained Dynamics, Eq. 11

        Args:
            t: time
            state: [generalizedCoordinates | generalizedVelocities]
            externalForces: external generalized forces Q

        Returns:
            constraint forces Q̂
        '''
        generalizedCoordinates, generalizedVelocities = jnp.split(state, 2)

        if self.constraint is None:
            return jnp.zeros_like(generalizedCoordinates)

        # Compute constraint value and Jacobian (using precomputed functions)
        C = self.constraint(generalizedCoordinates)
        J = self.constraintJacobian(generalizedCoordinates)

        # Time derivative of Jacobian: J̇ = (∂²C/∂q²) @ v
        H = self.constraintHessian(generalizedCoordinates)
        Jdot = jnp.einsum('ijk,k->ij', H, generalizedVelocities)

        # Time derivative of constraint: Ċ = J @ v
        Cdot = J @ generalizedVelocities

        # Compute W (inverse of generalized mass matrix from Lagrangian)
        # For a Lagrangian system: W = inv(∂²L/∂v²)
        W_inv = self.lagrangianHessian(t, generalizedCoordinates, generalizedVelocities)
        W = jnp.linalg.inv(W_inv)

        # Feedback parameters for constraint stabilization
        ks, kd = 1_000_000.0, 1_000.0

        # Right-hand side: -J̇q̇ - JWQ - ks*C - kd*Ċ
        rhs = -Jdot @ generalizedVelocities - J @ W @ externalForces - ks * C - kd * Cdot
        matrix = J @ W @ J.T

        # Use direct solve (could use iterative solver for large systems)
        lambda_mult = jnp.linalg.solve(matrix, rhs)

        # Constraint force: Q̂ = J^T λ
        constraintForce = J.T @ lambda_mult

        return constraintForce

    def dynamics(self, t, state, controlInput):
        '''
        Computes total generalized forces: control forces + constraint forces.

        Args:
            t: time
            state: [generalizedCoordinates | generalizedVelocities]
            controlInput: control input (callable or array, can be None)

        Returns:
            total generalized forces
        '''
        generalizedCoordinates, generalizedVelocities = jnp.split(state, 2)

        # Get control forces (if provided)
        if controlInput is not None:
            if callable(controlInput):
                externalForces = controlInput(t, state)
            else:
                externalForces = controlInput
        else:
            externalForces = jnp.zeros_like(generalizedCoordinates)

        # Compute constraint forces
        constraintForces = self.constraintForces(t, state, externalForces)

        # Return total generalized forces
        return externalForces + constraintForces


# Example: Double Pendulum in Cartesian coordinates with constraints
class DoublePendulum(ConstrainedLagrangianSystem):
    '''
    2D double pendulum using Cartesian coordinates with distance constraints.

    Generalized coordinates: q = [x1, y1, x2, y2] (Cartesian positions of masses)
    Constraints:
        C1: x1² + y1² - L1² = 0 (first mass constrained to distance L1 from origin)
        C2: (x2-x1)² + (y2-y1)² - L2² = 0 (second mass constrained to distance L2 from first)

    This demonstrates the ConstrainedLagrangianSystem by enforcing rigid link
    constraints through Lagrange multipliers instead of using minimal coordinates.
    '''

    m1: float = 1.0    # Mass of first pendulum
    m2: float = 1.0    # Mass of second pendulum
    L1: float = 1.0    # Length of first link
    L2: float = 1.0    # Length of second link
    g: float = 9.81    # Gravitational acceleration

    def lagrangian(self, t, q, v):
        '''
        Lagrangian L = K - V
        q = [x1, y1, x2, y2]
        v = [ẋ1, ẏ1, ẋ2, ẏ2]
        '''
        x1, y1, x2, y2 = q
        vx1, vy1, vx2, vy2 = v

        # Kinetic energy
        KE = 0.5 * self.m1 * (vx1**2 + vy1**2) + 0.5 * self.m2 * (vx2**2 + vy2**2)

        # Potential energy (y-axis points upward, gravitational PE = m*g*y)
        PE = self.m1 * self.g * y1 + self.m2 * self.g * y2

        return KE - PE

    def constraint(self, q):
        '''
        Constraint functions C(q) = 0
        Returns vector of constraint violations
        '''
        x1, y1, x2, y2 = q

        # Constraint 1: first mass is at distance L1 from origin
        C1 = x1**2 + y1**2 - self.L1**2

        # Constraint 2: second mass is at distance L2 from first mass
        C2 = (x2 - x1)**2 + (y2 - y1)**2 - self.L2**2

        return jnp.array([C1, C2])
