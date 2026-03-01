import diffrax as dfx   # https://github.com/patrick-kidger/diffrax
import equinox as eqx   # https://github.com/patrick-kidger/equinox
import jax              # https://github.com/jax-ml/jax
import jax.numpy as jnp
from functools import partial
from utilities import bodyRate2EulerRate, rotationMatrix

"""
Defines classes for system definition tasks
- Linear Time Invariant System;
    TODO: Refactor into abstract class;
- Non Linear Time Invariant System;
    TODO: Refactor into abstract class or evauate if necesary at all;
- Rigid Body State Space System;
    TODO: Refactor abstract class Lapacian System to be derived form;
    TODO: Test if bodyRate2EulerRate function is necessery or if can br post processing step;
- Drone (Derived from RigidBodySS)
    TODO: Test if rotationMatrix function is necessery or if can br post processing step;
"""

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
