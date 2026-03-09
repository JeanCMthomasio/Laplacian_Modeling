# Study of system dynamics modeling through the Euler-Lagrange method
# By Jean Carlos Matter Thomasio

import diffrax as dfx     # https://github.com/patrick-kidger/diffrax
import equinox as eqx     # https://github.com/patrick-kidger/equinox
import optimistix as optx # https://docs.kidger.site/optimistix/
import jax                # https://github.com/jax-ml/jax
import jax.numpy as jnp

from matplotlib import pyplot as plt
plt.style.use('scientific_bw')

import time
from functools import partial

from os import environ
environ['JAX_PLATFORMS'] = 'cpu'

from modules.visualization import TrajectoryAnalyser 
from modules.utilities import rotationMatrix, bodyRate2EulerRate
from modules.system import AxisSymetricTop, HarmonicOscilator, RigidBody, Drone, DoublePendulum


# Teste harmonic system
def simulateHarmonic():
    positions = jnp.array([1.0,1.0,1.0])
    velocities = jnp.array([0.0,0.0,0.0])
    
    initialState = jnp.concat([positions,  
                               velocities])

    oscilator = HarmonicOscilator(mass=1.0, spring=100.0)

    n_time_points = 1000
    t0 = 0.0
    tf = 1.0
    timeSpan = jnp.linspace(t0, tf, n_time_points)
    dt = (tf-t0)/n_time_points

    startTime = time.time()
    xs = dfx.diffeqsolve(dfx.ODETerm(oscilator), 
                         solver = dfx.Dopri5(), 
                         stepsize_controller = dfx.ConstantStepSize(), 
                         t0 = timeSpan[0], 
                         t1 = timeSpan[-1], 
                         y0 = initialState, 
                         dt0 = dt, 
                         saveat = dfx.SaveAt(ts=timeSpan),
                         args = (jnp.array([0.0,0.0,0.0])))

    print(f"Time for loop execution: {time.time()-startTime}")

    plt.plot(timeSpan, [z for x,y,z,u,v,w in xs.ys])
    plt.plot(timeSpan, [jnp.cos(t*jnp.sqrt(100)) for t in timeSpan])
    plt.show()

# simulateHarmonic()


# Teste axisismetic top
def simulateAxisSymetricTop():
    initialState = jnp.concat([jnp.array([0.1,  0.0, 0.0]),  # Orientation
                               jnp.array([0.0,-15.0,140.0])]) # Angular Velocity

    axisSymetricTop = AxisSymetricTop()

    n_time_points = 1000
    t0 = 0.0
    tf = 2.0
    timeSpan = jnp.linspace(t0, tf, n_time_points)
    dt = (tf-t0)/n_time_points

    # print(axisSymetricTop(t=0.0, state=initialState, controlInput=jnp.array([0.0,0.0,0.0])))
    # return 0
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


def unbalancedPropeler():
    '''
    Evaluates the RigidBodySS class by investigating the intermediate Axis theorem
    '''
    body = RigidBody(mass = 0.104,
                     inertia= jnp.array([[ 4.756,      0.0,   0.389],
                                           [   0.0, 1371.795,      0.0], 
                                           [0.389,      0.0, 1374.817]]),
                     gravity=jnp.array([0.0, 0.0, 0.0]))
    

    rotSpeed = (2*jnp.pi) * 5
    initPosition   = jnp.array([  0.0,  0.0, 0.1])
    initOrienttion = jnp.array([  0.0,  0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
    initAngVelocity= jnp.array([  0.0,  0.0, -rotSpeed])
    initState = jnp.concat([initPosition, initOrienttion, initLinVelocity, initAngVelocity])

    PHASE = jnp.pi
    def harmonicForce(t, state):
        # generalizedCooordinates = state[0: 6]
        # generalizedVelocities   = state[6:12]
        # return -generalizedVelocities
        return jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, -100_000.0*jnp.sin(rotSpeed*t + PHASE)])
    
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
        
    vis = TrajectoryAnalyser(trajectory = [(jnp.block([teste[:,:]])).tolist()], labels= ['x', 'y', 'z', 'u', 'v', 'w'], timeSpan=timeSpan, stl_path='static/propeler.stl', update_interval=dt)

    vis.run()
   
# unbalancedPropeler()


# Tests Drone Class
def droneSimulation():
    '''
    Evaluates the RigidBodySS class by investigating the intermediate Axis theorem
    '''    

    propelerTrustPolarInterpolator  = dfx.LinearInterpolation(ts = jnp.linspace(-0.1,   1, 10), 
                                                              ys = jnp.linspace( 0.0, 0.0, 10))

    propelerTorquePolarInterpolator = dfx.LinearInterpolation(ts = jnp.linspace(-0.1,   1, 10), 
                                                              ys = jnp.linspace( 0.0, 0.0, 10))

    drone = Drone(mass = 1.0,
                  inertia= jnp.array([[10E13, 0.0, 0.0],
                                      [0.0, 10E13, 0.0], 
                                      [0.0, 0.0, 10E13]]),
                  gravity=jnp.array([0.0, 0.0, 10.0]),
                  propelerTrustPolar=propelerTrustPolarInterpolator,
                  propelerTorquePolar=propelerTorquePolarInterpolator)

    initPosition   = jnp.array([  0.0,  0.0, 0.0])
    initOrienttion = jnp.array([  0.0,  0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
    initAngVelocity= jnp.array([  0.0,  0.0, 0.0])
    initState = jnp.concat([initPosition, initOrienttion, initLinVelocity, initAngVelocity])
    
    dt = 0.01
    t0 = 0.0
    tf = 10.0
    timeSpan = jnp.arange(t0, tf,dt)

    inputInterp = dfx.LinearInterpolation( ts=timeSpan, ys=jnp.zeros((len(timeSpan), 4)) + 1.0)
    
    print(inputInterp.evaluate(0))
    print(drone(t=0.0, state= initState, controlInput = inputInterp))


    xs = dfx.diffeqsolve(dfx.ODETerm(drone), 
                        solver = dfx.Dopri5(), 
                        stepsize_controller = dfx.PIDController(atol=10**(-6), rtol=10**(-6)), 
                        t0 = t0, 
                        t1 = tf, 
                        dt0 = dt,
                        saveat= dfx.SaveAt(ts=timeSpan),
                        y0 = initState, 
                        args = (inputInterp))
    

    # teste = xs.ys.at[:,5].set(xs.ys[:,5] % (2*jnp.pi))
        
    vis = TrajectoryAnalyser(trajectory = xs.ys.tolist(), labels= ['x', 'y', 'z', 'u', 'v', 'w'], timeSpan=timeSpan, stl_path='static/propeler.stl', update_interval=dt)

    vis.run()

# droneSimulation()


# Tests implementation of constrained simulation
def ConstrainedSimulation():

    body = DoublePendulum()
    
    initPosition   = jnp.array([  1.0,  0.0, 0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0, 0.0])
    initState = jnp.concat([initPosition, initLinVelocity])
    
    dt = 0.001
    t0 = 0.0
    tf = 1.0
    timeSpan = jnp.arange(t0, tf,dt)


    xs = dfx.diffeqsolve(dfx.ODETerm(body), 
                        solver = dfx.Dopri5(), 
                        stepsize_controller =  dfx.PIDController(atol=10**(-6), rtol=10**(-6)), 
                        t0 = t0, 
                        t1 = tf, 
                        dt0 = dt,
                        saveat= dfx.SaveAt(ts=timeSpan),
                        y0 = initState, 
                        args = (None),
                        max_steps=100_000)

    plt.plot(timeSpan, jnp.sqrt(xs.ys[:,0]**2 + xs.ys[:,1]**2) -1, label = 'error')
    plt.title("Position")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid()
    plt.show()


def AnimateDoublePendulum():
    '''Animate the double pendulum trajectory with matplotlib.'''
    from matplotlib.animation import FuncAnimation

    body = DoublePendulum()

    initPosition   = jnp.array([  1.0,  0.0, 1.0, -1.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 1.0,  0.0])
    initState = jnp.concat([initPosition, initLinVelocity])

    dt = 0.001
    t0 = 0.0
    tf = 10.0
    timeSpan = jnp.arange(t0, tf, dt)

    xs = dfx.diffeqsolve(dfx.ODETerm(body),
                        solver = dfx.Dopri5(),
                        stepsize_controller = dfx.PIDController(atol=10**(-6), rtol=10**(-6)),
                        t0 = t0,
                        t1 = tf,
                        dt0 = dt,
                        saveat = dfx.SaveAt(ts=timeSpan),
                        y0 = initState,
                        args = (None),
                        max_steps=100_000)

    # Extract trajectory
    trajectory = xs.ys  # shape: (timesteps, 4)

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 0.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Double Pendulum Animation')

    # Initialize plot elements
    line, = ax.plot([], [], 'o-', lw=2, markersize=8, color='steelblue', label='Links')
    pivot, = ax.plot([0], [0], 'ko', markersize=10, label='Pivot')
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=10)
    ax.legend(loc='upper right')

    def animate(frame):
        '''Update function for animation.'''
        # Extract only positions (first 4 values: x1, y1, x2, y2)
        x1, y1, x2, y2 = trajectory[frame, :4]

        # Draw links: pivot -> mass1 -> mass2
        line.set_data([0, float(x1), float(x2)], [0, float(y1), float(y2)])

        # Update time display
        time_text.set_text(f'Time: {timeSpan[frame]:.2f}s')

        return (line, time_text)  # Only return updated artists

    # Create animation (skip frames for speed)
    skip = 10  # Show every 10th frame
    frames_to_show = range(0, len(trajectory), skip)
    anim = FuncAnimation(fig, animate, frames=frames_to_show, interval=10, blit=True, repeat=True)

    plt.show()


# ConstrainedSimulation()
AnimateDoublePendulum()