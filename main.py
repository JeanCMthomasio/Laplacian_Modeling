# Study of system dynamics modeling through the Euler-Lagrange method
# By Jean Carlos Matter Thomasio

# Force CPU execution. This must happen before JAX is imported, otherwise the
# backend may already have been selected.
from os import environ
environ['JAX_PLATFORMS'] = 'cpu'

import argparse
import time
import timeit
from pathlib import Path

import diffrax as dfx     # https://github.com/patrick-kidger/diffrax
import jax                # https://github.com/jax-ml/jax
import jax.numpy as jnp

from matplotlib import pyplot as plt

from modules.visualization import TrajectoryAnalyser
from modules.utilities import bodyRate2EulerRate
from modules.system import AxisSymmetricTop, HarmonicOscillator, RigidBody, Drone, DoublePendulum

# The plot style ships with the repository, so it works from a fresh clone.
plt.style.use(str(Path(__file__).parent / 'styles' / 'scientific_bw.mplstyle'))

STL_PATH = str(Path(__file__).parent / 'static' / 'propeller.stl')


# Harmonic oscillator: compare against the analytic solution
def simulateHarmonic():
    positions = jnp.array([1.0,1.0,1.0])
    velocities = jnp.array([0.0,0.0,0.0])
    
    initialState = jnp.concat([positions,  
                               velocities])

    mass, spring = 1.0, 100.0
    oscillator = HarmonicOscillator(mass=mass, spring=spring)

    jited = jax.jit(oscillator)
    jited(0.0, initialState, jnp.array([0.0,0.0,0.0]))

    def example():
        jited(0.0, initialState, jnp.array([0.0,0.0,0.0]))

    n = 1_000
    t = timeit.timeit(example, number=n)

    print(f'{t/n = }')

    n_time_points = 100
    t0 = 0.0
    tf = 1.0
    timeSpan = jnp.linspace(t0, tf, n_time_points)
    dt = (tf-t0)/n_time_points

    startTime = time.time()
    xs = dfx.diffeqsolve(dfx.ODETerm(oscillator), 
                         solver = dfx.Dopri5(), 
                         stepsize_controller = dfx.ConstantStepSize(), 
                         t0 = timeSpan[0], 
                         t1 = timeSpan[-1], 
                         y0 = initialState, 
                         dt0 = dt, 
                         saveat = dfx.SaveAt(ts=timeSpan),
                         args = (jnp.array([0.0,0.0,0.0])))

    print(f"Time for loop execution: {time.time()-startTime}")

    # The oscillator is undamped and starts at rest, so each axis follows cos(wt)
    naturalFrequency = jnp.sqrt(spring/mass)
    analytic = jnp.cos(naturalFrequency*timeSpan)

    plt.plot(timeSpan, xs.ys[:,2], label='Simulated $z(t)$')
    plt.plot(timeSpan, analytic,   label=r'Analytic $\cos(\omega t)$')
    plt.title(rf'Harmonic oscillator ($\omega$ = {naturalFrequency:.1f} rad/s)')
    plt.xlabel('Time [s]')
    plt.ylabel('Position [m]')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()



# Axis-symmetric top: reproduce SICM figures 2.5 - 2.7
def simulateAxisSymmetricTop():
    initialState = jnp.concat([jnp.array([0.1,  0.0, 0.0]),  # Orientation
                               jnp.array([0.0,-15.0,140.0])]) # Angular Velocity

    axisSymmetricTop = AxisSymmetricTop()

    n_time_points = 1000
    t0 = 0.0
    tf = 2.0
    timeSpan = jnp.linspace(t0, tf, n_time_points)
    dt = (tf-t0)/n_time_points

    startTime = time.time()
    xs = dfx.diffeqsolve(dfx.ODETerm(axisSymmetricTop), 
                         solver = dfx.Dopri5(), 
                         stepsize_controller = dfx.ConstantStepSize(), 
                         t0 = timeSpan[0], 
                         t1 = timeSpan[-1], 
                         y0 = initialState, 
                         dt0 = dt, 
                         saveat = dfx.SaveAt(ts=timeSpan),
                         args = (jnp.array([0.0,0.0,0.0])))
    

    print(f"Time for loop execution: {time.time()-startTime}")

    # Wrap the precession angle into [0, 2pi) and blank the wrap-around jumps
    # so they are not drawn as vertical lines.
    phi = jnp.mod(xs.ys[:,1], 2*jnp.pi)
    mask = jnp.abs(jnp.diff(phi))>5.0
    phi = phi[1:].at[mask].set(jnp.nan)

    fig, (axAngles, axSpin) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))

    # Both angles share an axis; both are in radians on a comparable scale.
    # Structure and Interpretation of Classical Mechanics, Figures 2.5 and 2.6
    axAngles.plot(timeSpan,     jnp.pi - xs.ys[:,0], label=r'$\pi - \theta$ (inclinação)')
    axAngles.plot(timeSpan[1:], phi,                 label=r'$\phi$ (precessão)')
    axAngles.set_ylabel('Ângulo [rad]')
    axAngles.set_ylim(0, 2*jnp.pi)
    axAngles.set_title('Pião simétrico: ângulos de inclinação e precessão')
    axAngles.legend()
    axAngles.grid()

    # The spin rate needs its own axis: different unit and two orders of magnitude larger.
    # Structure and Interpretation of Classical Mechanics, Figure 2.7
    axSpin.plot(timeSpan, xs.ys[:,5], label=r'$\dot{\psi}$ (rotação própria)')
    axSpin.set_xlabel('Tempo [s]')
    axSpin.set_ylabel('Velocidade [rad/s]')
    axSpin.set_ylim(0, 200)
    axSpin.set_title('Velocidade de rotação')
    axSpin.legend()
    axSpin.grid()

    fig.tight_layout()
    plt.show()



def unbalancedPropeller():
    '''
    Evaluates the RigidBody class by reproducing the intermediate axis theorem
    (Dzhanibekov effect) for an unbalanced propeller.
    '''
    body = RigidBody(mass = 0.104,
                     inertia= jnp.array([[ 4.756,      0.0,   0.389],
                                           [   0.0, 1371.795,      0.0], 
                                           [0.389,      0.0, 1374.817]]),
                     gravity=jnp.array([0.0, 0.0, 0.0]))
    

    rotSpeed = (2*jnp.pi) * 5
    initPosition   = jnp.array([  0.0,  0.0, 0.1])
    initOrientation = jnp.array([  0.0,  0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
    initAngVelocity= jnp.array([  0.0,  0.0, -rotSpeed])
    initState = jnp.concat([initPosition, initOrientation, initLinVelocity, initAngVelocity])

    PHASE = jnp.pi
    def harmonicForce(t, state):
        # generalizedCoordinates = state[0: 6]
        # generalizedVelocities   = state[6:12]
        # return -generalizedVelocities
        return jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, -100_000.0*jnp.sin(rotSpeed*t + PHASE)])
    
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
    
    # Convert body angular rates to Euler angle rates
    rotVel = xs.ys[:,9:12]
    orientation = xs.ys[:,3:6]
    eulerRates = jax.vmap(lambda rot, ori: bodyRate2EulerRate(ori) @ rot)(rotVel, orientation)
    print(f"Peak Euler rate: {jnp.abs(eulerRates).max():.3f} rad/s")

    wrapped = xs.ys.at[:,5].set(xs.ys[:,5] % (2*jnp.pi))
        
    vis = TrajectoryAnalyser(trajectory = [wrapped.tolist()], labels = ['propeller'], timeSpan=timeSpan, stl_path=STL_PATH, update_interval=dt)

    vis.run()
   


# Tests Drone Class
def droneSimulation():
    '''
    Evaluates the Drone class under a constant four-motor command.
    '''

    propellerThrustPolarInterpolator  = dfx.LinearInterpolation(ts = jnp.linspace(-0.1,   1, 10), 
                                                              ys = jnp.linspace( 0.0, 0.0, 10))

    propellerTorquePolarInterpolator = dfx.LinearInterpolation(ts = jnp.linspace(-0.1,   1, 10), 
                                                              ys = jnp.linspace( 0.0, 0.0, 10))

    drone = Drone(mass = 1.0,
                  inertia= jnp.array([[10E13, 0.0, 0.0],
                                      [0.0, 10E13, 0.0], 
                                      [0.0, 0.0, 10E13]]),
                  gravity=jnp.array([0.0, 0.0, 10.0]),
                  propellerThrustPolar=propellerThrustPolarInterpolator,
                  propellerTorquePolar=propellerTorquePolarInterpolator)

    initPosition   = jnp.array([  0.0,  0.0, 0.0])
    initOrientation = jnp.array([  0.0,  0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0])
    initAngVelocity= jnp.array([  0.0,  0.0, 0.0])
    initState = jnp.concat([initPosition, initOrientation, initLinVelocity, initAngVelocity])
    
    dt = 0.01
    t0 = 0.0
    tf = 10.0
    timeSpan = jnp.arange(t0, tf,dt)

    inputInterp = dfx.LinearInterpolation( ts=timeSpan, ys=jnp.zeros((len(timeSpan), 4)) + 1.0)

    xs = dfx.diffeqsolve(dfx.ODETerm(drone), 
                        solver = dfx.Dopri5(), 
                        stepsize_controller = dfx.PIDController(atol=10**(-6), rtol=10**(-6)), 
                        t0 = t0, 
                        t1 = tf, 
                        dt0 = dt,
                        saveat= dfx.SaveAt(ts=timeSpan),
                        y0 = initState, 
                        args = (inputInterp))

    vis = TrajectoryAnalyser(trajectory = xs.ys.tolist(), labels = ['drone'], timeSpan=timeSpan, stl_path=STL_PATH, update_interval=dt)

    vis.run()



# Tests implementation of constrained simulation
def constrainedSimulation():

    body = DoublePendulum()
    
    initPosition   = jnp.array([  1.0,  0.0, 0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0,10.0])
    initState = jnp.concat([initPosition, initLinVelocity])
    
    dt = 0.1
    t0 = 0.0
    tf = 5.0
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

    x1, y1, x2, y2 = xs.ys[:,0], xs.ys[:,1], xs.ys[:,2], xs.ys[:,3]
    vx1, vy1, vx2, vy2 = xs.ys[:,4], xs.ys[:,5], xs.ys[:,6], xs.ys[:,7]

    kinetic   = 0.5*body.m1*(vx1**2 + vy1**2) + 0.5*body.m2*(vx2**2 + vy2**2)
    potential = body.g*(body.m1*y1 + body.m2*y2)
    energy    = kinetic + potential

    fig, (axEnergy, axPath) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Total energy should be conserved; the drift measures how much the Baumgarte
    # stabilization terms inject or remove.
    axEnergy.plot(timeSpan, energy - energy[0], label='Deriva de energia')
    axEnergy.set_title('Conservação de energia')
    axEnergy.set_xlabel('Tempo [s]')
    axEnergy.set_ylabel('$E(t) - E(0)$ [J]')
    axEnergy.legend()
    axEnergy.grid()

    # Paths traced by the two masses in the plane
    axPath.plot(x1, y1, label='Massa 1')
    axPath.plot(x2, y2, label='Massa 2')
    axPath.plot([0], [0], 'ko', markersize=6, label='Pivô')
    axPath.set_title('Trajetória no plano')
    axPath.set_xlabel('x [m]')
    axPath.set_ylabel('y [m]')
    axPath.set_aspect('equal')
    axPath.legend()
    axPath.grid()

    fig.tight_layout()
    plt.show()



def animateDoublePendulum():
    '''Animate the double pendulum trajectory with matplotlib.'''
    from matplotlib.animation import FuncAnimation

    body = DoublePendulum()

    initPosition   = jnp.array([  1.0,  0.0, 1.0, -1.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 10.001,  0.0])
    initState = jnp.concat([initPosition, initLinVelocity])

    dt = 0.01
    t0 = 0.0
    tf = 10.0
    timeSpan = jnp.arange(t0, tf, dt)

    #Hotstart body
    _ = body(0.0, initState, None)

    start = time.time()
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

    print(f"Time to solve: {time.time() - start}")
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

    # Create animation (raise skip to drop frames if playback lags)
    skip = 1
    frames_to_show = range(0, len(trajectory), skip)
    anim = FuncAnimation(fig, animate, frames=frames_to_show, interval=dt*skip*1_000, blit=True, repeat=True)

    plt.show()



SIMULATIONS = {
    'harmonic':   simulateHarmonic,
    'top':        simulateAxisSymmetricTop,
    'propeller':  unbalancedPropeller,
    'drone':      droneSimulation,
    'constraint': constrainedSimulation,
    'pendulum':   animateDoublePendulum,
}


if __name__ in {"__main__", "__mp_main__"}:
    parser = argparse.ArgumentParser(
        description='Run one of the Euler-Lagrange simulation examples.')
    parser.add_argument('simulation',
                        choices=sorted(SIMULATIONS),
                        help='Which example to run.')
    args = parser.parse_args()

    SIMULATIONS[args.simulation]()


