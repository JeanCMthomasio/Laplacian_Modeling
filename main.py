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

from modules.visualization import TrajectoryAnalyser, Keyframe, KeyframeTrajectory
from modules.utilities import bodyRate2EulerRate, computeTrim
from modules.control import LinearQuadraticRegulator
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
    axAngles.plot(timeSpan,     jnp.pi - xs.ys[:,0], label=r'$\pi - \theta$ (nutation)')
    axAngles.plot(timeSpan[1:], phi,                 label=r'$\phi$ (precession)')
    axAngles.set_ylabel('Angle [rad]')
    axAngles.set_ylim(0, 2*jnp.pi)
    axAngles.set_title('Axis-symmetric top: nutation and precession angles')
    axAngles.legend()
    axAngles.grid()

    # The spin rate needs its own axis: different unit and two orders of magnitude larger.
    # Structure and Interpretation of Classical Mechanics, Figure 2.7
    axSpin.plot(timeSpan, xs.ys[:,5], label=r'$\dot{\psi}$ (spin)')
    axSpin.set_xlabel('Time [s]')
    axSpin.set_ylabel('Angular velocity [rad/s]')
    axSpin.set_ylim(0, 200)
    axSpin.set_title('Spin rate')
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
   


# Drone tracking a keyframe trajectory under the linear quadratic regulator
def droneSimulation():
    '''
    Flies the Drone along a reference path built with KeyframeTrajectory, closing
    the loop with the LinearQuadraticRegulator.

    The regulator linearizes the drone about the current state at every solver
    step and integrates the dual Riccati equation forward in time alongside the
    vehicle state, so the solver state is the pair (droneState, riccatiMatrix).

    Shows a matplotlib tracking comparison first; closing it starts the 3D viewer.
    '''
    GRAVITY  = 9.81
    mass     = 1.0    # kg
    armLength= 0.25   # m, motor distance from the centre of mass
    diameter = 0.24   # m, propeller diameter

    # Thrust and torque coefficients falling off with advance ratio J, in the shape
    # the UIUC propeller database reports them. Clipped so a propeller never produces
    # negative thrust once the inflow outruns the blade.
    advanceRatio      = jnp.linspace(-0.1, 1.0, 12)
    thrustCoefficient = jnp.clip(0.1050 - 0.130*advanceRatio, 0.0, None)
    torqueCoefficient = jnp.clip(0.0085 - 0.006*advanceRatio, 0.0, None)

    drone = Drone(mass = mass,
                  inertia = jnp.diag(jnp.array([0.011, 0.011, 0.021])),
                  gravity = jnp.array([0.0, 0.0, -GRAVITY]),
                  propellerThrustPolar = dfx.LinearInterpolation(ts=advanceRatio, ys=thrustCoefficient),
                  propellerTorquePolar = dfx.LinearInterpolation(ts=advanceRatio, ys=torqueCoefficient),
                  motorPositions = jnp.array([[ armLength, 0.0, 0.0],
                                              [ 0.0,  armLength, 0.0],
                                              [-armLength, 0.0, 0.0],
                                              [ 0.0, -armLength, 0.0]]),
                  propellerDiameters = jnp.full((4,), diameter))

    # Hover trim: the command that drives every acceleration to zero at rest.
    hoverState  = jnp.zeros(12)
    trimControl = computeTrim(drone, 0.0, hoverState, jnp.array([70.0, 0.0, 0.0, 0.0]))
    print(f"Hover trim: {trimControl[0]:.1f} rev/s per motor")

    # Reference path: climb to 2 m, fly two sides of a square, return to the start.
    keyframes = [
        Keyframe( 0.0, jnp.array([0.0, 0.0, 0.0]), jnp.zeros(3)),
        Keyframe( 4.0, jnp.array([0.0, 0.0, 2.0]), jnp.zeros(3)),
        Keyframe( 8.0, jnp.array([3.0, 0.0, 2.0]), jnp.zeros(3)),
        Keyframe(12.0, jnp.array([3.0, 3.0, 2.0]), jnp.zeros(3)),
        Keyframe(16.0, jnp.array([0.0, 0.0, 2.0]), jnp.zeros(3)),
    ]

    dt = 0.02
    t0 = 0.0
    tf = 16.0
    timeSpan = jnp.arange(t0, tf, dt)

    # sample() returns [x, y, z, roll, pitch, yaw] followed by their time derivatives,
    # which is exactly the drone's 12 element state.
    reference = KeyframeTrajectory(keyframes).sample(timeSpan)
    referenceInterpolator = dfx.LinearInterpolation(ts=timeSpan, ys=reference)

    # Position is weighted well above attitude: the reference asks for level flight
    # while translating, which is impossible for a quadrotor, so the regulator has to
    # be free to tilt in order to move.
    Q_kc = jnp.diag(jnp.array([300.0, 300.0, 300.0,   # position
                                50.0,  50.0,  50.0,   # orientation
                                 5.0,   5.0,   5.0,   # linear velocity
                                 0.5,   0.5,   0.5])) # angular velocity
    R_kc = jnp.eye(4) * 0.1

    regulator = LinearQuadraticRegulator(drone, Q_kc, R_kc, trimControl)

    # The Riccati matrix starts at zero, so the initial gain is zero and the drone
    # simply holds trim until the forward integration converges on the steady gain.
    initState = jnp.zeros(12)
    initRiccati = jnp.zeros((12, 12))

    startTime = time.time()
    solution = dfx.diffeqsolve(dfx.ODETerm(regulator),
                        solver = dfx.Dopri5(),
                        stepsize_controller = dfx.PIDController(atol=10**(-5), rtol=10**(-5)),
                        t0 = t0,
                        t1 = tf,
                        dt0 = dt,
                        saveat = dfx.SaveAt(ts=timeSpan),
                        y0 = (initState, initRiccati),
                        args = referenceInterpolator,
                        max_steps = 500_000)
    print(f"Time for loop execution: {time.time()-startTime}")

    flown = solution.ys[0]

    trackingError = jnp.linalg.norm(flown[:,:3] - reference[:,:3], axis=1)
    print(f"Tracking error: mean {trackingError.mean():.3f} m, max {trackingError.max():.3f} m")
    print(f"Peak tilt: {jnp.abs(flown[:,3:5]).max():.2f} rad")

    fig, (axPosition, axError) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

    # The scientific_bw style draws everything in black and distinguishes series by
    # linestyle, so the axes are separated by grey level instead: solid is flown,
    # dotted is the reference it is chasing.
    shades = {'x': '0.0', 'y': '0.45', 'z': '0.7'}
    for index, name in enumerate('xyz'):
        axPosition.plot(timeSpan, flown[:,index], '-',  color=shades[name], label=f'{name} flown')
        axPosition.plot(timeSpan, reference[:,index], ':', color=shades[name], label=f'{name} reference')
    axPosition.set_ylabel('Position [m]')
    axPosition.set_title('Keyframe trajectory tracking under LQR')
    axPosition.legend(ncol=3, fontsize=7)
    axPosition.grid()

    axError.plot(timeSpan, trackingError, label='Position error')
    axError.set_xlabel('Time [s]')
    axError.set_ylabel('Error [m]')
    axError.set_title('Distance to reference')
    axError.legend()
    axError.grid()

    fig.tight_layout()
    plt.show()

    vis = TrajectoryAnalyser(trajectory = [flown.tolist()],
                             labels = ['drone'],
                             timeSpan = timeSpan,
                             stl_path = STL_PATH,
                             update_interval = dt,
                             target_trajectory = reference.tolist())

    vis.run()



# Tests implementation of constrained simulation
def constrainedSimulation():

    body = DoublePendulum()
    
    initPosition   = jnp.array([  1.0,  0.0, 0.0, 0.0])
    initLinVelocity= jnp.array([  0.0,  0.0, 0.0,10.0])
    initState = jnp.concat([initPosition, initLinVelocity])
    
    dt = 0.001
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
    axEnergy.plot(timeSpan, energy - energy[0], label='Energy drift')
    axEnergy.set_title('Energy conservation')
    axEnergy.set_xlabel('Time [s]')
    axEnergy.set_ylabel('$E(t) - E(0)$ [J]')
    axEnergy.legend()
    axEnergy.grid()

    # Paths traced by the two masses in the plane
    axPath.plot(x1, y1, label='Mass 1')
    axPath.plot(x2, y2, label='Mass 2')
    axPath.plot([0], [0], 'ko', markersize=6, label='Pivot')
    axPath.set_title('Planar trajectory')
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
    parser = argparse.ArgumentParser(description='Run one of the Euler-Lagrange simulation examples.')
    
    parser.add_argument('simulation',
                        choices=sorted(SIMULATIONS),
                        help='Which example to run.')
    
    args = parser.parse_args()

    SIMULATIONS[args.simulation]()


