import diffrax as dfx  # https://github.com/patrick-kidger/diffrax
from nicegui import app, ui
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from matplotlib import pyplot as plt

# Web UI for animating a body along a trajectory and plotting its states
class TrajectoryAnalyser:
    """
    NiceGUI interface that animates a body along a trajectory and builds 2D plots.

    Parameters
    ----------
    trajectory : list[list[float]] | list[list[list[float]]]
        A single trajectory of poses [[x, y, z, pitch, roll, yaw, ...], ...],
        or a list of such trajectories to overlay.
    timeSpan : jnp.ndarray
        Sample times matching the trajectory rows.
    labels : list[str]
        One legend label per trajectory.
    stl_path : str
        Path to the STL file rendered in the 3D scene.
    update_interval : float
        Time step in seconds for updating the animation.
    target_trajectory : list[list[float]] | None
        Optional reference trajectory drawn for comparison.
    """
    def __init__(self, trajectory, timeSpan, labels, stl_path='static/propeller.stl', update_interval=0.05, target_trajectory=None):
        # Normalize to a list of trajectories: a single trajectory has scalar
        # innermost entries, a list of trajectories has sequences there.
        if np.ndim(trajectory[0][0]) == 0:  # single trajectory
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

                    for i, (trajectory, label) in enumerate(zip(self.trajectories, self.labels)):
                        trajectory = jnp.array(trajectory)
                        if self.target_trajectory is not None:
                            target_trajectory = jnp.array(self.target_trajectory)

                        if x_idx != 12 and y_idx != 12:
                            ax.plot(trajectory[:, x_idx], trajectory[:, y_idx], label=label)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(target_trajectory[:, x_idx], target_trajectory[:, y_idx], ':', label='Objetivo')

                        elif x_idx == 12 and y_idx != 12:
                            ax.plot(self.timeSpan, trajectory[:, y_idx], label=label)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(self.timeSpan, target_trajectory[:, y_idx], ':', label='Objetivo')

                        elif x_idx != 12 and y_idx == 12:
                            ax.plot(trajectory[:, x_idx], self.timeSpan, label=label)
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(target_trajectory[:, y_idx], self.timeSpan, ':', label='Objetivo')

                        elif x_idx == 12 and y_idx == 12:
                            ax.plot(self.timeSpan, self.timeSpan, label=label)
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

# Keyframe to compose trajectory
@dataclass
class Keyframe:
    t: float                   # time [s]
    position: np.ndarray       # shape (3,)
    euler: np.ndarray          # (roll, pitch, yaw) in radians

# Create a trajectory that can be sampled from
class KeyframeTrajectory:
    def __init__(self, keyframes: List[Keyframe]):
        if len(keyframes) < 2:
            raise ValueError("At least 2 keyframes are required")

        self.keyframes = sorted(keyframes, key=lambda k: k.t)

    def __interpolateKeyframe(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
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
        state = jnp.array([self.__interpolateKeyframe(t) for t in timeSpan])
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
    


def _testKeyframeTrajectory():

    kf = [
        Keyframe(0.0, np.array([0, 0, 0]), np.radians([0, 0, 0])),
        Keyframe(2.0, np.array([5, 0, 2]), np.radians([0, 0, 90])),
        Keyframe(4.0, np.array([5, 5, 3]), np.radians([45, 30, 180])),
    ]

    traj = KeyframeTrajectory(kf)

    timeSpan = np.linspace(0, 4, 20)
    print(traj.sample(timeSpan=timeSpan).shape)


def _testTrajectoryAnalyser():
    # generate a circular trajectory
    trajectory = []
    for t in range(500):
        x = jnp.cos(t/20) * 2
        y = jnp.sin(t/20) * 2
        z = 3 + 0.5 * jnp.sin(t/10)
        pitch = 0.3 * jnp.sin(t/25)
        roll  = 0.2 * jnp.sin(t/15)
        yaw   = t / 50
        trajectory.append([float(x), float(y), float(z), float(pitch), float(roll), float(yaw)])

    vis = TrajectoryAnalyser(trajectory,
                             timeSpan=jnp.arange(len(trajectory)) * 0.05,
                             labels=['circular'],
                             stl_path='static/propeller.stl')

    vis.run()
