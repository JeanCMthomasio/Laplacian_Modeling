
from nicegui import app, ui
from matplotlib import pyplot as plt
import jax.numpy as jnp


class DroneVisualizer:
    def __init__(self, trajectory, timeSpan, stl_path='static/drone.stl', update_interval=0.05, target_trajectory=None):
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

        self.timeSpan = timeSpan
        self.stl_path = stl_path
        self.update_interval = update_interval
        self.index = 0
        self.target_trajectory = target_trajectory

        # mapping from index to human-readable label
        self.columns = {
            "time" : 12,
            "x" : 0,
            "y" : 1,
            "z" : 2,
            "pitch" : 3,
            "roll" : 4,
            "yaw" : 5,
            "u" : 6,
            "v" : 7,
            "w" : 8,
            "p" : 9,
            "q" : 10,
            "r" : 11,
        }

        colors = ["#016464", "#FF5733", "#2ECC71", "#E67E22", "#9B59B6", "#3498DB"]

        # serve static files
        app.add_static_files('/stl', 'static')

        # GUI Layout
        with ui.row().classes('w-full h-screen gap-0'):
            # 3D scene
            with ui.card().classes('w-3/4 h-full p-0 border-0'): 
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


            with ui.card().classes('w-1/4 h-full p-2 border-0'):
                ui.label("Trajectory Plots").classes("text-lg font-bold")

                # Dropdowns for selecting x and y
                with ui.row():
                    self.x_axis = ui.select(list(self.columns.keys()), value="time", label="X Axis").classes("w-36")
                    self.y_axis = ui.select(list(self.columns.keys()), value="y", label="Y Axis").classes("w-36")
                    # Button to add new plot
                    ui.button("Add Plot", on_click=self._add_plot).classes("mt-2")
                
                # Container for stored plots
                self.plots_container = ui.column()

        # start animation
        ui.timer(self.update_interval, self._update)

    def _add_coordinate_system(self, name: str, length: float = 0.05):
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
                ui.button("✕", on_click=card.delete) \
                    .classes("absolute top-1 right-1 text-xs p-1 min-w-6 h-6 rounded-full")

                # a placeholder to store the latest figure object
                fig_holder = {}

                # SAVE BUTTON
                def save_plot():
                    if 'fig' in fig_holder:
                        fig = fig_holder['fig']
                        fig.savefig("saved_plot.png")
                        ui.notify("Plot saved to saved_plot.png")
                    else:
                        ui.notify("Figure not generated yet")

                ui.button("💾", on_click=save_plot).classes("mb-2")

                # the actual plot
                with ui.pyplot(figsize=(5, 2)) as plt_area:
                    fig = plt.gcf()     
                    ax = fig.gca()

                    for i, trajectory in enumerate(self.trajectories):
                        trajectory = jnp.array(trajectory)
                        if self.target_trajectory is not None:
                            target_trajectory = jnp.array(self.target_trajectory)

                        if x_idx != 12 and y_idx != 12:
                            ax.plot(trajectory[:, x_idx], trajectory[:, y_idx], '-', label=f'Trajectory {i}')
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(target_trajectory[:, x_idx], target_trajectory[:, y_idx], ':', label='Target')

                        elif x_idx == 12 and y_idx != 12:
                            ax.plot(self.timeSpan, trajectory[:, y_idx], '-', label=f'Trajectory {i}')
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(self.timeSpan, target_trajectory[:, y_idx], ':', label='Target')

                        elif x_idx != 12 and y_idx == 12:
                            ax.plot(trajectory[:, x_idx], self.timeSpan, '-', label=f'Trajectory {i}')
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(target_trajectory[:, y_idx], self.timeSpan, ':', label='Target')

                        elif x_idx == 12 and y_idx == 12:
                            ax.plot(self.timeSpan, self.timeSpan, '-', label=f'Trajectory {i}')
                            if i == len(self.trajectories)-1 and self.target_trajectory is not None:
                                ax.plot(self.timeSpan, self.timeSpan, ':', label='Target')

                    ax.set_xlabel(self.x_axis.value)
                    ax.set_ylabel(self.y_axis.value)
                    ax.legend()
                    ax.grid()
                    fig.tight_layout()

                    # store reference to this figure for use by Save button
                    fig_holder['fig'] = fig
    def run(self):
        """Start the UI app loop."""
        ui.run()

