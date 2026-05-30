"""3D robot visualization using PyVista."""

from typing import Optional, List, Tuple
import numpy as np

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

try:
    from kinematics.robot_model import RobotModel
except ImportError:
    from ..kinematics.robot_model import RobotModel


class RobotVisualizer:
    """
    3D robot visualization using PyVista.

    Provides visualization of robot poses, joint positions,
    and observability analysis results.
    """

    def __init__(
        self,
        robot_model: Optional[RobotModel] = None,
        link_radius: float = 0.02,
        joint_radius: float = 0.04,
        show_axes: bool = True
    ):
        """
        Initialize visualizer.

        Args:
            robot_model: Robot model (optional, can be set later)
            link_radius: Radius of link cylinders
            joint_radius: Radius of joint spheres
            show_axes: Whether to show coordinate axes
        """
        if not HAS_PYVISTA:
            raise ImportError(
                "pyvista is not installed. Install with: pip install pyvista"
            )

        self.robot_model = robot_model
        self.link_radius = link_radius
        self.joint_radius = joint_radius
        self.show_axes = show_axes
        self.plotter = pv.Plotter()

    def set_robot_model(self, robot_model: RobotModel):
        """Set robot model."""
        self.robot_model = robot_model

    def clear(self):
        """Clear all meshes from the plotter."""
        self.plotter.clear()

    def render_pose(
        self,
        joint_angles: np.ndarray,
        color: str = 'steelblue',
        show_frame: bool = True,
        save_path: Optional[str] = None,
        title: Optional[str] = None
    ) -> pv.Plotter:
        """
        Render a single robot pose.

        Args:
            joint_angles: Joint angles (n_joints,)
            color: Link color
            show_frame: Show end-effector frame
            save_path: Optional path to save screenshot
            title: Window title

        Returns:
            PyVista plotter
        """
        self.clear()

        if self.robot_model is None:
            raise ValueError("Robot model not set")

        # Get joint positions
        joint_positions = self.robot_model.joint_positions(joint_angles)

        # Add base sphere
        base_pos = np.array([0, 0, 0])
        base_sphere = pv.Sphere(radius=0.05, center=base_pos)
        self.plotter.add_mesh(base_sphere, color='gray', smooth_shading=True)

        # Draw links
        for i in range(len(joint_positions) - 1):
            p1, p2 = joint_positions[i], joint_positions[i + 1]
            direction = p2 - p1
            length = np.linalg.norm(direction)

            if length < 1e-10:
                continue

            # Create cylinder for link
            center = (p1 + p2) / 2
            link_cyl = pv.Cylinder(
                center=center,
                direction=direction / length,
                radius=self.link_radius,
                height=length
            )
            self.plotter.add_mesh(link_cyl, color=color, smooth_shading=True)

        # Add joint spheres
        for pos in joint_positions:
            joint_sphere = pv.Sphere(radius=self.joint_radius, center=pos)
            self.plotter.add_mesh(joint_sphere, color='darkred', smooth_shading=True)

        # Add end-effector frame
        if show_frame:
            T = self.robot_model.forward_kinematics(joint_angles)
            self._add_frame(T, scale=0.1)

        # Configure plotter
        if self.show_axes:
            self.plotter.add_axes()

        if title:
            self.plotter.add_title(title)

        self.plotter.set_background('white')

        if save_path:
            self.plotter.screenshot(save_path)

        return self.plotter

    def _add_frame(
        self,
        T: np.ndarray,
        scale: float = 0.1,
        opacity: float = 1.0
    ):
        """Add coordinate frame at transformation."""
        origin = T[:3, 3].reshape(1, 3)
        x_axis = (T[:3, 0] * scale).reshape(1, 3)
        y_axis = (T[:3, 1] * scale).reshape(1, 3)
        z_axis = (T[:3, 2] * scale).reshape(1, 3)

        # X axis (red)
        self.plotter.add_arrows(origin, x_axis, color='red', opacity=opacity)
        # Y axis (green)
        self.plotter.add_arrows(origin, y_axis, color='green', opacity=opacity)
        # Z axis (blue)
        self.plotter.add_arrows(origin, z_axis, color='blue', opacity=opacity)

    def render_poses(
        self,
        pose_sets: List[np.ndarray],
        labels: Optional[List[str]] = None,
        colors: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> pv.Plotter:
        """
        Render multiple pose sets for comparison.

        Args:
            pose_sets: List of pose arrays (each n_poses_i, n_joints)
            labels: Optional labels for each set
            colors: Optional colors for each set
            save_path: Optional path to save screenshot

        Returns:
            PyVista plotter
        """
        self.clear()

        if colors is None:
            colors = ['steelblue', 'darkorange', 'forestgreen', 'darkviolet', 'crimson']

        for idx, poses in enumerate(pose_sets):
            color = colors[idx % len(colors)]

            for pose in poses:
                joint_positions = self.robot_model.joint_positions(pose)

                # Links
                for i in range(len(joint_positions) - 1):
                    p1, p2 = joint_positions[i], joint_positions[i + 1]
                    direction = p2 - p1
                    length = np.linalg.norm(direction)

                    if length < 1e-10:
                        continue

                    center = (p1 + p2) / 2
                    link_cyl = pv.Cylinder(
                        center=center,
                        direction=direction / length,
                        radius=self.link_radius * 0.5,
                        height=length
                    )
                    self.plotter.add_mesh(
                        link_cyl, color=color, opacity=0.5, smooth_shading=True
                    )

                # Joints
                for pos in joint_positions:
                    joint_sphere = pv.Sphere(
                        radius=self.joint_radius * 0.5, center=pos
                    )
                    self.plotter.add_mesh(
                        joint_sphere, color=color, opacity=0.5, smooth_shading=True
                    )

        if self.show_axes:
            self.plotter.add_axes()

        self.plotter.set_background('white')

        if save_path:
            self.plotter.screenshot(save_path)

        return self.plotter

    def render_trajectory(
        self,
        trajectory: np.ndarray,
        color: str = 'cyan',
        show_points: bool = True,
        show_velocity: bool = False,
        save_path: Optional[str] = None
    ) -> pv.Plotter:
        """
        Render robot trajectory.

        Args:
            trajectory: Trajectory (n_steps, n_joints)
            color: Color for trajectory
            show_points: Show intermediate points
            show_velocity: Show velocity arrows
            save_path: Optional save path

        Returns:
            PyVista plotter
        """
        self.clear()

        if len(trajectory) == 0:
            return self.plotter

        # Get end-effector positions along trajectory
        ee_positions = []
        for pose in trajectory:
            pos = self.robot_model.end_effector_position(pose)
            ee_positions.append(pos)

        ee_positions = np.array(ee_positions)

        # Draw trajectory line
        if len(ee_positions) > 1:
            trajectory_line = pv.lines_from_points(ee_positions)
            self.plotter.add_mesh(
                trajectory_line, color=color, line_width=3, opacity=0.7
            )

        # Draw waypoints
        if show_points:
            for i, pos in enumerate(ee_positions):
                sphere = pv.Sphere(radius=0.02, center=pos)
                self.plotter.add_mesh(sphere, color=color, opacity=0.8)

        if self.show_axes:
            self.plotter.add_axes()

        self.plotter.set_background('white')

        if save_path:
            self.plotter.screenshot(save_path)

        return self.plotter

    def show(self, auto_close: bool = True, interactive: bool = True):
        """
        Show the visualization window.

        Args:
            auto_close: Whether to auto-close after display
            interactive: Enable interactive picking
        """
        if interactive:
            self.plotter.enable_terrain_style()
        self.plotter.show(auto_close=auto_close)

    def plot_observability_ellipsoid(
        self,
        singular_values: np.ndarray,
        center: Optional[np.ndarray] = None,
        scale: float = 0.5,
        save_path: Optional[str] = None
    ) -> pv.Plotter:
        """
        Visualize observability ellipsoid.

        Based on SVD of observability matrix.

        Args:
            singular_values: Singular values from SVD
            center: Center position (defaults to origin)
            scale: Scaling factor
            save_path: Optional save path

        Returns:
            PyVista plotter
        """
        self.clear()

        if center is None:
            center = np.array([0, 0, 0])

        # Get first 3 singular values for ellipsoid axes
        sv_nonzero = singular_values[singular_values > 1e-6]
        if len(sv_nonzero) >= 3:
            axes = sv_nonzero[:3] / np.max(sv_nonzero) * scale

            ellipsoid = pv.ParametricEllipsoid(*axes)
            ellipsoid.translate(center)

            self.plotter.add_mesh(
                ellipsoid, color='cyan', opacity=0.3, style='wireframe'
            )

        if self.show_axes:
            self.plotter.add_axes()

        self.plotter.set_background('white')

        if save_path:
            self.plotter.screenshot(save_path)

        return self.plotter