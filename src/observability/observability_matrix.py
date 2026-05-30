"""Observability matrix builder for calibration pose analysis."""

from typing import Optional, List
import numpy as np

try:
    from kinematics.robot_model import RobotModel
except ImportError:
    from ..kinematics.robot_model import RobotModel


class ObservabilityMatrixBuilder:
    """
    Builds the observability matrix for robot calibration.

    The observability matrix O describes the sensitivity of measurements
    to calibration parameters. It maps parameter errors to pose errors:

        δP = O × δθ

    where δP is the measurement error vector and δθ is the parameter error.

    For a 6-joint robot, we consider 6 joint parameters (theta offsets).
    The matrix relates joint parameter errors to end-effector pose errors.
    """

    def __init__(self, robot_model: RobotModel):
        """
        Initialize the builder.

        Args:
            robot_model: Robot model for FK and Jacobian computation
        """
        self.robot_model = robot_model
        self._n_joints = robot_model.n_joints
        # For calibration, we use joint space parameters (n_joints)
        self._n_params = robot_model.n_joints

    @property
    def n_params(self) -> int:
        """Number of calibration parameters."""
        return self._n_params

    def build_matrix(
        self,
        pose_set: np.ndarray,
        measurement_type: str = "position",
        measurement_dirs: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Build the observability matrix for a pose set.

        Args:
            pose_set: Pose set (n_poses, n_joints)
            measurement_type: "position" (3) or "full" (6)
            measurement_dirs: Custom measurement directions (n_poses, 3) or None

        Returns:
            Observability matrix (n_meas, n_params)
        """
        n_poses = len(pose_set)

        if measurement_type == "position":
            n_meas_per_pose = 3
            O = np.zeros((n_poses * 3, self._n_params))
        elif measurement_type == "full":
            n_meas_per_pose = 6
            O = np.zeros((n_poses * 6, self._n_params))
        else:
            raise ValueError(f"Unknown measurement_type: {measurement_type}")

        for i, q in enumerate(pose_set):
            J = self.robot_model.jacobian(q)  # (6, n_joints)

            if measurement_type == "position":
                J_pos = J[:3, :]  # Position Jacobian (3, n_joints)

                # For position measurements, use the full position Jacobian
                # Each row corresponds to measuring X, Y, Z
                O[i * 3, :] = J_pos[0, :]  # X measurement sensitivity
                O[i * 3 + 1, :] = J_pos[1, :]  # Y measurement sensitivity
                O[i * 3 + 2, :] = J_pos[2, :]  # Z measurement sensitivity
            else:  # full
                O[i * 6:i * 6 + 6, :] = J

        return O

    def build_position_matrix(
        self,
        pose_set: np.ndarray,
        measurement_dir: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Build position-only observability matrix.

        Args:
            pose_set: Pose set (n_poses, n_joints)
            measurement_dir: Optional single direction (3,)

        Returns:
            Observability matrix (3*n_poses, n_params)
        """
        n_poses = len(pose_set)
        O = np.zeros((n_poses * 3, self._n_params))

        for i, q in enumerate(pose_set):
            J = self.robot_model.jacobian(q)
            J_pos = J[:3, :]  # (3, n_joints)

            if measurement_dir is None:
                # Use X, Y, Z as measurement directions
                O[i * 3, :] = J_pos[0, :]
                O[i * 3 + 1, :] = J_pos[1, :]
                O[i * 3 + 2, :] = J_pos[2, :]
            else:
                # Project onto the measurement direction
                for j in range(3):
                    O[i * 3 + j, :] = measurement_dir[j] * J_pos

        return O

    def build_full_matrix(self, pose_set: np.ndarray) -> np.ndarray:
        """
        Build full pose (position + orientation) observability matrix.

        Args:
            pose_set: Pose set (n_poses, n_joints)

        Returns:
            Observability matrix (6*n_poses, n_params)
        """
        n_poses = len(pose_set)
        O = np.zeros((n_poses * 6, self._n_params))

        for i, q in enumerate(pose_set):
            J = self.robot_model.jacobian(q)  # (6, n_joints)
            O[i * 6:i * 6 + 6, :] = J

        return O

    def build_sparse_matrix(
        self,
        poses: List[np.ndarray],
        measurement_type: str = "position"
    ) -> np.ndarray:
        """
        Build observability matrix from list of poses.

        Args:
            poses: List of joint angle arrays
            measurement_type: "position" or "full"

        Returns:
            Observability matrix
        """
        pose_set = np.array(poses)
        return self.build_matrix(pose_set, measurement_type)

    def sensitivity_analysis(
        self,
        pose: np.ndarray,
        param_indices: Optional[List[int]] = None
    ) -> np.ndarray:
        """
        Compute sensitivity of end-effector to parameter changes.

        Args:
            pose: Single pose (n_joints,)
            param_indices: Parameter indices to analyze (None = all)

        Returns:
            Sensitivity matrix (3 or 6, n_selected_params)
        """
        J = self.robot_model.jacobian(pose)

        if param_indices is None:
            return J[:3 if J.shape[0] == 6 else J.shape[0], :]

        return J[:, param_indices]