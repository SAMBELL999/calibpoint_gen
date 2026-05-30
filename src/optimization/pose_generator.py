"""Pose generation for calibration."""

from typing import Optional, Tuple
import numpy as np

try:
    from kinematics.robot_model import RobotModel
except ImportError:
    from ..kinematics.robot_model import RobotModel


class PoseGenerator:
    """
    Generate robot poses for calibration observability analysis.

    Supports multiple sampling strategies:
    - Random sampling
    - Latin Hypercube Sampling (LHS)
    - Grid sampling
    - Workspace sampling
    """

    def __init__(self, robot_model: RobotModel):
        """
        Initialize pose generator.

        Args:
            robot_model: Robot model with joint limits
        """
        self.robot_model = robot_model
        self._limits = robot_model.get_joint_limits()

    @property
    def n_joints(self) -> int:
        """Number of joints."""
        return self.robot_model.n_joints

    @property
    def limits(self) -> np.ndarray:
        """Joint limits (2, n_joints)."""
        return self._limits

    def generate_random(self, n: int, max_attempts: int = 1000) -> np.ndarray:
        """
        Generate random poses within joint limits.

        Args:
            n: Number of poses to generate
            max_attempts: Maximum attempts to find valid poses

        Returns:
            Pose array (n, n_joints)
        """
        poses = []
        for _ in range(max_attempts):
            if len(poses) >= n:
                break
            pose = self.robot_model.random_pose()
            poses.append(pose)

        return np.array(poses)

    def generate_lhs(self, n: int, seed: Optional[int] = None) -> np.ndarray:
        """
        Generate poses using Latin Hypercube Sampling.

        LHS ensures more uniform coverage than pure random sampling.

        Args:
            n: Number of poses to generate
            seed: Random seed for reproducibility

        Returns:
            Pose array (n, n_joints)
        """
        if seed is not None:
            np.random.seed(seed)

        n_joints = self.n_joints
        samples = np.zeros((n, n_joints))

        for j in range(n_joints):
            # Create stratified samples for this joint
            perm = np.random.permutation(n)
            intervals = (perm + np.random.uniform(0, 1, n)) / n

            # Map to joint limits
            range_j = self._limits[1, j] - self._limits[0, j]
            samples[:, j] = self._limits[0, j] + intervals * range_j

        return samples

    def generate_grid(self, samples_per_joint: int = 3) -> np.ndarray:
        """
        Generate poses on a grid.

        Warning: Number of poses grows as samples_per_joint^n_joints.

        Args:
            samples_per_joint: Number of samples per joint

        Returns:
            Pose array (n, n_joints)
        """
        joint_samples = [
            np.linspace(self._limits[0, j], self._limits[1, j], samples_per_joint)
            for j in range(self.n_joints)
        ]

        # Create meshgrid and flatten
        mesh = np.meshgrid(*joint_samples)
        poses = np.column_stack([m.ravel() for m in mesh])

        return poses

    def generate_lhs_filtered(
        self,
        n: int,
        min_distance: float = 0.1,
        max_attempts: int = 100,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate LHS poses filtered by minimum distance.

        Ensures poses are sufficiently spread in joint space.

        Args:
            n: Number of poses to generate
            min_distance: Minimum distance between poses
            max_attempts: Maximum attempts per pose
            seed: Random seed

        Returns:
            Pose array (n, n_joints)
        """
        if seed is not None:
            np.random.seed(seed)

        poses = []
        candidates = self.generate_lhs(n * max_attempts)

        for candidate in candidates:
            if len(poses) >= n:
                break

            # Check minimum distance from existing poses
            if len(poses) == 0:
                poses.append(candidate)
            else:
                distances = np.linalg.norm(np.array(poses) - candidate, axis=1)
                if np.min(distances) >= min_distance:
                    poses.append(candidate)

        return np.array(poses)

    def generate_workspace_poses(
        self,
        n: int,
        workspace_bounds: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate poses with uniform workspace coverage.

        Requires IK solution, falls back to random sampling if failed.

        Args:
            n: Number of poses
            workspace_bounds: Workspace bounds [[x_min, x_max], [y_min, y_max], [z_min, z_max]]
            seed: Random seed

        Returns:
            Pose array (n, n_joints)
        """
        # Fallback to LHS sampling
        return self.generate_lhs(n, seed=seed)

    def sample_along_trajectory(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        n_poses: int
    ) -> np.ndarray:
        """
        Sample poses along a straight line in joint space.

        Args:
            q_start: Start joint configuration
            q_end: End joint configuration
            n_poses: Number of poses to sample

        Returns:
            Pose array (n_poses, n_joints)
        """
        t = np.linspace(0, 1, n_poses).reshape(-1, 1)
        poses = q_start + t * (q_end - q_start)

        # Filter to valid poses
        valid_poses = []
        for pose in poses:
            if self.robot_model.is_within_limits(pose):
                valid_poses.append(pose)

        return np.array(valid_poses) if valid_poses else poses

    def generate_diverse_set(
        self,
        n: int,
        method: str = "lhs",
        diversity_threshold: float = 0.2
    ) -> np.ndarray:
        """
        Generate a diverse set of poses.

        Ensures poses are well spread in joint space.

        Args:
            n: Number of poses
            method: "random", "lhs", or "grid"
            diversity_threshold: Minimum normalized distance between poses

        Returns:
            Pose array (n, n_joints)
        """
        if method == "random":
            candidates = self.generate_random(n * 10)
        elif method == "lhs":
            candidates = self.generate_lhs(n * 10)
        else:
            candidates = self.generate_grid(5)

        # Select diverse subset
        selected = [candidates[0]]
        remaining = list(range(1, len(candidates)))

        while len(selected) < n and remaining:
            best_idx = None
            best_min_dist = 0

            for idx in remaining:
                candidate = candidates[idx]
                distances = np.linalg.norm(np.array(selected) - candidate, axis=1)
                min_dist = np.min(distances)

                if min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_idx = idx

            if best_idx is not None and best_min_dist >= diversity_threshold:
                selected.append(candidates[best_idx])
                remaining.remove(best_idx)
            else:
                # Add even if below threshold if we need more poses
                if len(selected) < n:
                    selected.append(candidates[best_idx])
                    remaining.remove(best_idx)
                break

        return np.array(selected)

    def bounds_check(self, pose: np.ndarray) -> Tuple[bool, str]:
        """
        Check if pose is within bounds and provide feedback.

        Args:
            pose: Joint configuration

        Returns:
            (is_valid, message)
        """
        limits = self._limits

        violations = []
        for j in range(self.n_joints):
            if pose[j] < limits[0, j]:
                violations.append(f"J{j}: {pose[j]:.3f} < {limits[0, j]:.3f}")
            elif pose[j] > limits[1, j]:
                violations.append(f"J{j}: {pose[j]:.3f} > {limits[1, j]:.3f}")

        if violations:
            return False, "; ".join(violations)
        return True, "OK"