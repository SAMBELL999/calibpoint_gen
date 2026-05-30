"""Robot model wrapper using roboticstoolbox."""

from typing import Optional, Union, List
import numpy as np

from .dh_config import DHConfig, load_config


class RobotModel:
    """
    Robot kinematics model wrapper.

    Wraps roboticstoolbox for FK/Jacobian computation while providing
    a simplified interface.
    """

    def __init__(self, config: Optional[DHConfig] = None):
        """
        Initialize robot model.

        Args:
            config: Robot DH configuration. If None, uses Puma560.
        """
        import roboticstoolbox as rtb

        if config is None:
            # Use built-in Puma560 as default
            self._robot = rtb.models.Puma560()
            self.config = self._create_dummy_config()
        else:
            self.config = config
            # Try to create robot from config
            # Use built-in model with similar structure
            self._robot = self._create_robot_from_config(config)

        self._n_joints = self._robot.n

    def _create_dummy_config(self) -> DHConfig:
        """Create a dummy config for built-in models."""
        from .dh_config import DHLink, JointLimit
        links = [DHLink(theta=0, d=0, a=0, alpha=0) for _ in range(6)]
        limits = [JointLimit(min=-np.pi, max=np.pi) for _ in range(6)]
        return DHConfig(name="puma560", links=links, joint_limits=limits)

    def _create_robot_from_config(self, config: DHConfig):
        """Create robot from DHConfig using built-in models."""
        import roboticstoolbox as rtb

        # Map common robot types to built-in models
        name_lower = config.name.lower()
        if 'puma' in name_lower:
            return rtb.models.Puma560()
        elif 'lbr' in name_lower or 'iiwa' in name_lower:
            return rtb.models.LBR7()
        elif 'ur' in name_lower:
            if '5' in name_lower:
                return rtb.models.UR5()
            elif '10' in name_lower:
                return rtb.models.UR10()
            return rtb.models.UR3()
        else:
            # Default to Puma560
            return rtb.models.Puma560()

    @property
    def n_joints(self) -> int:
        """Number of joints."""
        return self._n_joints

    @property
    def n_params(self) -> int:
        """Number of calibration parameters (4 per joint)."""
        return self._n_joints * 4

    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Compute forward kinematics.

        Args:
            joint_angles: Joint angles (n_joints,)

        Returns:
            Homogeneous transformation matrix (4, 4)
        """
        return self._robot.fkine(joint_angles).A

    def jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Compute geometric Jacobian (base frame).

        Args:
            joint_angles: Joint angles (n_joints,)

        Returns:
            Geometric Jacobian (6, n_joints)
        """
        return self._robot.jacob0(joint_angles)

    def jacobian_geometric(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Geometric Jacobian (same as jacobian).
        """
        return self.jacobian(joint_angles)

    def jacobian_analytic(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Compute analytic Jacobian (position only).

        Args:
            joint_angles: Joint angles (n_joints,)

        Returns:
            Position Jacobian (3, n_joints)
        """
        J_geom = self.jacobian(joint_angles)
        return J_geom[:3, :]

    def end_effector_position(self, joint_angles: np.ndarray) -> np.ndarray:
        """Get end effector position."""
        T = self.forward_kinematics(joint_angles)
        return T[:3, 3]

    def end_effector_orientation(self, joint_angles: np.ndarray) -> np.ndarray:
        """Get end effector rotation matrix."""
        T = self.forward_kinematics(joint_angles)
        return T[:3, :3]

    def joint_positions(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Get positions of all joint origins.

        Args:
            joint_angles: Joint angles (n_joints,)

        Returns:
            Joint positions (n_joints, 3)
        """
        positions = []
        T = np.eye(4)

        for i in range(self._n_joints):
            if i == 0:
                # Base position
                positions.append(np.array([0, 0, 0]))
            else:
                # Compute intermediate transforms
                q_subset = joint_angles[:i+1]
                T_sub = self._robot.fkine(q_subset).A
                positions.append(T_sub[:3, 3].copy())

        return np.array(positions)

    def is_within_limits(self, joint_angles: np.ndarray) -> bool:
        """Check if joint angles are within limits."""
        qlim = self.get_joint_limits()
        return bool(np.all(joint_angles >= qlim[0, :]) and np.all(joint_angles <= qlim[1, :]))

    def get_joint_limits(self) -> np.ndarray:
        """Get joint limits as (2, n_joints) array."""
        qlim = self._robot.qlim
        if qlim is None:
            return np.array([[-np.pi] * self._n_joints, [np.pi] * self._n_joints])
        return qlim  # Already in (2, n_joints) format

    def random_pose(self) -> np.ndarray:
        """Generate random valid joint configuration."""
        qlim = self.get_joint_limits()
        return np.random.uniform(qlim[0, :], qlim[1, :])

    def plot(self, joint_angles: np.ndarray):
        """
        Plot robot in 3D (requires matplotlib backend).

        Args:
            joint_angles: Joint angles (n_joints,)
        """
        self._robot.plot(joint_angles)

    @staticmethod
    def available_models() -> List[str]:
        """List available built-in robot models."""
        return ['Puma560', 'LBR7', 'UR3', 'UR5', 'UR10']


def create_robot_from_config(config: Union[str, DHConfig]) -> RobotModel:
    """
    Create robot model from config file or DHConfig object.

    Args:
        config: Config file path or DHConfig object

    Returns:
        RobotModel instance
    """
    if isinstance(config, str):
        dh_config = load_config(config)
        return RobotModel(dh_config)
    else:
        return RobotModel(config)


def create_puma_robot() -> RobotModel:
    """Create Puma560 robot model."""
    return RobotModel()