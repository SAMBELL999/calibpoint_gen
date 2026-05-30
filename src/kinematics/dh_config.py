"""DH parameter configuration management."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import yaml


@dataclass
class DHLink:
    """Single DH link parameter."""
    theta: float  # Joint angle offset (rad)
    d: float      # Link offset (m)
    a: float      # Link length (m)
    alpha: float  # Link twist (rad)

    def to_array(self) -> np.ndarray:
        """Convert to array [theta, d, a, alpha]."""
        return np.array([self.theta, self.d, self.a, self.alpha])


@dataclass
class JointLimit:
    """Joint limit specification."""
    min: float
    max: float

    @property
    def range(self) -> float:
        return self.max - self.min

    def contains(self, value: float) -> bool:
        return self.min <= value <= self.max

    def random_sample(self) -> float:
        """Sample a random value within limits."""
        return np.random.uniform(self.min, self.max)


@dataclass
class DHConfig:
    """Complete robot DH configuration."""
    name: str
    links: List[DHLink]
    joint_limits: List[JointLimit]
    base_offset: Optional[np.ndarray] = None
    tool_offset: Optional[np.ndarray] = None

    @property
    def n_joints(self) -> int:
        """Number of joints."""
        return len(self.links)

    @property
    def n_params(self) -> int:
        """Number of calibration parameters (4 per joint)."""
        return self.n_joints * 4

    def get_joint_limits_array(self) -> np.ndarray:
        """Get joint limits as (2, n_joints) array."""
        return np.array([[lim.min for lim in self.joint_limits],
                         [lim.max for lim in self.joint_limits]])

    def is_within_limits(self, joint_angles: np.ndarray) -> bool:
        """Check if joint angles are within limits."""
        limits = self.get_joint_limits_array()
        return bool(np.all(joint_angles >= limits[0]) and np.all(joint_angles <= limits[1]))

    def random_joint_angles(self, n: int = 1) -> np.ndarray:
        """Generate random joint angles within limits."""
        if n == 1:
            return np.array([lim.random_sample() for lim in self.joint_limits])
        return np.array([[lim.random_sample() for lim in self.joint_limits] for _ in range(n)])


def load_config(config_path: str) -> DHConfig:
    """Load robot configuration from YAML file."""
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)

    links = [DHLink(**dh) for dh in data['dh_parameters']]
    joint_limits = [JointLimit(**lim) for lim in data['joint_limits']]

    base_offset = None
    if 'base_offset' in data and data['base_offset']:
        pos = data['base_offset'].get('position', [0, 0, 0])
        rot = data['base_offset'].get('rotation', [0, 0, 0])
        base_offset = np.array(pos + rot)

    tool_offset = None
    if 'tool_offset' in data and data['tool_offset']:
        pos = data['tool_offset'].get('position', [0, 0, 0])
        rot = data['tool_offset'].get('rotation', [0, 0, 0])
        tool_offset = np.array(pos + rot)

    return DHConfig(
        name=data['name'],
        links=links,
        joint_limits=joint_limits,
        base_offset=base_offset,
        tool_offset=tool_offset
    )


def create_puma560_config() -> DHConfig:
    """Create Puma 560 like robot configuration (example)."""
    links = [
        DHLink(theta=0, d=0.672, a=0, alpha=-np.pi/2),
        DHLink(theta=np.pi/2, d=0.233, a=0.432, alpha=0),
        DHLink(theta=0, d=0, a=0.432, alpha=0),
        DHLink(theta=0, d=0.655, a=0, alpha=-np.pi/2),
        DHLink(theta=0, d=0, a=0, alpha=np.pi/2),
        DHLink(theta=0, d=0.127, a=0, alpha=0),
    ]

    joint_limits = [
        JointLimit(min=-np.pi, max=np.pi),
        JointLimit(min=-np.pi/2, max=np.pi/2),
        JointLimit(min=-np.pi/2, max=np.pi/2),
        JointLimit(min=-np.pi, max=np.pi),
        JointLimit(min=-np.pi/2, max=np.pi/2),
        JointLimit(min=-np.pi, max=np.pi),
    ]

    return DHConfig(name="puma560", links=links, joint_limits=joint_limits)