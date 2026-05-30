"""Main observability analyzer integrating all components."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict
import numpy as np

try:
    from kinematics.robot_model import RobotModel
    from observability.observability_matrix import ObservabilityMatrixBuilder
    from observability.metrics import ObservabilityMetrics
    from observability.unobservable import UnobservableAnalyzer
except ImportError:
    from ..kinematics.robot_model import RobotModel
    from .observability_matrix import ObservabilityMatrixBuilder
    from .metrics import ObservabilityMetrics
    from .unobservable import UnobservableAnalyzer


@dataclass
class ObservabilityResult:
    """
    Container for observability analysis results.
    """
    pose_set: np.ndarray
    n_poses: int
    condition_number: float
    min_singular_value: float
    max_singular_value: float
    observability_index: float
    singular_values: np.ndarray
    unobservable_dirs: Optional[np.ndarray] = None
    fully_observable: bool = True
    correlation_matrix: Optional[np.ndarray] = None
    metrics: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Generate summary string."""
        obs_status = "Fully Observable" if self.fully_observable else "Partially Unobservable"
        return (
            f"Observability Analysis:\n"
            f"  Poses: {self.n_poses}\n"
            f"  Condition Number: {self.condition_number:.2f}\n"
            f"  Min Singular Value: {self.min_singular_value:.4f}\n"
            f"  Observability Index: {self.observability_index:.6f}\n"
            f"  Status: {obs_status}"
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'n_poses': self.n_poses,
            'condition_number': self.condition_number,
            'min_singular_value': self.min_singular_value,
            'max_singular_value': self.max_singular_value,
            'observability_index': self.observability_index,
            'fully_observable': self.fully_observable,
            'n_unobservable_dirs': len(self.unobservable_dirs) if self.unobservable_dirs is not None else 0,
        }


class ObservabilityAnalyzer:
    """
    Main observability analyzer for robot calibration.

    Integrates observability matrix building, metrics computation,
    and unobservable direction analysis.
    """

    def __init__(self, robot_model: RobotModel):
        """
        Initialize analyzer.

        Args:
            robot_model: Robot model for FK and Jacobian computation
        """
        self.robot_model = robot_model
        self.obs_builder = ObservabilityMatrixBuilder(robot_model)
        self.metrics = ObservabilityMetrics(self.obs_builder)
        self.unobservable = UnobservableAnalyzer(self.obs_builder)

    def analyze(
        self,
        pose_set: np.ndarray,
        measurement_type: str = "position",
        include_unobservable: bool = True
    ) -> ObservabilityResult:
        """
        Perform complete observability analysis.

        Args:
            pose_set: Pose set (n_poses, n_joints)
            measurement_type: "position" or "full"
            include_unobservable: Whether to analyze unobservable directions

        Returns:
            ObservabilityResult with all metrics
        """
        # Build observability matrix
        O = self.obs_builder.build_matrix(pose_set, measurement_type)

        # Compute metrics
        s = self.metrics.singular_values(O)
        cond = self.metrics.condition_number(O)
        min_sv = self.metrics.min_singular_value(O)
        max_sv = self.metrics.max_singular_value(O)
        oi = self.metrics.observability_index(O)
        all_metrics = self.metrics.compute_all(O)

        # Analyze unobservable directions
        unobservable_dirs = None
        fully_observable = True
        correlation_matrix = None

        if include_unobservable:
            unobservable_dirs = self.unobservable.get_unobservable_directions(O)
            fully_observable = self.unobservable.is_fully_observable(O)
            correlation_matrix = self.unobservable.parameter_correlation_matrix(O)

        return ObservabilityResult(
            pose_set=pose_set,
            n_poses=len(pose_set),
            condition_number=cond,
            min_singular_value=min_sv,
            max_singular_value=max_sv,
            observability_index=oi,
            singular_values=s,
            unobservable_dirs=unobservable_dirs,
            fully_observable=fully_observable,
            correlation_matrix=correlation_matrix,
            metrics=all_metrics
        )

    def quick_check(self, pose: np.ndarray) -> float:
        """
        Quick observability check for single pose.

        Returns condition number.

        Args:
            pose: Single joint configuration (n_joints,)

        Returns:
            Condition number
        """
        O = self.obs_builder.build_matrix(pose.reshape(1, -1), measurement_type="position")
        return self.metrics.condition_number(O)

    def rank_poses(
        self,
        pose_sets: List[np.ndarray],
        metric: str = "condition_number"
    ) -> List[int]:
        """
        Rank pose sets by observability.

        Args:
            pose_sets: List of pose sets
            metric: Metric to use for ranking

        Returns:
            Indices sorted by observability quality (best first)
        """
        if metric == "condition_number":
            # Lower condition number is better
            scores = []
            for ps in pose_sets:
                result = self.analyze(ps, include_unobservable=False)
                scores.append((result.condition_number, -1.0 / (1.0 + result.condition_number)))
            return sorted(range(len(scores)), key=lambda i: scores[i][1], reverse=True)

        elif metric == "min_singular_value":
            # Higher min singular value is better
            scores = []
            for ps in pose_sets:
                result = self.analyze(ps, include_unobservable=False)
                scores.append((result.min_singular_value, result.min_singular_value))
            return sorted(range(len(scores)), key=lambda i: scores[i][1], reverse=True)

        elif metric == "observability_index":
            # Higher observability index is better
            scores = []
            for ps in pose_sets:
                result = self.analyze(ps, include_unobservable=False)
                scores.append((result.observability_index, result.observability_index))
            return sorted(range(len(scores)), key=lambda i: scores[i][1], reverse=True)

        else:
            raise ValueError(f"Unknown metric: {metric}")

    def compare_poses(
        self,
        pose1: np.ndarray,
        pose2: np.ndarray
    ) -> Dict[str, tuple]:
        """
        Compare observability of two poses.

        Args:
            pose1: First joint configuration
            pose2: Second joint configuration

        Returns:
            Dictionary with metric comparisons
        """
        result1 = self.analyze(pose1.reshape(1, -1), include_unobservable=False)
        result2 = self.analyze(pose2.reshape(1, -1), include_unobservable=False)

        return {
            'condition_number': (result1.condition_number, result2.condition_number),
            'min_singular_value': (result1.min_singular_value, result2.min_singular_value),
            'observability_index': (result1.observability_index, result2.observability_index),
        }

    def plot_metrics(
        self,
        pose_sets: List[np.ndarray],
        labels: Optional[List[str]] = None
    ):
        """
        Plot observability metrics comparison.

        Args:
            pose_sets: List of pose sets
            labels: Optional labels for each set
        """
        try:
            import matplotlib.pyplot as plt

            n_sets = len(pose_sets)
            if labels is None:
                labels = [f"Set {i+1}" for i in range(n_sets)]

            # Compute metrics for each set
            results = [self.analyze(ps, include_unobservable=False) for ps in pose_sets]

            # Create comparison plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # Condition number
            cond_values = [r.condition_number for r in results]
            axes[0].bar(range(n_sets), cond_values)
            axes[0].set_ylabel('Condition Number')
            axes[0].set_title('Condition Number (lower is better)')
            axes[0].set_xticks(range(n_sets))
            axes[0].set_xticklabels(labels, rotation=45)

            # Min singular value
            msv_values = [r.min_singular_value for r in results]
            axes[1].bar(range(n_sets), msv_values)
            axes[1].set_ylabel('Min Singular Value')
            axes[1].set_title('Min Singular Value (higher is better)')
            axes[1].set_xticks(range(n_sets))
            axes[1].set_xticklabels(labels, rotation=45)

            # Observability index
            oi_values = [r.observability_index for r in results]
            axes[2].bar(range(n_sets), oi_values)
            axes[2].set_ylabel('Observability Index')
            axes[2].set_title('Observability Index (higher is better)')
            axes[2].set_xticks(range(n_sets))
            axes[2].set_xticklabels(labels, rotation=45)

            plt.tight_layout()
            plt.show()

        except ImportError:
            print("matplotlib not available for plotting")