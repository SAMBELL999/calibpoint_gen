"""Pose optimization for calibration observability."""

from dataclasses import dataclass, field
from typing import List, Callable, Optional, Tuple
import numpy as np
import logging

try:
    from kinematics.robot_model import RobotModel
    from observability.analyzer import ObservabilityAnalyzer, ObservabilityResult
    from optimization.pose_generator import PoseGenerator
except ImportError:
    from ..kinematics.robot_model import RobotModel
    from ..observability.analyzer import ObservabilityAnalyzer, ObservabilityResult
    from .pose_generator import PoseGenerator


logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    optimal_poses: np.ndarray
    final_objective: float
    objective_history: List[float]
    iterations: int
    method: str
    converged: bool = False

    def summary(self) -> str:
        """Generate summary string."""
        return (
            f"Optimization Result ({self.method}):\n"
            f"  Iterations: {self.iterations}\n"
            f"  Final Objective: {self.final_objective:.4f}\n"
            f"  Converged: {self.converged}\n"
            f"  Poses: {len(self.optimal_poses)}"
        )


class PoseOptimizer:
    """
    Optimize robot poses for calibration observability.

    Supports multiple optimization strategies:
    - Greedy selection
    - Iterative improvement
    - Hybrid approaches
    """

    def __init__(self, robot_model: RobotModel):
        """
        Initialize optimizer.

        Args:
            robot_model: Robot model
        """
        self.robot_model = robot_model
        self.analyzer = ObservabilityAnalyzer(robot_model)
        self.generator = PoseGenerator(robot_model)

    def _objective_condition_number(self, pose_set: np.ndarray) -> float:
        """Condition number objective (minimize)."""
        result = self.analyzer.analyze(pose_set, include_unobservable=False)
        return result.condition_number

    def _objective_neg_msv(self, pose_set: np.ndarray) -> float:
        """Negative min singular value (minimize = maximize MSV)."""
        result = self.analyzer.analyze(pose_set, include_unobservable=False)
        return -result.min_singular_value

    def _objective_neg_oi(self, pose_set: np.ndarray) -> float:
        """Negative observability index (minimize = maximize OI)."""
        result = self.analyzer.analyze(pose_set, include_unobservable=False)
        return -result.observability_index

    def _get_objective(self, objective_type: str) -> Callable[[np.ndarray], float]:
        """Get objective function by type."""
        obj_map = {
            'condition_number': self._objective_condition_number,
            'min_singular_value': self._objective_neg_msv,
            'observability_index': self._objective_neg_oi,
        }
        if objective_type not in obj_map:
            raise ValueError(f"Unknown objective: {objective_type}")
        return obj_map[objective_type]

    def optimize_greedy(
        self,
        n_poses: int,
        n_candidates: int = 100,
        objective_type: str = 'condition_number',
        max_iters: int = 100,
        tolerance: float = 1e-6,
        seed: Optional[int] = None
    ) -> OptimizationResult:
        """
        Greedy pose selection for observability optimization.

        Iteratively adds poses that maximize the objective.

        Args:
            n_poses: Target number of poses
            n_candidates: Number of candidate poses per iteration
            objective_type: "condition_number", "min_singular_value", or "observability_index"
            max_iters: Maximum iterations
            tolerance: Convergence tolerance
            seed: Random seed

        Returns:
            OptimizationResult with optimal poses
        """
        objective = self._get_objective(objective_type)

        if seed is not None:
            np.random.seed(seed)

        # Initialize with empty pose set
        optimal_poses = np.zeros((0, self.robot_model.n_joints))
        history = []

        logger.info(f"Starting greedy optimization for {n_poses} poses")

        for k in range(max_iters):
            if k >= n_poses:
                break

            # Generate candidates
            candidates = self.generator.generate_lhs(n_candidates)

            best_idx = -1
            best_val = float('inf')

            # Find best candidate
            for i, cand in enumerate(candidates):
                test_poses = np.vstack([optimal_poses, cand]) if len(optimal_poses) > 0 else cand.reshape(1, -1)
                val = objective(test_poses)

                if val < best_val:
                    best_val = val
                    best_idx = i

            # Add best pose
            optimal_poses = np.vstack([optimal_poses, candidates[best_idx]]) if len(optimal_poses) > 0 else candidates[best_idx:best_idx+1]
            history.append(best_val)

            logger.info(f"Iter {k+1}/{n_poses}: {objective_type} = {best_val:.4f}")

            # Check convergence
            if k > 0 and abs(history[-1] - history[-2]) < tolerance:
                logger.info("Converged")
                break

        return OptimizationResult(
            optimal_poses=optimal_poses,
            final_objective=history[-1] if history else float('inf'),
            objective_history=history,
            iterations=len(history),
            method='greedy',
            converged=k > 0 and abs(history[-1] - history[-2]) < tolerance if len(history) > 1 else False
        )

    def optimize_iterative(
        self,
        initial_poses: np.ndarray,
        objective_type: str = 'condition_number',
        n_iters: int = 50,
        perturbation_scale: float = 0.1,
        seed: Optional[int] = None
    ) -> OptimizationResult:
        """
        Iterative pose optimization via local search.

        Alternately improves each pose in the set.

        Args:
            initial_poses: Initial pose set (n, n_joints)
            objective_type: Objective function type
            n_iters: Number of iterations
            perturbation_scale: Scale of random perturbations
            seed: Random seed

        Returns:
            OptimizationResult with improved poses
        """
        objective = self._get_objective(objective_type)

        if seed is not None:
            np.random.seed(seed)

        current = initial_poses.copy()
        history = [objective(current)]

        logger.info(f"Starting iterative optimization with {len(initial_poses)} poses")

        for iteration in range(n_iters):
            improved = False

            for i in range(len(current)):
                original = current[i].copy()

                # Random perturbation
                perturbation = np.random.uniform(
                    -perturbation_scale, perturbation_scale,
                    self.robot_model.n_joints
                )
                perturbed = current[i] + perturbation

                # Check bounds
                if not self.robot_model.is_within_limits(perturbed):
                    continue

                # Evaluate
                current[i] = perturbed
                new_val = objective(current)

                if new_val < history[-1]:
                    improved = True
                else:
                    current[i] = original

            history.append(objective(current))
            logger.info(f"Iter {iteration+1}/{n_iters}: {objective_type} = {history[-1]:.4f}")

            if not improved:
                logger.info("No improvement, stopping")
                break

        return OptimizationResult(
            optimal_poses=current,
            final_objective=history[-1],
            objective_history=history,
            iterations=len(history),
            method='iterative',
            converged=not improved
        )

    def optimize_hybrid(
        self,
        n_poses: int,
        n_candidates: int = 100,
        n_refine_iters: int = 20,
        objective_type: str = 'condition_number',
        seed: Optional[int] = None
    ) -> OptimizationResult:
        """
        Hybrid optimization: greedy + iterative refinement.

        Args:
            n_poses: Target number of poses
            n_candidates: Candidates per greedy iteration
            n_refine_iters: Iterations for refinement
            objective_type: Objective function type
            seed: Random seed

        Returns:
            OptimizationResult with optimized poses
        """
        # First: Greedy selection
        logger.info("Phase 1: Greedy selection")
        greedy_result = self.optimize_greedy(
            n_poses, n_candidates, objective_type,
            max_iters=n_poses, seed=seed
        )

        # Second: Iterative refinement
        logger.info("Phase 2: Iterative refinement")
        refine_result = self.optimize_iterative(
            greedy_result.optimal_poses,
            objective_type,
            n_iters=n_refine_iters,
            seed=seed
        )

        # Combine histories
        combined_history = greedy_result.objective_history + refine_result.objective_history

        return OptimizationResult(
            optimal_poses=refine_result.optimal_poses,
            final_objective=refine_result.final_objective,
            objective_history=combined_history,
            iterations=len(combined_history),
            method='hybrid',
            converged=refine_result.converged
        )

    def optimize_multi_objective(
        self,
        n_poses: int,
        n_candidates: int = 100,
        weights: Optional[dict] = None,
        seed: Optional[int] = None
    ) -> OptimizationResult:
        """
        Multi-objective optimization balancing multiple metrics.

        Args:
            n_poses: Target number of poses
            n_candidates: Candidates per iteration
            weights: Dictionary of metric -> weight
            seed: Random seed

        Returns:
            OptimizationResult
        """
        if weights is None:
            weights = {'condition_number': 0.5, 'observability_index': 0.5}

        if seed is not None:
            np.random.seed(seed)

        optimal_poses = np.zeros((0, self.robot_model.n_joints))
        history = []

        for k in range(n_poses):
            candidates = self.generator.generate_lhs(n_candidates)

            best_idx = -1
            best_score = float('inf')

            for i, cand in enumerate(candidates):
                test_poses = np.vstack([optimal_poses, cand]) if len(optimal_poses) > 0 else cand.reshape(1, -1)
                result = self.analyzer.analyze(test_poses, include_unobservable=False)

                # Compute weighted score
                score = 0.0
                if 'condition_number' in weights:
                    score += weights['condition_number'] * result.condition_number
                if 'min_singular_value' in weights:
                    score -= weights['min_singular_value'] * result.min_singular_value
                if 'observability_index' in weights:
                    score -= weights['observability_index'] * result.observability_index

                if score < best_score:
                    best_score = score
                    best_idx = i

            optimal_poses = np.vstack([optimal_poses, candidates[best_idx]]) if len(optimal_poses) > 0 else candidates[best_idx:best_idx+1]
            history.append(best_score)

        result = self.analyzer.analyze(optimal_poses, include_unobservable=False)

        return OptimizationResult(
            optimal_poses=optimal_poses,
            final_objective=result.condition_number,
            objective_history=history,
            iterations=n_poses,
            method='multi_objective',
            converged=True
        )

    def evaluate_poses(
        self,
        pose_set: np.ndarray
    ) -> ObservabilityResult:
        """
        Evaluate a pose set.

        Args:
            pose_set: Pose set to evaluate

        Returns:
            ObservabilityResult
        """
        return self.analyzer.analyze(pose_set)