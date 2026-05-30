"""Unobservable direction analysis."""

from typing import Tuple, List, Optional
import numpy as np

try:
    from observability.observability_matrix import ObservabilityMatrixBuilder
except ImportError:
    from .observability_matrix import ObservabilityMatrixBuilder


class UnobservableAnalyzer:
    """
    Analyze unobservable directions in calibration poses.

    Uses SVD to identify null space of the observability matrix,
    which corresponds to parameter combinations that cannot be observed.
    """

    def __init__(self, obs_builder: ObservabilityMatrixBuilder):
        """
        Initialize analyzer.

        Args:
            obs_builder: Observability matrix builder
        """
        self.obs_builder = obs_builder

    def find_null_space(self, O: np.ndarray, threshold: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find the null space of the observability matrix.

        The null space vectors represent parameter combinations
        that are unobservable.

        Args:
            O: Observability matrix
            threshold: Singular value threshold for null space

        Returns:
            (singular_values, null_space_vectors)
        """
        U, s, Vt = np.linalg.svd(O)

        # Find zero singular values
        zero_mask = s < threshold
        null_vectors = Vt[zero_mask] if np.any(zero_mask) else np.zeros((0, Vt.shape[1]))

        return s, null_vectors

    def get_unobservable_directions(self, O: np.ndarray, threshold: float = 1e-6) -> np.ndarray:
        """
        Get unobservable parameter directions.

        Args:
            O: Observability matrix
            threshold: Singular value threshold

        Returns:
            Array of null space vectors (n_null, n_params)
        """
        _, null_vectors = self.find_null_space(O, threshold)
        return null_vectors

    def is_fully_observable(self, O: np.ndarray, threshold: float = 1e-6) -> bool:
        """
        Check if the system is fully observable.

        Args:
            O: Observability matrix
            threshold: Singular value threshold

        Returns:
            True if fully observable (no null space)
        """
        _, null_vectors = self.find_null_space(O, threshold)
        return len(null_vectors) == 0

    def get_unobservable_parameter_groups(
        self,
        O: np.ndarray,
        threshold: float = 1e-6,
        significance_threshold: float = 1e-3
    ) -> List[List[int]]:
        """
        Identify groups of unobservable parameters.

        Parameters with high values in the same null space vector
        cannot be independently estimated.

        Args:
            O: Observability matrix
            threshold: Singular value threshold
            significance_threshold: Threshold for parameter significance

        Returns:
            List of parameter index groups
        """
        null_vectors = self.get_unobservable_directions(O, threshold)

        groups = []
        for vec in null_vectors:
            # Find significant parameters in this null direction
            significant = np.where(np.abs(vec) > significance_threshold)[0].tolist()
            if significant:
                groups.append(significant)

        return groups

    def parameter_correlation_matrix(self, O: np.ndarray) -> np.ndarray:
        """
        Compute parameter correlation matrix.

        High correlation indicates potential observability issues.

        Args:
            O: Observability matrix

        Returns:
            Correlation matrix (n_params, n_params)
        """
        # Compute covariance in parameter space
        M = O @ O.T
        try:
            cov = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return np.zeros((O.shape[1], O.shape[1]))

        # Convert to correlation
        std = np.sqrt(np.diag(cov))
        std[std < 1e-10] = 1e-10  # Avoid division by zero

        corr = np.outer(std, std)
        corr[corr == 0] = 1e-10
        corr = cov / corr

        return corr

    def condition_number_per_direction(
        self,
        O: np.ndarray,
        n_directions: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Analyze condition number contribution by parameter direction.

        Parameters with high condition numbers are poorly observable.

        Args:
            O: Observability matrix
            n_directions: Number of parameter groups to analyze

        Returns:
            List of (param_index, direction_cond) sorted by condition number
        """
        s = np.linalg.svd(O, compute_uv=False)

        if len(s) < n_directions:
            n_directions = len(s)

        # Analyze each parameter direction
        results = []
        for i in range(min(n_directions, O.shape[1])):
            # Compute condition number for parameter i
            if i < len(s) and s[i] > 1e-10:
                cond_i = s[0] / s[i] if s[i] > 0 else np.inf
                results.append((i, cond_i))

        # Sort by condition number (worst first)
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def worst_observable_direction(self, O: np.ndarray) -> Tuple[int, float]:
        """
        Find the parameter direction with worst observability.

        Args:
            O: Observability matrix

        Returns:
            (parameter_index, condition_number)
        """
        s = np.linalg.svd(O, compute_uv=False)
        s_nonzero = s[s > 1e-10]

        if len(s_nonzero) == 0:
            return 0, np.inf

        min_idx = np.argmin(s_nonzero)
        min_sv = s_nonzero[min_idx]
        max_sv = np.max(s_nonzero)

        return min_idx, float(max_sv / min_sv if min_sv > 0 else np.inf)

    def analysis_report(self, O: np.ndarray) -> dict:
        """
        Generate comprehensive unobservability analysis report.

        Args:
            O: Observability matrix

        Returns:
            Dictionary with analysis results
        """
        s, null_vectors = self.find_null_space(O)

        return {
            'n_params': O.shape[1],
            'n_measurements': O.shape[0],
            'n_null_directions': len(null_vectors),
            'singular_values': s,
            'min_singular_value': float(np.min(s[s > 1e-10])) if np.any(s > 1e-10) else 0.0,
            'condition_number': float(s[0] / s[-1]) if s[-1] > 1e-10 else np.inf,
            'null_space_vectors': null_vectors,
            'fully_observable': len(null_vectors) == 0,
        }