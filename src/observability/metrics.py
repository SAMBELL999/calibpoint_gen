"""Observability metrics computation."""

from typing import Tuple, Dict
import numpy as np

try:
    from observability.observability_matrix import ObservabilityMatrixBuilder
except ImportError:
    from .observability_matrix import ObservabilityMatrixBuilder


class ObservabilityMetrics:
    """
    Compute various observability metrics for calibration poses.

    Main metrics:
    - Condition number: cond(O) = σ_max / σ_min
    - Minimum singular value: σ_min(O)
    - Observability index: OI = det(O^T O)^(1/2n)
    """

    def __init__(self, obs_builder: ObservabilityMatrixBuilder):
        """
        Initialize metrics calculator.

        Args:
            obs_builder: Observability matrix builder
        """
        self.obs_builder = obs_builder
        self._svd_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def compute_svd(self, O: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute SVD decomposition.

        Args:
            O: Observability matrix

        Returns:
            (U, singular_values, Vt)
        """
        return np.linalg.svd(O, full_matrices=False)

    def condition_number(self, O: np.ndarray) -> float:
        """
        Compute condition number.

        cond(O) = σ_max / σ_min

        Lower is better. Typically want cond < 100.

        Args:
            O: Observability matrix

        Returns:
            Condition number
        """
        s = np.linalg.svd(O, compute_uv=False)
        s_nonzero = s[s > 1e-10]
        if len(s_nonzero) == 0:
            return np.inf
        return float(np.max(s_nonzero) / np.min(s_nonzero))

    def min_singular_value(self, O: np.ndarray) -> float:
        """
        Compute minimum singular value.

        σ_min(O)

        Higher is better. Reflects the weakest observable direction.

        Args:
            O: Observability matrix

        Returns:
            Minimum singular value
        """
        s = np.linalg.svd(O, compute_uv=False)
        s_nonzero = s[s > 1e-10]
        if len(s_nonzero) == 0:
            return 0.0
        return float(np.min(s_nonzero))

    def max_singular_value(self, O: np.ndarray) -> float:
        """
        Compute maximum singular value.

        σ_max(O)

        Args:
            O: Observability matrix

        Returns:
            Maximum singular value
        """
        s = np.linalg.svd(O, compute_uv=False)
        return float(np.max(s))

    def observability_index(self, O: np.ndarray) -> float:
        """
        Compute Kahan's Observability Index (OI).

        OI = [det(O^T O)]^(1/2n)

        Higher is better.综合考虑所有奇异值。

        Args:
            O: Observability matrix

        Returns:
            Observability index
        """
        n = O.shape[1]
        try:
            M = O @ O.T
            det_M = np.linalg.det(M)
            if det_M <= 0:
                return 0.0
            return float(np.power(det_M, 1.0 / (2 * n)))
        except np.linalg.LinAlgError:
            return 0.0

    def fime_determinant(self, O: np.ndarray) -> float:
        """
        Compute Fisher Information Matrix determinant.

        det(FIM) where FIM = O^T O

        Used in optimal experiment design (D-optimal).

        Args:
            O: Observability matrix

        Returns:
            FIM determinant
        """
        try:
            return float(np.linalg.det(O @ O.T))
        except np.linalg.LinAlgError:
            return 0.0

    def trace_inverse(self, O: np.ndarray) -> float:
        """
        Compute trace(FIM^(-1)).

        A-optimal criterion: minimize parameter estimation variance.

        Args:
            O: Observability matrix

        Returns:
            Trace of inverse FIM
        """
        try:
            M = O @ O.T
            M_inv = np.linalg.inv(M)
            return float(np.trace(M_inv))
        except np.linalg.LinAlgError:
            return np.inf

    def singular_values(self, O: np.ndarray) -> np.ndarray:
        """
        Get all singular values.

        Args:
            O: Observability matrix

        Returns:
            Array of singular values (descending order)
        """
        return np.linalg.svd(O, compute_uv=False)

    def effective_rank(self, O: np.ndarray, threshold: float = 1e-6) -> int:
        """
        Compute effective rank (number of significant singular values).

        Args:
            O: Observability matrix
            threshold: Threshold relative to max singular value

        Returns:
            Number of significant singular values
        """
        s = self.singular_values(O)
        max_s = np.max(s)
        return int(np.sum(s > threshold * max_s))

    def compute_all(self, O: np.ndarray) -> Dict[str, float]:
        """
        Compute all metrics.

        Args:
            O: Observability matrix

        Returns:
            Dictionary of metric name -> value
        """
        return {
            'condition_number': self.condition_number(O),
            'min_singular_value': self.min_singular_value(O),
            'max_singular_value': self.max_singular_value(O),
            'observability_index': self.observability_index(O),
            'fime_determinant': self.fime_determinant(O),
            'trace_inverse': self.trace_inverse(O),
            'effective_rank': float(self.effective_rank(O)),
        }

    def rank_metrics(self, pose_sets: list) -> list:
        """
        Rank multiple pose sets by observability (best first).

        Uses condition number as ranking criterion.

        Args:
            pose_sets: List of pose sets (each n_poses, n_joints)

        Returns:
            Indices of pose sets sorted by quality (best first)
        """
        scores = []
        for pose_set in pose_sets:
            O = self.obs_builder.build_matrix(pose_set, measurement_type="position")
            cond = self.condition_number(O)
            scores.append((cond, 1.0 / (1.0 + cond)))  # Lower cond is better

        # Sort by score (higher is better)
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i][1], reverse=True)
        return sorted_indices