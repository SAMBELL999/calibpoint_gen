"""Unit tests for observability module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kinematics.robot_model import create_puma_robot
from observability.observability_matrix import ObservabilityMatrixBuilder
from observability.metrics import ObservabilityMetrics
from observability.analyzer import ObservabilityAnalyzer


@pytest.fixture
def robot():
    """Create robot model for testing."""
    return create_puma_robot()


@pytest.fixture
def analyzer(robot):
    """Create observability analyzer."""
    return ObservabilityAnalyzer(robot)


@pytest.fixture
def obs_builder(robot):
    """Create observability matrix builder."""
    return ObservabilityMatrixBuilder(robot)


@pytest.fixture
def metrics(obs_builder):
    """Create metrics calculator."""
    return ObservabilityMetrics(obs_builder)


@pytest.fixture
def single_pose():
    """Create a test pose."""
    return np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.0])


@pytest.fixture
def pose_set():
    """Create a test pose set."""
    return np.array([
        [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
        [0.5, 0.3, 0.4, 0.2, 0.1, 0.0],
        [-0.3, 0.6, 0.3, 0.0, 0.2, 0.1],
        [0.2, 0.4, 0.6, 0.1, 0.0, 0.2],
        [0.1, 0.5, 0.5, 0.1, 0.1, 0.1],
    ])


class TestObservabilityMatrixBuilder:
    """Tests for observability matrix builder."""

    def test_matrix_shape_position(self, obs_builder, single_pose):
        O = obs_builder.build_matrix(single_pose.reshape(1, -1), measurement_type="position")
        assert O.shape[1] == 6  # n_joints
        assert O.shape[0] == 3   # 3 position measurements

    def test_matrix_shape_full(self, obs_builder, single_pose):
        O = obs_builder.build_matrix(single_pose.reshape(1, -1), measurement_type="full")
        assert O.shape[1] == 6
        assert O.shape[0] == 6   # 6 DOF measurements

    def test_matrix_shape_multiple_poses(self, obs_builder, pose_set):
        O = obs_builder.build_matrix(pose_set, measurement_type="position")
        # n_params for calibration is n_joints
        assert O.shape == (15, 6)  # 5 poses * 3 = 15 rows, 6 cols (n_joints)

    def test_build_position_matrix(self, obs_builder, single_pose):
        O = obs_builder.build_position_matrix(single_pose.reshape(1, -1))
        assert O.shape == (3, 6)

    def test_build_full_matrix(self, obs_builder, single_pose):
        O = obs_builder.build_full_matrix(single_pose.reshape(1, -1))
        assert O.shape == (6, 6)


class TestObservabilityMetrics:
    """Tests for observability metrics."""

    def test_condition_number(self, metrics, pose_set):
        O = ObservabilityMatrixBuilder(create_puma_robot()).build_matrix(pose_set)
        cond = metrics.condition_number(O)
        assert cond >= 1.0  # Condition number >= 1

    def test_min_singular_value(self, metrics, pose_set):
        O = ObservabilityMatrixBuilder(create_puma_robot()).build_matrix(pose_set)
        msv = metrics.min_singular_value(O)
        assert msv >= 0.0

    def test_observability_index(self, metrics, pose_set):
        O = ObservabilityMatrixBuilder(create_puma_robot()).build_matrix(pose_set)
        oi = metrics.observability_index(O)
        assert oi >= 0.0

    def test_compute_all(self, metrics, pose_set):
        O = ObservabilityMatrixBuilder(create_puma_robot()).build_matrix(pose_set)
        all_metrics = metrics.compute_all(O)
        assert 'condition_number' in all_metrics
        assert 'min_singular_value' in all_metrics
        assert 'observability_index' in all_metrics


class TestObservabilityAnalyzer:
    """Tests for main observability analyzer."""

    def test_analyze_single_pose(self, analyzer, single_pose):
        result = analyzer.analyze(single_pose.reshape(1, -1))
        assert result.n_poses == 1
        assert result.condition_number >= 1.0
        assert result.min_singular_value >= 0.0

    def test_analyze_multiple_poses(self, analyzer, pose_set):
        result = analyzer.analyze(pose_set)
        assert result.n_poses == len(pose_set)
        assert result.condition_number >= 1.0

    def test_quick_check(self, analyzer, single_pose):
        cond = analyzer.quick_check(single_pose)
        assert cond >= 1.0

    def test_compare_poses(self, analyzer, single_pose):
        pose1 = single_pose
        pose2 = single_pose + 0.1
        comparison = analyzer.compare_poses(pose1, pose2)
        assert 'condition_number' in comparison
        assert 'min_singular_value' in comparison
        assert 'observability_index' in comparison


class TestObservabilityResult:
    """Tests for observability result dataclass."""

    def test_summary(self, analyzer, pose_set):
        result = analyzer.analyze(pose_set)
        summary = result.summary()
        assert 'Observability Analysis' in summary
        assert 'Condition Number' in summary

    def test_to_dict(self, analyzer, pose_set):
        result = analyzer.analyze(pose_set)
        d = result.to_dict()
        assert 'n_poses' in d
        assert 'condition_number' in d
        assert 'fully_observable' in d


if __name__ == "__main__":
    pytest.main([__file__, "-v"])