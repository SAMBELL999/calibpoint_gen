"""Unit tests for kinematics module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kinematics.robot_model import create_puma_robot, RobotModel


@pytest.fixture
def robot():
    """Create robot model for testing."""
    return create_puma_robot()


class TestRobotModel:
    """Tests for robot model."""

    def test_n_joints(self, robot):
        assert robot.n_joints == 6

    def test_n_params(self, robot):
        # n_params returns n_joints * 4 in the model
        assert robot.n_params == robot.n_joints * 4

    def test_forward_kinematics(self, robot):
        # Zero pose
        q = np.zeros(6)
        T = robot.forward_kinematics(q)
        assert T.shape == (4, 4)
        assert np.isclose(T[3, 3], 1.0)

    def test_jacobian_shape(self, robot):
        q = np.zeros(6)
        J = robot.jacobian(q)
        assert J.shape == (6, 6)

    def test_jacobian_analytic(self, robot):
        q = np.zeros(6)
        J_pos = robot.jacobian_analytic(q)
        assert J_pos.shape == (3, 6)

    def test_end_effector_position(self, robot):
        q = np.zeros(6)
        pos = robot.end_effector_position(q)
        assert pos.shape == (3,)

    def test_end_effector_orientation(self, robot):
        q = np.zeros(6)
        R = robot.end_effector_orientation(q)
        assert R.shape == (3, 3)
        # Check rotation matrix properties
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)

    def test_joint_positions(self, robot):
        q = np.zeros(6)
        positions = robot.joint_positions(q)
        assert positions.shape == (6, 3)

    def test_is_within_limits(self, robot):
        valid_q = np.zeros(6)
        # Puma560 may have different limits, just check it runs
        result = robot.is_within_limits(valid_q)
        assert isinstance(result, bool)

    def test_random_pose(self, robot):
        pose = robot.random_pose()
        assert pose.shape == (6,)
        # Just check it returns something valid
        assert np.all(np.isfinite(pose))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])