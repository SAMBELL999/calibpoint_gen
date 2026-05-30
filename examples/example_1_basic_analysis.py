"""
Example 1: Basic observability analysis

Demonstrates how to:
1. Load a robot configuration
2. Generate poses
3. Analyze observability
4. Visualize results
"""

import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kinematics.robot_model import create_puma_robot
from observability.analyzer import ObservabilityAnalyzer
from optimization.pose_generator import PoseGenerator
from visualization.robot_viz import RobotVisualizer


def main():
    print("=" * 60)
    print("Example 1: Basic Observability Analysis")
    print("=" * 60)

    # Create robot model (Puma560)
    print("\n1. Creating robot model...")
    robot = create_puma_robot()
    print(f"   Robot: {robot.n_joints} joints")

    # Create analyzer
    analyzer = ObservabilityAnalyzer(robot)

    # Create pose generator
    generator = PoseGenerator(robot)

    # Generate random poses
    print("\n2. Generating test poses...")
    n_poses = 5
    random_poses = generator.generate_random(n_poses)
    print(f"   Generated {n_poses} random poses")

    # Analyze observability
    print("\n3. Analyzing observability...")
    result = analyzer.analyze(random_poses)
    print(result.summary())

    # Test single pose
    print("\n4. Testing single pose...")
    single_pose = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.0])
    single_result = analyzer.analyze(single_pose.reshape(1, -1))
    print(f"   Single pose condition number: {single_result.condition_number:.2f}")
    print(f"   Fully observable: {single_result.fully_observable}")

    # Visualize
    print("\n5. Visualizing robot pose...")
    try:
        viz = RobotVisualizer(robot, link_radius=0.015, joint_radius=0.03)
        viz.render_pose(single_pose, title="Single Pose Observability Test")
        print("   Visualization created (use viz.show() to display)")
    except ImportError as e:
        print(f"   Visualization skipped: {e}")

    print("\n" + "=" * 60)
    print("Example 1 completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()