"""
Example 2: Pose optimization for calibration

Demonstrates how to:
1. Compare random vs optimized poses
2. Use greedy optimization
3. Evaluate improvement
"""

import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kinematics.robot_model import create_puma_robot
from observability.analyzer import ObservabilityAnalyzer
from optimization.pose_generator import PoseGenerator
from optimization.optimizer import PoseOptimizer


def main():
    print("=" * 60)
    print("Example 2: Pose Optimization")
    print("=" * 60)

    # Create robot model
    print("\n1. Creating robot model...")
    robot = create_puma_robot()
    print(f"   Robot: {robot.n_joints} joints")

    # Create components
    generator = PoseGenerator(robot)
    optimizer = PoseOptimizer(robot)

    # Generate random poses
    print("\n2. Generating random poses...")
    n_poses = 10
    np.random.seed(42)
    random_poses = generator.generate_random(n_poses)
    print(f"   Generated {n_poses} random poses")

    # Analyze random poses
    print("\n3. Analyzing random poses...")
    random_result = optimizer.evaluate_poses(random_poses)
    print(f"   Condition Number: {random_result.condition_number:.2f}")
    print(f"   Min Singular Value: {random_result.min_singular_value:.4f}")
    print(f"   Observability Index: {random_result.observability_index:.6f}")

    # Optimize poses using greedy method
    print("\n4. Optimizing poses (greedy method)...")
    np.random.seed(42)
    opt_result = optimizer.optimize_greedy(
        n_poses=n_poses,
        n_candidates=100,
        objective_type='condition_number'
    )
    print(f"   Iterations: {opt_result.iterations}")
    print(f"   Final objective: {opt_result.final_objective:.4f}")
    print(f"   Converged: {opt_result.converged}")

    # Analyze optimized poses
    print("\n5. Analyzing optimized poses...")
    opt_analysis = optimizer.evaluate_poses(opt_result.optimal_poses)
    print(f"   Condition Number: {opt_analysis.condition_number:.2f}")
    print(f"   Min Singular Value: {opt_analysis.min_singular_value:.4f}")
    print(f"   Observability Index: {opt_analysis.observability_index:.6f}")

    # Compare results
    print("\n6. Comparison:")
    print(f"   Random poses condition number: {random_result.condition_number:.2f}")
    print(f"   Optimized poses condition number: {opt_analysis.condition_number:.2f}")

    if opt_analysis.condition_number < random_result.condition_number:
        improvement = (random_result.condition_number - opt_analysis.condition_number) / random_result.condition_number * 100
        print(f"   Improvement: {improvement:.1f}%")
    else:
        print("   Note: Random poses happened to be better in this case")

    # Try LHS poses
    print("\n7. Testing LHS poses...")
    lhs_poses = generator.generate_lhs(n_poses)
    lhs_analysis = optimizer.evaluate_poses(lhs_poses)
    print(f"   LHS condition number: {lhs_analysis.condition_number:.2f}")

    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"   Random:   cond={random_result.condition_number:.2f}")
    print(f"   LHS:      cond={lhs_analysis.condition_number:.2f}")
    print(f"   Optimized: cond={opt_analysis.condition_number:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()