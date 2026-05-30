# Robot Calibration Observability Analysis

机器人运动学标定可观测性分析工程

## 功能

- 运动学建模（DH参数 + FK + Jacobian）
- 可观测性分析（可观测性矩阵、条件数、最小奇异值、可观测性指数）
- 姿态优化（贪婪选择、迭代优化、LHS采样）
- 3D可视化（PyVista渲染）

## 安装

```bash
pip install -r requirements.txt
```

## 依赖

```
numpy>=1.21.0
scipy>=1.7.0
roboticstoolbox-python>=1.0.0
spatialmath-python>=0.10.0
pyvista>=0.38.0
pyyaml>=6.0
pytest>=7.0.0
```

## 项目结构

```
Calibpoints_gen/
├── src/
│   ├── kinematics/           # 运动学建模
│   │   ├── dh_config.py        # DH参数配置
│   │   └── robot_model.py      # 机器人模型封装
│   ├── observability/       # 可观测性分析
│   │   ├── observability_matrix.py
│   │   ├── metrics.py
│   │   ├── unobservable.py
│   │   └── analyzer.py
│   ├── optimization/         # 姿态优化
│   │   ├── pose_generator.py
│   │   └── optimizer.py
│   └── visualization/       # 3D可视化
│       └── robot_viz.py
├── config/                   # 配置文件
│   └── sample_robot.yaml
├── tests/                    # 单元测试
├── examples/                 # 示例脚本
├── requirements.txt
└── setup.py
```

## 快速开始

```python
import numpy as np
from src.kinematics.robot_model import create_puma560_config, RobotModel
from src.observability.analyzer import ObservabilityAnalyzer
from src.optimization.pose_generator import PoseGenerator
from src.optimization.optimizer import PoseOptimizer

# 创建机器人模型
config = create_puma560_config()
robot = RobotModel(config)

# 创建分析器
analyzer = ObservabilityAnalyzer(robot)

# 生成测试姿态
generator = PoseGenerator(robot)
poses = generator.generate_random(10)

# 分析可观测性
result = analyzer.analyze(poses)
print(result.summary())

# 优化姿态
optimizer = PoseOptimizer(robot)
opt_result = optimizer.optimize_greedy(n_poses=10)
print(opt_result.summary())
```

## 示例

```bash
python examples/example_1_basic_analysis.py
python examples/example_2_pose_optimization.py
```

## 测试

```bash
pytest tests/ -v
```

## 核心概念

### 可观测性矩阵

描述测量对标定参数的灵敏度：

```
O = [d_1^T × J_pos(q_1); ...; d_m^T × J_pos(q_m)]
```

### 可观测性度量

| 指标 | 公式 | 说明 |
|------|------|------|
| 条件数 | `cond(O) = σ_max / σ_min` | 越低越好 |
| 最小奇异值 | `σ_min(O)` | 越高越好 |
| 可观测性指数 | `OI = det(O^T O)^(1/2n)` | Kahan 1988 |

### 误差映射

```
δP = O × δθ
```

- `δP`: 末端位姿误差
- `O`: 可观测性矩阵
- `δθ`: 参数误差

## License

MIT