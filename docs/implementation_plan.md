# 机器人运动学标定可观测性分析工程

## Context

从零搭建一个完整的机器人运动学标定关节点位可观测性分析工程。

- **技术栈**: Python + NumPy/SciPy + PyVista（3D可视化）
- **核心库**: roboticstoolbox（成熟工业机器人库，减少代码量）
- **目标**: 标准6轴工业机械臂（仅旋转关节）
- **功能**: 完整工具链（识别不可观测方向 + 姿态集优化）

---

## 实现方案

### 核心依赖

使用 [roboticstoolbox](https://github.com/petercorke/robotics-toolbox-python) 作为底层运动学引擎，它提供了：
- 标准DH参数建模与 FK
- 几何雅可比矩阵
- 关节限位支持
- 运动学标定功能（HRCCalibration）

### 项目结构

```
Calibpoints_gen/
├── src/
│   ├── kinematics/           # 运动学建模（封装roboticstoolbox）
│   │   ├── robot_model.py       # 机器人模型封装
│   │   └── dh_config.py        # DH配置管理
│   ├── observability/       # 可观测性分析（自研核心）
│   │   ├── observability_matrix.py # 可观测性矩阵
│   │   ├── metrics.py           # 可观测性度量
│   │   ├── unobservable.py      # 不可观测方向
│   │   └── analyzer.py          # 分析器
│   ├── optimization/         # 姿态优化
│   │   ├── pose_generator.py    # 姿态生成
│   │   └── optimizer.py         # 优化器
│   └── visualization/       # 可视化
│       └── robot_viz.py         # 3D渲染
├── tests/                    # 单元测试
├── examples/                 # 示例
├── config/                   # 配置文件
│   └── sample_robot.yaml
├── requirements.txt
└── setup.py
```

### 核心模块说明

| 模块 | 文件 | 功能 |
|------|------|------|
| **kinematics** | `robot_model.py` | 封装roboticstoolbox的Puma560模型，FK/Jacobian计算 |
| **observability** | `observability_matrix.py` | 构建可观测性矩阵 O |
| | `metrics.py` | 条件数、最小奇异值、可观测性指数 |
| | `unobservable.py` | SVD零空间分析，识别不可观测方向 |
| | `analyzer.py` | 分析器封装，结果 dataclass |
| **optimization** | `pose_generator.py` | 随机/LHS姿态生成 |
| | `optimizer.py` | 贪婪优化、迭代优化 |
| **visualization** | `robot_viz.py` | PyVista机械臂3D渲染 |

---

## 关键算法

### 可观测性矩阵构建

可观测性矩阵 O 描述**测量姿态对标定参数的灵敏度**，是标定可观测性分析的核心。

#### 基本方程

```
O[i, j] = ∂(d_i · p(q)) / ∂(param_j)
```

- `d_i`: 第 i 个测量方向
- `p(q)`: 末端位置（关节角度 q 的函数）
- `param_j`: 第 j 个标定参数

#### 构建流程

```
对于姿态集 Q = {q_1, ..., q_m}，标定参数数 n_params：

O = []
for each pose q_k in Q:
    J = geometric_jacobian(q_k)          # (6, n) 几何雅可比
    J_pos = J[:3, :]                      # (3, n) 位置雅可比

    # 测量方向：X/Y/Z 轴方向
    for d in [X, Y, Z]:
        O_row = d @ J_pos                 # (1, n) 测量方向灵敏度
        O.append(O_row)

O = stack(O)  # 形状: (3*m, n_params)
```

#### 矩阵形状

- 6轴机器人：
  - 位置模式: `(3m, 6)` 其中 m 是姿态数
  - 全位姿模式: `(6m, 6)`

### 可观测性度量

| 指标 | 公式 | 说明 | 越低越好 |
|------|------|------|----------|
| **条件数** | `cond(O) = σ_max / σ_min` | 最常用，评价矩阵病态程度 | ✓ |
| **最小奇异值** | `σ_min(O)` | 反映最弱可观测方向 | ✓ |
| **可观测性指数** | `OI = det(O^T O)^(1/2n)` | Kahan 1988 提出 | ✓ |

**推荐使用**：

| 场景 | 推荐指标 |
|------|----------|
| **快速评估** | 条件数 |
| **最优姿态搜索** | 可观测性指数 (OI) |

### 误差映射关系

```
δP = O × δθ
```

| 符号 | 含义 | 维度 |
|------|------|------|
| `δP` | 末端位姿误差向量 | (3m × 1) |
| `O` | 可观测性矩阵 | (3m, n_params) |
| `δθ` | 参数误差向量 | (n_params × 1) |

**关键洞察**：

| 矩阵特性 | 影响 |
|----------|------|
| **O 条件数大** | 参数误差被放大，标定不稳定 |
| **O 秩亏** | 某些参数无法估计（不可观测） |
| **O 奇异值小** | 对应方向不可观测 |

### 姿态生成器

| 方法 | 说明 |
|------|------|
| **随机采样** | 简单快速，可能聚集 |
| **LHS** | Latin Hypercube Sampling，均匀覆盖（推荐） |
| **网格采样** | 穷举但组合爆炸 |

### 姿态优化

**推荐流程：LHS + 贪婪选择**
1. 用 LHS 生成大量候选姿态（如500个）
2. 贪婪选择最优的姿态子集（每选一个评估可观测性）
3. 可选：迭代优化微调

---

## 实施步骤

| Step | 任务 | 文件 |
|------|------|------|
| 1 | 基础框架 + 配置 | `requirements.txt`, `setup.py` |
| 2 | 运动学建模 | `src/kinematics/robot_model.py` |
| 3 | 可观测性分析 | `src/observability/*.py` |
| 4 | 姿态优化 | `src/optimization/*.py` |
| 5 | 可视化 | `src/visualization/robot_viz.py` |
| 6 | 测试与示例 | `tests/`, `examples/` |

---

## 验证结果

```
示例1: 可观测性分析
- 条件数: 36.15
- 最小奇异值: 0.0523

示例2: 姿态优化对比
- 随机姿态: cond=43.03
- LHS采样:  cond=19.94
- 优化后:    cond=8.69 (提升79.8%)

测试: 25个单元测试全部通过
```

---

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