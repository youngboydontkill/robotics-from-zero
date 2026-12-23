# Robotics From Zero：双路径反溯现代机器人学系统构建课

> **核心理念**：不按传统枯燥编年史堆砌公式，也不当只会调包的黑盒炼丹师。
> 本项目借鉴 **MIT 6.8210（原 6.832）《Underactuated Robotics》（Russ Tedrake 教授）** 的第一性原理授课风格，从当前机器人学最主流的**两条前沿主航道**反溯回零基础，再通过 **10 讲教授级深度讲义 + 7 个纯白盒可运行 Python/PyTorch 实验** 带你亲手构建现代机器人的“运动小脑”与“具身大脑”。

---

## 一、两条前沿主航道速览

1. **路径一：物理动力学、最优控制与 Sim-to-Real RL（机器人的“小脑与躯干”）**
   - **前沿代表**：双足人形跑酷/抗踹恢复、四足越障（Boston Dynamics Atlas、Unitree G1/H1、ETH ANYmal、Isaac Lab PPO + 全身 MPC）。
   - **反溯链条**：万级并行 PPO + 非对称特权蒸馏 + 域随机化 $\leftarrow$ 轨迹优化（Direct Collocation / iLQR）与在线 MPC + 足式混杂极限环 $\leftarrow$ LQR、Riccati 方程、能量塑形与 Lyapunov 吸引域 $\leftarrow$ 拉格朗日操纵器方程、欠驱动本质与接触互补摩擦锥 $\leftarrow$ $SE(3)$ 空间几何与雅可比对偶 $\tau = J^T F$。
2. **路径二：模仿学习、生成式动作策略与具身基础模型 VLA（机器人的“大脑与灵巧手眼”）**
   - **前沿代表**：开放世界自然语言指令跟随与灵巧操作（Physical Intelligence $\pi_0 / \pi_{0.5}$、Diffusion Policy、ACT、OpenVLA、具身世界模型与真机 RL 后训练）。
   - **反溯链条**：VLM + Flow Matching 双专家 VLA 与真机 RL 微调 $\leftarrow$ 多模态动作生成革命（ACT / Diffusion Policy / Conditional Flow Matching，彻底解决 MSE 算术平均撞墙灾难） $\leftarrow$ 行为克隆 $\mathcal{O}(\epsilon T^2)$ 复合误差、DAgger、动作分块与视觉/3D 动作空间表征 $\leftarrow$ 空间位姿 $SE(3)$ 与底层柔顺阻抗力控。

---

## 二、项目目录结构与建议阅读顺序

```text
robotics-from-zero/
├── README.md                                            # 项目总入口与快速运行指南
├── docs/
│   ├── 00_dual_path_reverse_roadmap.md                  # 【必读起点】双路径反溯学习总图谱与追问链
│   └── 01_mit_underactuated_companion_guide.md          # MIT 6.8210《欠驱动机器人学》5大支柱与章节对照卡
├── lectures/
│   ├── 00_prologue_two_brains_of_robotics.md            # 第0讲：莫拉维克悖论、MIT欠驱动哲学与大小脑双航道
│   ├── 01_spatial_math_and_kinematics.md                # 第1讲：SO(3)/SE(3)、旋量、正运动学与雅可比对偶、DLS-IK
│   ├── 02_dynamics_underactuation_and_contact.md        # 第2讲：拉格朗日操纵器方程、相图、欠驱动与接触摩擦锥
│   ├── 03_lyapunov_lqr_and_energy_shaping.md            # 第3讲：[路径一] LQR、Riccati方程、能量塑形与Lyapunov吸引域
│   ├── 04_trajopt_mpc_and_hybrid_locomotion.md          # 第4讲：[路径一] 直接配点法、iLQR/DDP、在线MPC与足式极限环
│   ├── 05_sim2real_rl_and_athletic_intelligence.md      # 第5讲：[路径一前沿] 万级并行PPO、非对称Critic与Sim-to-Real
│   ├── 06_imitation_learning_and_visuomotor_spaces.md   # 第6讲：[路径二] 行为克隆复合误差 O(εT²)、DAgger与动作空间
│   ├── 07_act_diffusion_and_flow_matching_policies.md   # 第7讲：[路径二核心] MSE撞墙证明、ACT、Diffusion与Flow Matching
│   ├── 08_vla_world_models_and_rl_post_training.md      # 第8讲：[路径二前沿] RT-2/FAST/π0 VLA架构、世界模型与真机RL
│   └── 09_grand_synthesis_hierarchical_embodied_systems.md # 第9讲：[大合流] 10Hz-50Hz-1000Hz分层系统与CBF安全护栏
└── labs/                                                # 7个零黑盒纯Python手写实验（自动生成相图与轨迹对比图）
    ├── lab01_se3_kinematics_and_jacobian.py
    ├── lab02_underactuated_pendulum_and_cartpole.py
    ├── lab03_ilqr_trajopt_and_mpc.py
    ├── lab04_compass_gait_and_contact_lcp.py
    ├── lab05_sim2real_ppo_domain_randomization.py
    ├── lab06_bc_covariate_shift_and_dagger.py
    ├── lab07_mse_vs_flow_matching_policy.py
    └── outputs/                                         # 运行实验后自动生成的7张高清物理仿真与策略对比图
```

---

## 三、快速运行所有动手实验（Quickstart）

环境依赖仅需标准科学计算栈：`numpy`, `scipy`, `torch`, `matplotlib`。在终端中直接运行任一实验脚本即可检验数学断言并在 `labs/outputs/` 下生成可视化报告图：

```powershell
cd C:\Users\yangx\.gemini\antigravity\scratch\robotics-from-zero

# 1. 共同地基：SE(3) 几何、直膝骨骼零力矩承重与奇异点阻尼最小二乘 IK
python labs/lab01_se3_kinematics_and_jacobian.py

# 2. MIT 欠驱动经典：单摆相图同宿轨道 + Cart-Pole 能量塑形起摆与 LQR 漏斗切换
python labs/lab02_underactuated_pendulum_and_cartpole.py

# 3. 路径一核心：从零手写非线性轨迹优化 iLQR 与遭遇猛踹后的在线滚动 MPC 自救
python labs/lab03_ilqr_trajopt_and_mpc.py

# 4. 足式与接触力学：0 电机轮缘轮被动行走极限环 (Poincaré Map) 与库仑摩擦锥投影
python labs/lab04_compass_gait_and_contact_lcp.py

# 5. 路径一前沿：256 并行环境 PPO Sim-to-Real 迁移（标称训练翻车 vs 域随机化+非对称Critic稳健抗推）
python labs/lab05_sim2real_ppo_domain_randomization.py

# 6. 路径二基础：行为克隆 O(εT²) 复合误差漂移 vs Action Chunking vs DAgger 在线纠偏
python labs/lab06_bc_covariate_shift_and_dagger.py

# 7. 路径二前沿（π0 核心机制）：对称双模态绕障示教下 MSE 100% 撞墙 vs Flow Matching 10步ODE完美分流
python labs/lab07_mse_vs_flow_matching_policy.py
```

> **工作区建议**：推荐将 `C:\Users\yangx\.gemini\antigravity\scratch\robotics-from-zero` 设为当前活跃工作区（Active Workspace），方便边读讲义边修改 `labs/` 参数做探索实验。
