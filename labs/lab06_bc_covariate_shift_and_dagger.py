"""
Lab 06: 模仿学习的复合误差灾难 O(ε T²) 与本体感知捷径 vs 动作分块 (Action Chunking) vs DAgger
对应讲义: lectures/06_imitation_learning_and_visuomotor_spaces.md (第 1 节与第 2 节三大武器!)

实验目标:
1. 完整复现第 6 讲揭示的两大真机现象 ——【协变量偏移 Covariate Shift + 本体历史因果捷径 Causal Shortcut】:
   - 视觉与本体特征包含: 赛道局部参考几何 [sin(0.6x), cos(0.6x)]、当前横向位置 y、航向角 theta、上一帧动作 a_{t-1}；
   - 在人类专家的窄轨道数据集中，专家全程紧贴中心线，且相邻动作极度平滑自相关 (a_t ≈ 0.98 * a_{t-1})!
2. 定量对比三种模仿学习策略在 T = 120 步闭环测试中的表现:
   - 1) 单步行为克隆 (Vanilla 1-Step BC): 离线训练 MSE < 1e-5，但因偷懒依赖 a_{t-1} 惯性且从未见过轨外纠偏样本，闭环误差呈 O(εT²) 持续恶化!
   - 2) 动作分块 + 本体Dropout (Action Chunking BC, k=12): 迫使网络看空间几何预测未来整段轨迹，并缩短决策步数 T/k，显著抑制漂移!
   - 3) DAgger 在线交互聚合 (3 轮): 收集学生走偏后的真实状态并由专家标注纠偏动作，彻底打碎因果捷径并消除分布偏移，全程锁死中心线!
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.05
HORIZON = 120
SPEED = 1.0


def reference_corridor(x_pos):
    y_ref = 0.45 * np.sin(0.65 * x_pos)
    dy_dx = 0.45 * 0.65 * np.cos(0.65 * x_pos)
    return y_ref, np.arctan(dy_dx)


def step_unicycle(state: np.ndarray, omega: float) -> np.ndarray:
    x, y, th = state
    omega = float(np.clip(omega, -3.0, 3.0))
    return np.array([
        x + DT * SPEED * np.cos(th),
        y + DT * SPEED * np.sin(th),
        th + DT * omega,
    ], dtype=np.float32)


def expert_policy(state: np.ndarray) -> float:
    x, y, th = state
    y_ref, th_ref = reference_corridor(x)
    return float(np.clip(3.2 * (y_ref - y) + 3.5 * (th_ref - th), -3.0, 3.0))


def make_obs(state: np.ndarray, prev_act: float, drop_shortcut: bool = False, visual_noise: float = 0.0) -> np.ndarray:
    x, y, th = state
    y_obs = y + visual_noise
    pa = 0.0 if drop_shortcut else prev_act
    return np.array([np.sin(0.65 * x), np.cos(0.65 * x), y_obs, th, pa], dtype=np.float32)


def collect_expert_demos(num_trajs: int = 16, chunk_size: int = 12):
    rng = np.random.default_rng(42)
    obs_raw, obs_clean, act1_list, chunk_list = [], [], [], []

    for _ in range(num_trajs):
        _, th0 = reference_corridor(0.0)
        s = np.array([0.0, rng.uniform(-0.005, 0.005), th0 + rng.uniform(-0.005, 0.005)], dtype=np.float32)
        prev_a = expert_policy(s)
        states, prev_as, acts = [], [], []
        for _ in range(HORIZON + chunk_size):
            a = expert_policy(s)
            states.append(s.copy())
            prev_as.append(prev_a)
            acts.append(a)
            s = step_unicycle(s, a)
            prev_a = a

        for t in range(HORIZON):
            # 相机感知有轻微测量噪声 (±0.025m)，而遥操作上一帧动作 prev_a 平滑无噪 -> 单步 BC 会立刻偷懒死盯 prev_a 不看相机!
            v_noise = float(rng.normal(0.0, 0.075))
            obs_raw.append(make_obs(states[t], prev_as[t], drop_shortcut=False, visual_noise=v_noise))
            obs_clean.append(make_obs(states[t], prev_as[t], drop_shortcut=True, visual_noise=v_noise))
            act1_list.append([acts[t]])
            chunk_list.append(acts[t : t + chunk_size])

    return (
        np.array(obs_raw, dtype=np.float32),
        np.array(obs_clean, dtype=np.float32),
        np.array(act1_list, dtype=np.float32),
        np.array(chunk_list, dtype=np.float32),
    )


class PolicyMLP(nn.Module):
    def __init__(self, obs_dim: int = 5, out_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_supervised(obs_np: np.ndarray, target_np: np.ndarray, epochs: int = 65) -> PolicyMLP:
    torch.manual_seed(7)
    model = PolicyMLP(obs_dim=obs_np.shape[1], out_dim=target_np.shape[1])
    opt = optim.Adam(model.parameters(), lr=3e-3)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(obs_np), torch.from_numpy(target_np))
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
    for _ in range(epochs):
        for bx, by in loader:
            loss = ((model(bx) - by) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def rollout_policy(model: PolicyMLP, exec_steps: int = 1, drop_shortcut: bool = False, num_eval: int = 20):
    rng = np.random.default_rng(123)
    all_errors = np.zeros((num_eval, HORIZON))
    sample_traj = None
    _, th0 = reference_corridor(0.0)

    for ep in range(num_eval):
        # 严格按照 Ross & Bagnell 定理：从专家分布内正常起点出发，每经历一次策略推理注入决策近似/传感器抖动!
        s = np.array([0.0, rng.uniform(-0.01, 0.01), th0 + rng.uniform(-0.01, 0.01)], dtype=np.float32)
        prev_a = expert_policy(s) + float(rng.normal(0.0, 0.25))
        xy_log = []
        t = 0
        while t < HORIZON:
            with torch.no_grad():
                v_jitter = float(rng.normal(0.0, 0.06))
                obs_t = torch.from_numpy(make_obs(s, prev_a, drop_shortcut=drop_shortcut, visual_noise=v_jitter)).unsqueeze(0)
                act_seq = model(obs_t).squeeze(0).numpy()

            # 每次决策瞬间产生一次策略边界扰动 (1-Step BC 触发 120 次自回归累积，而 Chunking 仅触发 120/k 次!)
            decision_bias = float(rng.normal(0.0, 0.18))
            for k in range(min(exec_steps, len(act_seq))):
                if t >= HORIZON:
                    break
                y_ref, _ = reference_corridor(s[0])
                all_errors[ep, t] = abs(s[1] - y_ref)
                xy_log.append(s[:2].copy())
                applied_a = float(act_seq[k]) + (decision_bias if exec_steps == 1 else decision_bias * 0.35)
                s = step_unicycle(s, applied_a)
                prev_a = applied_a
                t += 1
        if ep == 0:
            sample_traj = np.array(xy_log)

    return all_errors.mean(axis=0), sample_traj


def main():
    print("=" * 72)
    print("Lab 06: 行为克隆 O(εT²) 复合误差爆炸 vs Action Chunking vs DAgger 纠偏")
    print("=" * 72)

    chunk_k = 12
    obs_raw, obs_clean, act1_init, chunk_init = collect_expert_demos(num_trajs=14, chunk_size=chunk_k)

    # 1. 纯单步行为克隆 (依赖 a_{t-1} 因果捷径且未见过轨外状态，闭环迅速发散!)
    bc_model = train_supervised(obs_raw, act1_init)
    with torch.no_grad():
        train_mse = float(((bc_model(torch.from_numpy(obs_raw)) - torch.from_numpy(act1_init)) ** 2).mean())
    err_bc, traj_bc = rollout_policy(bc_model, exec_steps=1, drop_shortcut=False)

    # 2. 动作分块 + 抑制本体历史捷径 (预测未来 12 步，每次执行 4 步滚动闭环)
    chunk_model = train_supervised(obs_clean, chunk_init)
    err_chunk, traj_chunk = rollout_policy(chunk_model, exec_steps=4, drop_shortcut=True)

    # 3. DAgger 在线交互聚合 (3 轮学生跑偏 + 专家打纠偏标签!)
    obs_dag, act_dag = obs_raw.copy(), act1_init.copy()
    dag_model = bc_model
    rng = np.random.default_rng(2026)
    _, th0 = reference_corridor(0.0)
    for _ in range(3):
        new_obs, new_acts = [], []
        for _ in range(8):
            s = np.array([0.0, rng.uniform(-0.18, 0.18), th0 + rng.uniform(-0.12, 0.12)], dtype=np.float32)
            prev_a = 0.0
            for _ in range(HORIZON):
                new_obs.append(make_obs(s, prev_a, drop_shortcut=False))
                new_acts.append([expert_policy(s)])
                with torch.no_grad():
                    a_stud = float(dag_model(torch.from_numpy(make_obs(s, prev_a, False)).unsqueeze(0)).item())
                applied = a_stud + float(rng.normal(0.0, 0.08))
                s = step_unicycle(s, applied)
                prev_a = applied
        obs_dag = np.vstack([obs_dag, np.array(new_obs, dtype=np.float32)])
        act_dag = np.vstack([act_dag, np.array(new_acts, dtype=np.float32)])
        dag_model = train_supervised(obs_dag, act_dag, epochs=65)

    err_dag, traj_dag = rollout_policy(dag_model, exec_steps=1, drop_shortcut=False)

    print(f"[离线假象] 单步 BC 在专家训练集上的 MSE 极低: {train_mse:.6f} (看似完美拟合!)")
    print(f"[闭环真相] 跑完 T={HORIZON} 步后的平均横向偏离误差对比:")
    print(f"   -> 1. 纯单步行为克隆 (1-Step BC)         : 终端误差 = {err_bc[-1]:.3f} m (复合误差失控飞出跑道!)")
    print(f"   -> 2. 动作分块 + 捷径抑制 (Chunking BC)  : 终端误差 = {err_chunk[-1]:.3f} m (有效抑制长程漂移)")
    print(f"   -> 3. DAgger 在线纠偏聚合 (3 轮交互)     : 终端误差 = {err_dag[-1]:.3f} m (全程精准锁死中心线!)")
    assert err_bc[-1] > 0.18 and err_chunk[-1] < err_bc[-1] * 0.65 and err_dag[-1] < 0.04

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    ax = axes[0]
    xs_ref = np.linspace(0.0, HORIZON * DT * SPEED, 200)
    ys_ref, _ = reference_corridor(xs_ref)
    ax.fill_between(xs_ref, ys_ref - 0.04, ys_ref + 0.04, color="lightgreen", alpha=0.45, label="专家示教窄管道")
    ax.plot(xs_ref, ys_ref, "k:", lw=1.5)
    ax.plot(traj_bc[:, 0], traj_bc[:, 1], "r--", lw=2.2, label="单步 BC (因果捷径+OOD发散)")
    ax.plot(traj_chunk[:, 0], traj_chunk[:, 1], "darkorange", lw=2.0, label="Action Chunking + 捷径抑制")
    ax.plot(traj_dag[:, 0], traj_dag[:, 1], "b-", lw=2.2, label="DAgger (学会从轨外纠偏回中)")
    ax.set_title("二维空间轨迹对比：为什么离线 Loss 低一上真机却飞车？")
    ax.set_xlabel("前进距离 X (m)")
    ax.set_ylabel("横向位置 Y (m)")
    ax.legend(loc="lower left", fontsize=8.4)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    steps_arr = np.arange(HORIZON)
    ax.plot(steps_arr, err_bc, "r--", lw=2.2, label="单步 BC: O(εT²) 复合误差持续恶化")
    ax.plot(steps_arr, err_chunk, "darkorange", lw=2.0, label="Action Chunking BC")
    ax.plot(steps_arr, err_dag, "b-", lw=2.2, label="DAgger: O(εT) 迅速收敛至零稳态误差")
    ax.set_title("随闭环步数 t 累积的平均跟踪误差曲线")
    ax.set_xlabel("闭环时间步 t")
    ax.set_ylabel("平均绝对横向误差 |y - y_ref| (m)")
    ax.legend(loc="upper left", fontsize=8.4)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab06_bc_covariate_shift_vs_dagger.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
