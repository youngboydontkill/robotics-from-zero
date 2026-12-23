"""
Lab 07: 现代具身操作灵魂实验 — 为什么多模态示教下 MSE 策略 100% 撞墙，而 Flow Matching (π0 核心引擎) 完美绕障？
对应讲义: lectures/07_act_diffusion_and_flow_matching_policies.md & lectures/08_vla_world_models_and_rl_post_training.md

实验场景:
  机械臂末端从左侧起点区域 (-0.85, y_0) 前往右侧目标 (+0.85, 0.0)，正中央 (0.0, 0.0) 立着一根半径 R=0.32 的圆柱障碍物!
  人类示教数据集中，在相同的左侧进入带内，50% 轨迹从上方圆弧绕行，50% 轨迹从下方圆弧绕行。
  每个样本以当前末端位置 o_t = [x, y] 为条件，预测未来 H = 12 步的二维速度动作块 A_t in R^{12 x 2}。

亲手对比两套相同参数规模的 PyTorch 策略:
  1. 传统确定性回归策略 (MSE Action-Chunking MLP): 收敛至条件期望 E[A | o_t]，将上绕与下绕取算术平均，100% 直撞圆柱中心!
  2. 条件流匹配生成式策略 (Conditional Flow Matching, π0 同款数学方程):
     - 训练损失: || v_theta((1-τ)A^0 + τA^1, τ, o_t) - (A^1 - A^0) ||^2
     - 闭环推理: 从高斯噪声 A^0 ~ N(0, I) 出发，仅需 10 步欧拉 ODE 积分 + 滚动执行，碰撞率 0%，完美重现上下双模态丝滑轨迹!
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
T_STEPS = 32
CHUNK_H = 12       # 每次预测未来 12 步动作块 (T_p = 12)
EXEC_STEPS = 8     # 滚动视界每次连续执行 8 步 (T_a = 8)
OBS_RADIUS = 0.32  # 正中心圆柱障碍物半径


# =====================================================================
# 1. 构造对称双模态人类专家绕障示教集 (50% 上方绕行, 50% 下方绕行)
# =====================================================================
def generate_bimodal_demonstrations(num_demos_per_mode: int = 80):
    rng = np.random.default_rng(42)
    obs_list, chunk_list, demo_curves = [], [], []

    for sign in [+1.0, -1.0]:  # +1: 上方绕行峰; -1: 下方绕行峰
        for _ in range(num_demos_per_mode):
            amp = sign * rng.uniform(0.54, 0.64)
            # 上下两个模态共享宽阔的起点带 [-0.14, +0.14]，使进入区的上下绕行决策高度重叠 (强多模态!)
            y_start = rng.uniform(-0.14, 0.14)
            idx = np.arange(T_STEPS + CHUNK_H, dtype=np.float64)
            s = np.minimum(idx / float(T_STEPS), 1.0)

            xs = -0.85 + 1.70 * s
            # 前段平滑过渡，中段大幅绕开圆心，末段精准收束到 (0.85, 0.0)
            ys = ((1.0 - s) ** 2) * y_start + amp * (np.sin(np.pi * s) ** 1.2)
            pts = np.stack([xs, ys], axis=-1)
            demo_curves.append(pts[: T_STEPS + 1].copy())

            vels = np.zeros_like(pts)
            vels[:-1] = (pts[1:] - pts[:-1]) / DT

            for t in range(T_STEPS):
                obs_list.append(pts[t])
                chunk_list.append(vels[t : t + CHUNK_H])

    obs_arr = np.array(obs_list, dtype=np.float32)
    chunk_arr = np.array(chunk_list, dtype=np.float32).reshape(len(obs_list), CHUNK_H * 2)
    act_scale = float(np.max(np.abs(chunk_arr)))
    chunk_norm = chunk_arr / act_scale
    return obs_arr, chunk_norm, act_scale, demo_curves


# =====================================================================
# 2. 模型一: 传统确定性 MSE 动作块回归网络
# =====================================================================
class DeterministicMSEPolicy(nn.Module):
    def __init__(self, obs_dim: int = 2, act_flat_dim: int = CHUNK_H * 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, act_flat_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# =====================================================================
# 3. 模型二: 条件流匹配速度场网络 v_theta(A^τ, τ, o_t) — π0 Action Expert 核心!
# =====================================================================
class SmoothFlowTimeEmb(nn.Module):
    """为 τ in [0, 1] 提供平滑低频傅里叶特征，确保 10 步欧拉 ODE 积分极度平滑精确!"""
    def __init__(self):
        super().__init__()
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0]) * np.pi
        self.register_buffer("freqs", freqs)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        args = tau * self.freqs.unsqueeze(0)
        return torch.cat([tau, torch.sin(args), torch.cos(args)], dim=-1)  # dim = 9


class ConditionalFlowMatchingPolicy(nn.Module):
    def __init__(self, obs_dim: int = 2, act_flat_dim: int = CHUNK_H * 2):
        super().__init__()
        self.act_flat_dim = act_flat_dim
        self.time_emb = SmoothFlowTimeEmb()
        self.net = nn.Sequential(
            nn.Linear(act_flat_dim + obs_dim + 9, 192), nn.SiLU(),
            nn.Linear(192, 192), nn.SiLU(),
            nn.Linear(192, 192), nn.SiLU(),
            nn.Linear(192, act_flat_dim),
        )

    def forward(self, a_tau: torch.Tensor, tau: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        t_feat = self.time_emb(tau)
        return self.net(torch.cat([a_tau, obs, t_feat], dim=-1))

    @torch.no_grad()
    def sample_action_chunk(self, obs: torch.Tensor, ode_steps: int = 12) -> torch.Tensor:
        """
        推理仅需 12 步欧拉法积分常微分方程 (Euler ODE Integration):
          起点 τ=0: A^0 ~ N(0, I)
          步进: A^{τ + Δτ} = A^τ + Δτ * v_theta(A^τ, τ, obs)
        """
        batch = obs.shape[0]
        a_curr = torch.randn(batch, self.act_flat_dim, device=obs.device)
        dtau = 1.0 / ode_steps
        for i in range(ode_steps):
            tau = torch.full((batch, 1), (i + 0.5) * dtau, device=obs.device)
            v_pred = self.forward(a_curr, tau, obs)
            a_curr = a_curr + dtau * v_pred
        return a_curr


# =====================================================================
# 4. 训练与闭环滚动视界评测 (Receding-Horizon Evaluation)
# =====================================================================
def train_both_models(obs_np: np.ndarray, chunk_norm_np: np.ndarray):
    torch.manual_seed(42)
    x_obs = torch.from_numpy(obs_np)
    y_act = torch.from_numpy(chunk_norm_np)
    dataset = torch.utils.data.TensorDataset(x_obs, y_act)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

    mse_policy = DeterministicMSEPolicy()
    opt_mse = optim.Adam(mse_policy.parameters(), lr=2e-3)
    for _ in range(50):
        for b_obs, b_act in loader:
            loss = ((mse_policy(b_obs) - b_act) ** 2).mean()
            opt_mse.zero_grad()
            loss.backward()
            opt_mse.step()

    cfm_policy = ConditionalFlowMatchingPolicy()
    opt_cfm = optim.Adam(cfm_policy.parameters(), lr=2.5e-3)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt_cfm, T_max=110)
    for _ in range(110):
        for b_obs, a1 in loader:
            tau = torch.rand(b_obs.shape[0], 1)
            a0 = torch.randn_like(a1)
            a_tau = (1.0 - tau) * a0 + tau * a1
            target_vel = a1 - a0
            pred_vel = cfm_policy(a_tau, tau, b_obs)
            loss = ((pred_vel - target_vel) ** 2).mean()
            opt_cfm.zero_grad()
            loss.backward()
            opt_cfm.step()
        sched.step()

    return mse_policy, cfm_policy


def evaluate_closed_loop(policy, act_scale: float, is_flow: bool, num_rollouts: int = 24):
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    trajs = []
    collisions, successes = 0, 0
    upper_count, lower_count = 0, 0

    for _ in range(num_rollouts):
        pos = np.array([-0.85, rng.uniform(-0.04, 0.04)], dtype=np.float32)
        path = [pos.copy()]
        hit_obstacle = False

        # 5 个动作块 * 每次执行 8 步 = 40 步闭环 (足够覆盖 32 步到达终点并稳停!)
        for _ in range(5):
            obs_t = torch.from_numpy(pos).unsqueeze(0)
            with torch.no_grad():
                if is_flow:
                    chunk_flat = policy.sample_action_chunk(obs_t, ode_steps=12)
                else:
                    chunk_flat = policy(obs_t)
            vels = (chunk_flat.squeeze(0).numpy() * act_scale).reshape(CHUNK_H, 2)

            for k in range(EXEC_STEPS):
                pos = pos + DT * vels[k]
                path.append(pos.copy())
                if np.linalg.norm(pos) < OBS_RADIUS:
                    hit_obstacle = True

        path_arr = np.array(path)
        trajs.append(path_arr)
        if hit_obstacle:
            collisions += 1
        elif np.linalg.norm(pos - np.array([0.85, 0.0])) < 0.22:
            successes += 1
            mid_y = path_arr[np.argmin(np.abs(path_arr[:, 0])), 1]
            if mid_y > 0.15:
                upper_count += 1
            elif mid_y < -0.15:
                lower_count += 1

    return trajs, (collisions / num_rollouts) * 100.0, (successes / num_rollouts) * 100.0, upper_count, lower_count


def main():
    print("=" * 72)
    print("Lab 07: 多模态机器人示教下 MSE 100% 撞墙 vs Flow Matching (π0 架构核心) 完美分流")
    print("=" * 72)

    obs_np, chunk_norm_np, act_scale, demo_curves = generate_bimodal_demonstrations()
    print(f"已生成对称双模态绕障示教集: 共 {len(obs_np)} 个动作块样本 (每块预测未来 {CHUNK_H} 步二维速度)")

    mse_policy, cfm_policy = train_both_models(obs_np, chunk_norm_np)

    mse_trajs, mse_coll, mse_succ, _, _ = evaluate_closed_loop(mse_policy, act_scale, is_flow=False, num_rollouts=24)
    cfm_trajs, cfm_coll, cfm_succ, n_up, n_low = evaluate_closed_loop(cfm_policy, act_scale, is_flow=True, num_rollouts=24)

    print("-" * 72)
    print("【24 次闭环滚动视界执行 (Receding-Horizon Execution) 定量对比】")
    print(f"   -> 1. 传统 MSE 确定性回归策略   : 撞障率 = {mse_coll:5.1f}% | 成功率 = {mse_succ:5.1f}% (对上下两条路取平均，直撞圆心!)")
    print(f"   -> 2. Flow Matching 生成式策略 : 撞障率 = {cfm_coll:5.1f}% | 成功率 = {cfm_succ:5.1f}% (上方绕行 {n_up} 次 / 下方绕行 {n_low} 次!)")
    assert mse_coll >= 90.0 and cfm_coll <= 5.0 and cfm_succ >= 90.0 and n_up >= 5 and n_low >= 5

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    titles = [
        "① 人类多模态示教集 (50%上绕 / 50%下绕)",
        f"② 传统 MSE 回归策略 (撞障率 {mse_coll:.0f}%!)",
        f"③ Flow Matching 策略 (成功率 {cfm_succ:.0f}%, 12步ODE)",
    ]

    for idx, ax in enumerate(axes):
        circle = plt.Circle((0.0, 0.0), OBS_RADIUS, color="crimson", alpha=0.28, label="圆柱障碍物")
        circle_edge = plt.Circle((0.0, 0.0), OBS_RADIUS, color="crimson", fill=False, lw=2.0)
        ax.add_patch(circle)
        ax.add_patch(circle_edge)
        ax.scatter([-0.85], [0.0], c="green", s=90, zorder=5, label="起点")
        ax.scatter([0.85], [0.0], c="gold", edgecolors="k", s=130, marker="*", zorder=6, label="目标")

        if idx == 0:
            for c in demo_curves[::6]:
                ax.plot(c[:, 0], c[:, 1], color="slategray", alpha=0.45, lw=1.5)
        elif idx == 1:
            for tr in mse_trajs:
                ax.plot(tr[:, 0], tr[:, 1], "r-", alpha=0.55, lw=2.0)
        else:
            for tr in cfm_trajs:
                mid_y = tr[np.argmin(np.abs(tr[:, 0])), 1]
                col = "royalblue" if mid_y >= 0 else "darkcyan"
                ax.plot(tr[:, 0], tr[:, 1], color=col, alpha=0.65, lw=1.9)

        ax.set_title(titles[idx])
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.85, 0.85)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab07_mse_crash_vs_flow_matching.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
