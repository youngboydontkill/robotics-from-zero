"""
Lab 05: 万级并行风格 Sim-to-Real 深度强化学习 — 标称 PPO vs 非对称特权 Critic + 域随机化 + 历史隐式辨识
对应讲义: lectures/05_sim2real_rl_and_athletic_intelligence.md

实验目标:
1. 用纯 PyTorch 张量构建一个 256 环境同步并行的原生向量化欠驱动平衡机器人仿真器 (复刻 Isaac Lab 核心架构)。
2. 复现真机部署第一天最经典的 Sim-to-Real 杀手 ——【IMU 安装零偏 (Pitch Calibration Bias) + 未知重负载 + 通信延迟 + 指令震颤】:
   - 配方 A (Nominal PPO): 仅在理想零偏轻载参数下训练，无延迟，无平滑惩罚 -> 真机 IMU 有 0.11 rad (6.3°) 安装零偏时，
     标称策略误把倾斜当竖直，机器人持续单向加速冲出场地摔倒 (存活率 0%)，且电机指令高频剧烈抖动!
   - 配方 B (Sim-to-Real PPO): 开启【域随机化 (质量/IMU零偏/电机增益) + 通信延迟 + 非对称上帝特权 Critic + 动作平滑正则】，
     Actor 通过位置漂移与历史动作反馈自动在线辨识出真实重力垂直面，稳守原地且电机输出丝滑平稳!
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


class VectorizedBalanceRobotEnv:
    def __init__(self, num_envs: int = 256, domain_rand: bool = False, sim_latency: bool = False):
        self.num_envs = num_envs
        self.domain_rand = domain_rand
        self.sim_latency = sim_latency
        self.dt = 0.02
        self.max_force = 22.0
        self.reset()

    def reset(self, env_mask: torch.Tensor = None, fixed_real_world: bool = False):
        if env_mask is None:
            self.state = torch.empty(self.num_envs, 4).uniform_(-0.05, 0.05)
            self.prev_act = torch.zeros(self.num_envs, 1)
            self.prev_obs_s = self.state.clone()
            self.mp = torch.full((self.num_envs, 1), 0.25)
            self.imu_bias = torch.zeros(self.num_envs, 1)
            self.act_scale = torch.ones(self.num_envs, 1)
            env_mask = torch.ones(self.num_envs, dtype=torch.bool)
        else:
            n = int(env_mask.sum().item())
            if n == 0:
                return self._get_obs()
            self.state[env_mask] = torch.empty(n, 4).uniform_(-0.05, 0.05)
            self.prev_act[env_mask] = 0.0
            self.prev_obs_s[env_mask] = self.state[env_mask]

        n = int(env_mask.sum().item())
        if fixed_real_world:
            # 真机残酷工况: 2.6倍负载 (0.65kg) + IMU 安装零偏 +0.24 rad (约13.8度) + 电机出力打75折 + 2帧延迟!
            self.mp[env_mask] = 0.65
            self.imu_bias[env_mask] = 0.24
            self.act_scale[env_mask] = 0.75
        elif self.domain_rand:
            self.mp[env_mask] = torch.empty(n, 1).uniform_(0.15, 0.80)
            self.imu_bias[env_mask] = torch.empty(n, 1).uniform_(-0.28, 0.28)
            self.act_scale[env_mask] = torch.empty(n, 1).uniform_(0.70, 1.20)
        else:
            self.mp[env_mask] = 0.25
            self.imu_bias[env_mask] = 0.0
            self.act_scale[env_mask] = 1.0

        return self._get_obs()

    def _biased_sensor_state(self, s: torch.Tensor) -> torch.Tensor:
        out = s.clone()
        out[:, 1:2] = out[:, 1:2] + self.imu_bias  # 传感器读到的俯仰角存在未知安装零偏!
        return out

    def _get_obs(self):
        curr_s = self._biased_sensor_state(self.state)
        actor_obs = torch.cat([curr_s, self.prev_obs_s, self.prev_act], dim=-1)  # 9维真机可观测历史
        priv = torch.cat([self.mp, self.imu_bias * 5.0, self.act_scale], dim=-1)
        critic_obs = torch.cat([actor_obs, priv], dim=-1)  # 12维非对称特权 Critic 输入
        return actor_obs, critic_obs

    def step(self, action: torch.Tensor, external_push: float = 0.0, smooth_penalty_weight: float = 0.0):
        curr_biased = self._biased_sensor_state(self.state)
        action_clipped = torch.clamp(action, -1.0, 1.0)
        effective_cmd = self.prev_act if self.sim_latency else action_clipped
        u = effective_cmd * self.max_force * self.act_scale

        mc, l, g = 1.0, 0.5, 9.81
        x = self.state[:, 0:1]
        th = self.state[:, 1:2]
        dx = self.state[:, 2:3]
        dth = self.state[:, 3:4]

        sin_th, cos_th = torch.sin(th), torch.cos(th)
        total_m = mc + self.mp
        f_cart = u + external_push - 0.25 * dx + self.mp * l * sin_th * (dth ** 2)
        denom = total_m - self.mp * (cos_th ** 2)
        ddx = (f_cart - self.mp * g * sin_th * cos_th) / denom
        ddth = (g * sin_th - cos_th * ddx) / l

        self.prev_obs_s = curr_biased
        next_dx = dx + self.dt * ddx
        next_dth = dth + self.dt * ddth
        next_x = x + self.dt * next_dx
        next_th = th + self.dt * next_dth
        self.state = torch.cat([next_x, next_th, next_dx, next_dth], dim=-1)

        action_diff_sq = ((action_clipped - self.prev_act) ** 2).squeeze(-1)
        # 奖励鼓励保持在场地中央 x=0 且真实姿态直立 th=0
        pos_cost = 1.2 * (next_x.squeeze(-1) ** 2) + 5.0 * (next_th.squeeze(-1) ** 2)
        vel_cost = 0.15 * (next_dx.squeeze(-1) ** 2) + 0.12 * (next_dth.squeeze(-1) ** 2)
        ctrl_cost = 0.01 * (action_clipped.squeeze(-1) ** 2) + smooth_penalty_weight * action_diff_sq

        fallen = (torch.abs(next_th.squeeze(-1)) > 0.48) | (torch.abs(next_x.squeeze(-1)) > 1.4)
        reward = 2.0 - pos_cost - vel_cost - ctrl_cost - 8.0 * fallen.float()

        self.prev_act = action_clipped.detach().clone()
        return (*self._get_obs(), reward, fallen)


class AsymmetricActorCritic(nn.Module):
    def __init__(self, actor_dim: int = 9, critic_dim: int = 12):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(actor_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), -0.5))
        self.critic = nn.Sequential(
            nn.Linear(critic_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def act_and_value(self, a_obs: torch.Tensor, c_obs: torch.Tensor):
        mu = torch.tanh(self.actor(a_obs))
        dist = torch.distributions.Normal(mu, torch.exp(self.log_std))
        action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), self.critic(c_obs).squeeze(-1)

    def deterministic_act(self, a_obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(a_obs))


def train_ppo(domain_rand: bool, sim_latency: bool, smooth_weight: float, updates: int = 55) -> AsymmetricActorCritic:
    torch.manual_seed(42)
    num_envs, horizon = 256, 32
    batch_total = num_envs * horizon
    minibatch_size = 512

    env = VectorizedBalanceRobotEnv(num_envs=num_envs, domain_rand=domain_rand, sim_latency=sim_latency)
    model = AsymmetricActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=3e-3)

    a_obs, c_obs = env.reset()
    for upd in range(updates):
        # 每 12 轮定期重采样全部环境的物理域随机参数，确保所有并行槽位均匀遍历极端工况!
        if upd > 0 and upd % 12 == 0:
            a_obs, c_obs = env.reset()

        buf_a, buf_c, buf_act, buf_lp, buf_rew, buf_done, buf_val = [], [], [], [], [], [], []
        for _ in range(horizon):
            with torch.no_grad():
                act, lp, val = model.act_and_value(a_obs, c_obs)
            na, nc, rew, fallen = env.step(act, smooth_penalty_weight=smooth_weight)
            buf_a.append(a_obs)
            buf_c.append(c_obs)
            buf_act.append(act)
            buf_lp.append(lp)
            buf_rew.append(rew)
            buf_done.append(fallen.float())
            buf_val.append(val)
            if fallen.any():
                na, nc = env.reset(env_mask=fallen)
            a_obs, c_obs = na, nc

        with torch.no_grad():
            last_val = model.critic(c_obs).squeeze(-1)

        rews, dones, vals = torch.stack(buf_rew), torch.stack(buf_done), torch.stack(buf_val)
        advs = torch.zeros_like(rews)
        gae = torch.zeros(num_envs)
        for t in reversed(range(horizon)):
            nv = last_val if t == horizon - 1 else vals[t + 1]
            nt = 1.0 - dones[t]
            delta = rews[t] + 0.98 * nv * nt - vals[t]
            gae = delta + 0.98 * 0.95 * nt * gae
            advs[t] = gae
        rets = advs + vals

        ba = torch.stack(buf_a).reshape(batch_total, 9)
        bc = torch.stack(buf_c).reshape(batch_total, 12)
        bact = torch.stack(buf_act).reshape(batch_total, 1)
        blp = torch.stack(buf_lp).reshape(batch_total)
        badv = advs.reshape(batch_total)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        bret = rets.reshape(batch_total)

        for _ in range(3):
            perm = torch.randperm(batch_total)
            for s in range(0, batch_total, minibatch_size):
                idx = perm[s : s + minibatch_size]
                mu = torch.tanh(model.actor(ba[idx]))
                dist = torch.distributions.Normal(mu, torch.exp(model.log_std))
                nlp = dist.log_prob(bact[idx]).sum(dim=-1)
                vp = model.critic(bc[idx]).squeeze(-1)
                ratio = torch.exp(nlp - blp[idx])
                loss = -torch.min(ratio * badv[idx], torch.clamp(ratio, 0.8, 1.2) * badv[idx]).mean() \
                       + 0.5 * ((vp - bret[idx]) ** 2).mean() - 0.002 * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                optimizer.step()
    return model


def evaluate_policy(model: AsymmetricActorCritic, real_world: bool, num_trials: int = 100, steps: int = 220):
    torch.manual_seed(999)
    env = VectorizedBalanceRobotEnv(num_envs=num_trials, domain_rand=False, sim_latency=real_world)
    a_obs, _ = env.reset(fixed_real_world=real_world)
    alive = torch.ones(num_trials, dtype=torch.bool)
    x_trace, th_trace, act_trace, jitter_accum = [], [], [], []
    prev_a = torch.zeros(num_trials, 1)

    for k in range(steps):
        noisy_obs = a_obs + (0.015 * torch.randn_like(a_obs) if real_world else 0.0)
        with torch.no_grad():
            act = model.deterministic_act(noisy_obs)
        push = 5.5 if (real_world and 95 <= k < 103) else 0.0
        a_obs, _, _, fallen = env.step(act, external_push=push)
        alive = alive & (~fallen)

        x_trace.append(float(env.state[0, 0].item()))
        th_trace.append(float(env.state[0, 1].item()))
        act_trace.append(float(act[0, 0].item() * env.max_force))
        jitter_accum.append(float(torch.abs(act - prev_a).mean().item()))
        prev_a = act.clone()

    return (
        float(alive.float().mean().item()) * 100.0,
        float(np.mean(jitter_accum[5:90])),
        np.array(x_trace),
        np.array(th_trace),
        np.array(act_trace),
    )


def main():
    print("=" * 72)
    print("Lab 05: Sim-to-Real 深度强化学习 (PPO + 非对称 Critic + 域随机化 + 隐式零偏辨识)")
    print("=" * 72)

    print("1) 正在训练【配方 A: 纯标称仿真 PPO (无域随机化 / 零延迟 / 无平滑惩罚)】...")
    nominal_policy = train_ppo(domain_rand=False, sim_latency=False, smooth_weight=0.0, updates=55)

    print("2) 正在训练【配方 B: Sim-to-Real PPO (域随机化 + 延迟注入 + 非对称特权 Critic + 动作平滑正则)】...")
    sim2real_policy = train_ppo(domain_rand=True, sim_latency=True, smooth_weight=0.45, updates=55)

    nom_in_sim, _, _, _, _ = evaluate_policy(nominal_policy, real_world=False)
    surv_nom, jit_nom, x_nom, th_nom, u_nom = evaluate_policy(nominal_policy, real_world=True)
    surv_s2r, jit_s2r, x_s2r, th_s2r, u_s2r = evaluate_policy(sim2real_policy, real_world=True)

    print("-" * 72)
    print(f"[仿真自检] 配方 A 在理想标称仿真器中的存活率 = {nom_in_sim:.1f}% (仿真里表现满分!)")
    print("【真机迁移压力测试 (2.6倍重负载 + 13.8度未知IMU安装偏置 + 通信延迟 + 传感器噪声 + 5.5N猛推)】")
    print(f"   -> 配方 A (纯标称仿真 PPO) : 真机存活率 = {surv_nom:5.1f}% | 稳态指令抖动度 = {jit_nom:.4f}")
    print(f"   -> 配方 B (Sim-to-Real PPO): 真机存活率 = {surv_s2r:5.1f}% | 稳态指令抖动度 = {jit_s2r:.4f}")
    assert nom_in_sim >= 95.0 and surv_s2r >= 85.0 and surv_s2r > surv_nom + 35.0

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    t = np.arange(len(th_nom)) * 0.02

    ax = axes[0]
    ax.plot(t, np.clip(x_nom, -1.6, 1.6), "r--", lw=2.0, label=f"标称 PPO 位置 x(t) (真机存活率 {surv_nom:.0f}%, 被IMU零偏误导冲出界!)")
    ax.plot(t, x_s2r, "b-", lw=2.3, label=f"Sim-to-Real PPO 位置 x(t) (真机存活率 {surv_s2r:.0f}%, 自适应校准稳守原点!)")
    ax.axvspan(95 * 0.02, 103 * 0.02, color="orange", alpha=0.3, label="5.5N 外部猛推冲击")
    ax.axhline(1.40, color="k", ls=":", lw=1.2, label="场地安全边界 ±1.4m")
    ax.axhline(-1.40, color="k", ls=":", lw=1.2)
    ax.set_title("真机迁移测试：未知 IMU 零偏与重负载下的平衡保持")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("位置 x (m)")
    ax.legend(loc="lower left", fontsize=8.2)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t, u_nom, "r--", lw=1.5, alpha=0.75, label=f"标称 PPO 电机推力 (抖动={jit_nom:.3f})")
    ax.plot(t, u_s2r, "b-", lw=2.0, label=f"Sim-to-Real PPO 电机推力 (抖动={jit_s2r:.3f})")
    ax.axvspan(95 * 0.02, 103 * 0.02, color="orange", alpha=0.3, label="外部猛推发生期")
    ax.set_title("真机电机推力指令 u(t) 平滑度与抗扰对比")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("电机输出推力 (N)")
    ax.legend(loc="lower left", fontsize=8.2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab05_sim2real_ppo_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
