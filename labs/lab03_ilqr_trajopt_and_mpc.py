"""
Lab 03: 从零手写非线性轨迹优化 iLQR (Iterative LQR) 与在线抗干扰滚动 MPC
对应讲义: lectures/04_trajopt_mpc_and_hybrid_locomotion.md

实验目标:
1. 不依赖任何外部优化器，用纯 NumPy 完整实现 iLQR 的前后向交替算法:
   - 沿着非线性轨迹自动做局部线性化 (A_k, B_k)；
   - 后向时变 Riccati 递推求开环修正步 d_k 与局部反馈增益 K_k (含 Levenberg-Marquardt 正则)；
   - 正向非线性 Rollout + Armijo 回溯线搜索，将完全静止下垂的系统自动规划出最优起摆轨迹！
2. 对比【开环执行轨迹优化结果】vs【在线滚动模型预测控制 (Receding-Horizon MPC)】：
   当 t = 1.5s 突然遭遇一记猛烈的外力踹击扰动时，开环轨迹彻底翻车，而在线热启动 MPC 实时重规划救回平衡！
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# 1. 受控非线性动力学模型 (带扭矩软限幅的倒立摆离散 RK2 模型)
# =====================================================================
DT = 0.04
M, L, G, B_DAMP = 1.0, 1.0, 9.81, 0.08
U_LIMIT = 5.0  # 最大扭矩 5.0 N·m < mgl = 9.81 N·m (无法静态硬举过水平线，iLQR 必须自己悟出先反方向借力蓄能!)


def step_dynamics(x: np.ndarray, u: np.ndarray, dt: float = DT) -> np.ndarray:
    """中点法 (RK2) 离散化非线性动力学 x_{k+1} = f_d(x_k, u_k)."""
    def f_cont(s, tau):
        th, dth = s[0], s[1]
        ddth = (tau - B_DAMP * dth - M * G * L * np.sin(th)) / (M * L * L)
        return np.array([dth, ddth])

    tau = float(U_LIMIT * np.tanh(u[0] / U_LIMIT))  # 光滑可微扭矩饱和限制!
    k1 = f_cont(x, tau)
    k2 = f_cont(x + 0.5 * dt * k1, tau)
    return x + dt * k2


def linearize_dynamics(x: np.ndarray, u: np.ndarray, eps: float = 1e-5):
    """中心差分求局部雅可比 A_k = df/dx (2x2), B_k = df/du (2x1)."""
    A = np.zeros((2, 2))
    B = np.zeros((2, 1))
    for i in range(2):
        dx = np.zeros(2)
        dx[i] = eps
        A[:, i] = (step_dynamics(x + dx, u) - step_dynamics(x - dx, u)) / (2.0 * eps)
    du = np.array([eps])
    B[:, 0] = (step_dynamics(x, u + du) - step_dynamics(x, u - du)) / (2.0 * eps)
    return A, B


# =====================================================================
# 2. 代价函数与从零手写 iLQR 核心求解器
# =====================================================================
X_GOAL = np.array([np.pi, 0.0])
Q_STAGE = np.diag([18.0, 2.0]) * DT
R_STAGE = np.array([[0.06]]) * DT
Q_TERM = np.diag([160.0, 30.0])


def trajectory_cost(xs: np.ndarray, us: np.ndarray) -> float:
    cost = 0.0
    for k in range(len(us)):
        dx = xs[k] - X_GOAL
        cost += 0.5 * float(dx.T @ Q_STAGE @ dx + us[k].T @ R_STAGE @ us[k])
    dxN = xs[-1] - X_GOAL
    cost += 0.5 * float(dxN.T @ Q_TERM @ dxN)
    return cost


def solve_ilqr(x0: np.ndarray, u_init: np.ndarray, max_iters: int = 35, tol: float = 1e-4):
    """
    手写完整 iLQR 求解器 (Backward Riccati Pass + Forward Line-Search Rollout).
    """
    N = len(u_init)
    us = u_init.copy()
    xs = np.zeros((N + 1, 2))
    xs[0] = x0.copy()
    for k in range(N):
        xs[k + 1] = step_dynamics(xs[k], us[k])

    cost_history = [trajectory_cost(xs, us)]
    reg = 1e-3  # Levenberg-Marquardt 正则阻尼
    Ks = np.zeros((N, 1, 2))
    ds = np.zeros((N, 1))

    for _ in range(max_iters):
        # 1) 后向传播 (Backward Pass)
        dxN = xs[-1] - X_GOAL
        v = Q_TERM @ dxN
        V = Q_TERM.copy()

        for k in range(N - 1, -1, -1):
            A, B = linearize_dynamics(xs[k], us[k])
            dx = xs[k] - X_GOAL
            lx = Q_STAGE @ dx
            lu = R_STAGE @ us[k]

            Qx = lx + A.T @ v
            Qu = lu + B.T @ v
            Qxx = Q_STAGE + A.T @ V @ A
            Quu = R_STAGE + B.T @ V @ B + reg * np.eye(1)
            Qux = B.T @ V @ A

            d_k = -np.linalg.solve(Quu, Qu)
            K_k = -np.linalg.solve(Quu, Qux)
            ds[k], Ks[k] = d_k, K_k

            # 更新上一时刻价值函数的梯度与海森矩阵
            v = Qx + K_k.T @ Quu @ d_k + K_k.T @ Qu + Qux.T @ d_k
            V = Qxx + K_k.T @ Quu @ K_k + K_k.T @ Qux + Qux.T @ K_k

        # 2) 正向非线性回滚与线搜索 (Forward Pass with Backtracking Line Search)
        accepted = False
        prev_cost = cost_history[-1]
        for alpha in [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]:
            xs_new = np.zeros_like(xs)
            us_new = np.zeros_like(us)
            xs_new[0] = x0.copy()
            for k in range(N):
                us_new[k] = us[k] + alpha * ds[k] + Ks[k] @ (xs_new[k] - xs[k])
                xs_new[k + 1] = step_dynamics(xs_new[k], us_new[k])
            new_cost = trajectory_cost(xs_new, us_new)
            if new_cost < prev_cost:
                xs, us = xs_new, us_new
                cost_history.append(new_cost)
                reg = max(reg * 0.7, 1e-6)
                accepted = True
                break

        if not accepted:
            reg *= 5.0
            if reg > 1e4:
                break
        elif abs(prev_cost - cost_history[-1]) < tol:
            break

    return xs, us, Ks, np.array(cost_history)


def main():
    print("=" * 72)
    print("Lab 03: 从零手写 iLQR 轨迹优化与在线抗踹滚动模型预测控制 (MPC)")
    print("=" * 72)

    # 阶段 1: 离线 iLQR 从零猜测自动发现 90 步“反向借力起摆”至山顶 (θ=π, dθ=0) 的最优轨迹!
    N_swing = 90
    N_hold = 45
    N_total = N_swing + N_hold
    x0 = np.array([0.0, 0.0])
    u_guess = np.full((N_swing, 1), 0.1)
    xs_swing, us_swing, Ks_swing, costs = solve_ilqr(x0, u_guess, max_iters=55)

    # 构造无扰动标称全轨迹 (前 90 步起摆，后 45 步用终端 LQR 增益微调配平在山顶 π)
    us_opt = np.zeros((N_total, 1))
    xs_opt = np.zeros((N_total + 1, 2))
    xs_opt[0] = x0.copy()
    for k in range(N_total):
        if k < N_swing:
            us_opt[k] = us_swing[k]
        else:
            us_opt[k] = Ks_swing[-1] @ (xs_opt[k] - X_GOAL)
        xs_opt[k + 1] = step_dynamics(xs_opt[k], us_opt[k])

    applied_torques = U_LIMIT * np.tanh(us_opt[:, 0] / U_LIMIT)
    min_torque = np.min(applied_torques)
    print(f"[验证 1 通过] iLQR 在 {len(costs)-1} 次迭代内将总代价从 {costs[0]:.1f} 降至 {costs[-1]:.2f}!")
    print(f"   -> 扭矩受限于 ±{U_LIMIT:.1f} N·m (< mgl={M*G*L:.2f} N·m)，iLQR 自动涌现反向摆动借力 (最小反向扭矩 {min_torque:.2f} N·m)!")
    print(f"   -> 起摆抵达状态 (t=3.6s): θ = {xs_swing[-1, 0]:.4f} rad (目标 π={np.pi:.4f}), dθ = {xs_swing[-1, 1]:.4f} rad/s")
    assert min_torque < -1.0
    assert np.linalg.norm(xs_swing[-1] - X_GOAL) < 0.08

    # 阶段 2: 突发冲击扰动下的生死对决 — 开环轨迹 vs 在线滚动 MPC
    # 在第 k = 90 步 (t = 3.60s, 摆杆刚稳稳站上倒立最高点 θ≈3.14!) 突然遭遇一记猛踹: 角速度突变 -1.15 rad/s!
    kick_step = 90
    kick_impulse = np.array([0.0, -1.15])

    # A) 纯开环执行离线最优控制序列 us_opt
    xs_open = np.zeros((N_total + 1, 2))
    xs_open[0] = x0.copy()
    for k in range(N_total):
        curr = xs_open[k] + (kick_impulse if k == kick_step else 0.0)
        xs_open[k] = curr
        xs_open[k + 1] = step_dynamics(curr, us_opt[k])

    # B) 在线滚动视界 MPC (预测视界 H = 25 步 = 1.0s，遇踹后每帧根据传感器最新状态实时求解非线性 iLQR!)
    H_mpc = 25
    xs_mpc = np.zeros((N_total + 1, 2))
    us_mpc_applied = np.zeros(N_total)
    xs_mpc[0] = x0.copy()
    u_warm = np.zeros((H_mpc, 1))

    for k in range(N_total):
        curr = xs_mpc[k] + (kick_impulse if k == kick_step else 0.0)
        xs_mpc[k] = curr
        if k < kick_step:
            u0 = us_opt[k]
        else:
            iters = 20 if k == kick_step else 5
            _, u_plan, _, _ = solve_ilqr(curr, u_warm, max_iters=iters)
            u0 = u_plan[0]
            u_warm = np.clip(np.vstack([u_plan[1:], np.zeros((1, 1))]), -0.85 * U_LIMIT, 0.85 * U_LIMIT)
        us_mpc_applied[k] = U_LIMIT * np.tanh(u0[0] / U_LIMIT)
        xs_mpc[k + 1] = step_dynamics(curr, u0)

    open_err = abs(xs_open[-1, 0] - np.pi)
    mpc_err = np.linalg.norm(xs_mpc[-1] - X_GOAL)
    print(f"[验证 2 通过] t = {kick_step*DT:.2f}s 在倒立最高点遭遇 -1.15 rad/s 猛踹冲击后:")
    print(f"   -> 开环执行离线剧本: 鞍点指数发散跌落山顶，终端误差 = {open_err:.3f} rad")
    print(f"   -> 在线滚动 MPC (热启动实时重规划): 迅速反推救回平衡，终端误差 = {mpc_err:.4f}!")
    assert open_err > 1.0 and mpc_err < 0.1

    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    t_x = np.arange(N_total + 1) * DT
    t_u = np.arange(N_total) * DT

    ax = axes[0]
    ax.semilogy(costs, "o-", color="darkslateblue", lw=2.0)
    ax.set_title("iLQR 总代价函数极速收敛曲线")
    ax.set_xlabel("iLQR 前后向迭代次数")
    ax.set_ylabel("总代价 J (对数坐标)")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    ax.plot(t_x, xs_opt[:, 0], "g:", lw=2.0, label="无扰动离线 iLQR 标称轨迹")
    ax.plot(t_x, xs_open[:, 0], "r--", lw=2.0, label="遭遇冲击后：开环执行 (翻车跌落)")
    ax.plot(t_x, xs_mpc[:, 0], "b-", lw=2.3, label="遭遇冲击后：在线滚动 MPC (成功自救!)")
    ax.axvline(kick_step * DT, color="orange", lw=1.8, ls="-.", label="外力猛踹时刻")
    ax.axhline(np.pi, color="gray", ls=":", lw=1.0)
    ax.set_title("开环轨迹 vs 在线滚动 MPC 抗干扰对比")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("摆角 θ (rad)")
    ax.legend(loc="lower right", fontsize=8.3)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(t_u, applied_torques, "g--", lw=1.8, alpha=0.8, label="离线标称扭矩")
    ax.plot(t_u, us_mpc_applied, "b-", lw=2.0, label="在线 MPC 实时抗扰扭矩")
    ax.axvline(kick_step * DT, color="orange", lw=1.8, ls="-.", label="冲击发生点")
    ax.axhline(U_LIMIT, color="r", ls=":", alpha=0.6)
    ax.axhline(-U_LIMIT, color="r", ls=":", alpha=0.6, label=f"扭矩硬上限 ±{U_LIMIT} N·m")
    ax.set_title("电机实际输出扭矩 (自动发现反向蓄能与抗踹)")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("扭矩 τ (N·m)")
    ax.legend(loc="lower right", fontsize=8.3)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab03_ilqr_and_mpc_recovery.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
