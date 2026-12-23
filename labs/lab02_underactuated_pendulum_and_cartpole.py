"""
Lab 02: 欠驱动单摆相图 + 小车倒立摆 (Cart-Pole) 能量塑形起摆与 LQR 漏斗稳摆
对应讲义: lectures/02_dynamics_underactuation_and_contact.md & lectures/03_lyapunov_lqr_and_energy_shaping.md
致敬经典: MIT 6.8210 Underactuated Robotics Chapters 2, 3 & 8

实验目标:
1. 绘制单摆完整相图与同宿轨道 (Homoclinic Orbit)，验证扭矩上限仅为静态重力矩 1/4 时，
   依靠 1 行能量塑形公式 u = -k_E * dtheta * (E - E_d) 往复泵入能量起摆至山顶，并无缝切入 LQR 钉死在 theta = pi!
2. 从零推导并仿真经典欠驱动系统 Cart-Pole (2 自由度 [x, theta]，仅小车有 1 个水平推力 u):
   - 在顶部不稳定平衡点自动线性化求 A, B，检验卡尔曼可控性矩阵满秩 rank(C) == 4；
   - 求解连续代数 Riccati 方程 (CARE) 获得最优 LQR 增益 K 与 Lyapunov 矩阵 S；
   - 实现全局能量塑形起摆 + Lyapunov 吸引域椭球 (x_bar^T S x_bar < rho) 自动切换稳摆!
"""

from pathlib import Path
import numpy as np
from scipy.linalg import solve_continuous_are
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def wrap_to_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def rk4_step(f, x: np.ndarray, u: float, dt: float) -> np.ndarray:
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# =====================================================================
# 实验 A: 扭矩严重受限单摆 (u_max = 0.25 * mgl) 能量塑形 + LQR 切换
# =====================================================================
class TorqueLimitedPendulum:
    def __init__(self, m=1.0, l=1.0, g=9.81, b=0.1):
        self.m, self.l, self.g, self.b = m, l, g, b
        self.u_max = 0.25 * m * g * l  # 注意：最大扭矩仅够把摆静态举到 arcsin(0.25) ≈ 14.5 度！

        # 在顶部倒立点 (theta = pi, dtheta = 0) 线性化:
        # theta = pi + d_th => sin(pi + d_th) ≈ -d_th => ml^2 dd_th + b d_dth - mgl d_th = u
        I = m * l * l
        self.A = np.array([[0.0, 1.0], [m * g * l / I, -b / I]])
        self.B = np.array([[0.0], [1.0 / I]])
        Q = np.diag([15.0, 2.0])
        R = np.array([[0.5]])
        self.S = solve_continuous_are(self.A, self.B, Q, R)
        self.K = np.linalg.solve(R, self.B.T @ self.S)  # shape (1, 2)

    def energy(self, x: np.ndarray) -> float:
        theta, dtheta = x
        return 0.5 * self.m * (self.l ** 2) * (dtheta ** 2) - self.m * self.g * self.l * np.cos(theta)

    def dynamics(self, x: np.ndarray, u: float) -> np.ndarray:
        theta, dtheta = x
        u_clipped = np.clip(u, -self.u_max, self.u_max)
        ddtheta = (u_clipped - self.b * dtheta - self.m * self.g * self.l * np.sin(theta)) / (self.m * self.l ** 2)
        return np.array([dtheta, ddtheta])

    def controller(self, x: np.ndarray):
        theta, dtheta = x
        err_top = np.array([wrap_to_pi(theta - np.pi), dtheta])
        lyap_val = float(err_top.T @ self.S @ err_top)

        # 若进入顶部 LQR 的李雅普诺夫吸引域漏斗，立即切换至 LQR!
        if lyap_val < 1.8:
            u = float((-self.K @ err_top).item())
            mode = 1  # LQR 模式
        else:
            E_desired = +self.m * self.g * self.l  # 顶部势能
            E_tilde = self.energy(x) - E_desired
            # 补偿阻尼损耗 + 能量塑形泵能；若处于最低点死点给微小启动脉冲
            if abs(wrap_to_pi(theta)) < 0.05 and abs(dtheta) < 0.05:
                u = 0.8 * self.u_max
            else:
                u = self.b * dtheta - 1.8 * dtheta * E_tilde
            mode = 0  # Energy Shaping 模式
        return np.clip(u, -self.u_max, self.u_max), mode


# =====================================================================
# 实验 B: 欠驱动小车倒立摆 Cart-Pole 操纵器方程、可控性与起摆稳摆
# =====================================================================
class UnderactuatedCartPole:
    """
    广义坐标 q = [x_c, theta]^T (theta = 0 自然下垂, theta = pi 垂直倒立向上)
    操纵器方程 M(q) ddq + C(q, dq) dq + g(q) = B u, 其中 B = [1, 0]^T (rank=1 < 2, 典型欠驱动!)
    """
    def __init__(self, mc=1.0, mp=0.3, l=0.5, g=9.81):
        self.mc, self.mp, self.l, self.g = mc, mp, l, g
        self.u_max = 18.0  # 水平最大推力 (N)

        # 在顶部平衡点 x* = [0, pi, 0, 0]^T 处解析线性化:
        # M(pi) = [[mc+mp, -mp*l], [-mp*l, mp*l^2]]
        # det(M(pi)) = mc * mp * l^2
        self.A = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, (mp * g) / mc, 0.0, 0.0],
            [0.0, ((mc + mp) * g) / (mc * l), 0.0, 0.0],
        ])
        self.B = np.array([
            [0.0],
            [0.0],
            [1.0 / mc],
            [1.0 / (mc * l)],
        ])

        # 检验卡尔曼可控性矩阵 C = [B, AB, A^2B, A^3B]
        self.C_kalman = np.hstack([np.linalg.matrix_power(self.A, i) @ self.B for i in range(4)])
        self.ctrl_rank = np.linalg.matrix_rank(self.C_kalman)

        # 采用 Bryson 法则设计 Q, R 并求解连续 Riccati 方程
        Q = np.diag([4.0, 45.0, 2.0, 6.0])
        R = np.array([[0.15]])
        self.S = solve_continuous_are(self.A, self.B, Q, R)
        self.K = np.linalg.solve(R, self.B.T @ self.S)

    def dynamics(self, state: np.ndarray, u: float) -> np.ndarray:
        xc, th, dxc, dth = state
        u = float(np.clip(u, -self.u_max, self.u_max))
        mc, mp, l, g = self.mc, self.mp, self.l, self.g
        s, c = np.sin(th), np.cos(th)

        # 显式构造对称正定质量矩阵 M(q) 与非线性科氏/重力项
        M = np.array([
            [mc + mp, mp * l * c],
            [mp * l * c, mp * (l ** 2)],
        ])
        rhs = np.array([
            u + mp * l * s * (dth ** 2),
            -mp * g * l * s,
        ])
        ddq = np.linalg.solve(M, rhs)
        return np.array([dxc, dth, ddq[0], ddq[1]])

    def pole_energy(self, th: float, dth: float) -> float:
        """摆杆关于铰链的相对机械能 (顶部静止时 E_d = +mp*g*l)."""
        return 0.5 * self.mp * (self.l ** 2) * (dth ** 2) - self.mp * self.g * self.l * np.cos(th)

    def controller(self, state: np.ndarray):
        xc, th, dxc, dth = state
        th_err = wrap_to_pi(th - np.pi)
        err = np.array([xc, th_err, dxc, dth])

        # 当角度误差 < 28 度且 Lyapunov 能量碗值落入吸引域时切入 LQR
        if abs(th_err) < 0.48 and float(err.T @ self.S @ err) < 35.0:
            u = float((-self.K @ err).item())
            mode = 1
        else:
            # 欠驱动 Cart-Pole 能量塑形 (Spong & Fantoni 经典公式):
            # 摆杆能量变化率 dE/dt = -mp * l * dth * cos(th) * ddxc
            # 令期望小车加速度 ddxc_d = k_E * E_tilde * dth * cos(th) - k_p * xc - k_d * dxc
            E_d = self.mp * self.g * self.l
            E_tilde = self.pole_energy(th, dth) - E_d
            if abs(wrap_to_pi(th)) < 0.05 and abs(dth) < 0.05:
                ddxc_d = 4.5  # 打破底部静止平衡死点
            else:
                ddxc_d = 3.8 * E_tilde * dth * np.cos(th) - 1.8 * xc - 2.4 * dxc
            # 部分反馈线性化求出产生 ddxc_d 所需的推力 u
            s, c = np.sin(th), np.cos(th)
            m_eff = self.mc + self.mp * (s ** 2)
            u = m_eff * ddxc_d - self.mp * self.l * s * (dth ** 2) - self.mp * self.g * s * c
            mode = 0
        return float(np.clip(u, -self.u_max, self.u_max)), mode


def main():
    print("=" * 72)
    print("Lab 02: MIT 欠驱动经典 — 相图同宿轨道、能量塑形起摆与 LQR 漏斗稳摆")
    print("=" * 72)

    # 1. 运行扭矩受限单摆起摆
    pend = TorqueLimitedPendulum()
    dt, T_pend = 0.01, 10.0
    steps_p = int(T_pend / dt)
    xp = np.array([0.0, 0.0])  # 从最低点彻底静止出发!
    p_hist, u_p_hist, mode_p_hist = np.zeros((steps_p, 2)), np.zeros(steps_p), np.zeros(steps_p)
    for k in range(steps_p):
        u, mode = pend.controller(xp)
        p_hist[k], u_p_hist[k], mode_p_hist[k] = xp, u, mode
        xp = rk4_step(pend.dynamics, xp, u, dt)

    final_pend_err = abs(wrap_to_pi(xp[0] - np.pi)) + abs(xp[1])
    print(f"[单摆验证通过] 最大可用扭矩仅为静态重力矩的 25% ({pend.u_max:.2f} N·m):")
    print(f"   -> 经往复泵能成功滑入同宿轨道并切入 LQR! 终端倒立误差: {final_pend_err:.2e}")
    assert final_pend_err < 1e-3

    # 2. 运行欠驱动小车倒立摆 Cart-Pole 起摆稳摆
    cp = UnderactuatedCartPole()
    print(f"[Cart-Pole 可控性验证] 自由度 n=2, 驱动数 m=1 (欠驱动), 卡尔曼可控性矩阵秩 rank(C) = {cp.ctrl_rank}/4")
    print(f"   -> 求得 LQR 最优反馈增益 K = {np.round(cp.K[0], 3)}")
    assert cp.ctrl_rank == 4

    T_cp = 9.0
    steps_c = int(T_cp / dt)
    xc_state = np.array([0.0, 0.0, 0.0, 0.0])  # 小车在原点，摆杆自然垂在正下方!
    cp_hist, u_cp_hist, mode_cp_hist = np.zeros((steps_c, 4)), np.zeros(steps_c), np.zeros(steps_c)
    for k in range(steps_c):
        u, mode = cp.controller(xc_state)
        cp_hist[k], u_cp_hist[k], mode_cp_hist[k] = xc_state, u, mode
        xc_state = rk4_step(cp.dynamics, xc_state, u, dt)

    final_cp_err = np.linalg.norm([xc_state[0], wrap_to_pi(xc_state[1] - np.pi), xc_state[2], xc_state[3]])
    switch_idx = int(np.argmax(mode_cp_hist == 1))
    print(f"[Cart-Pole 起摆验证通过] 在 t = {switch_idx * dt:.2f} s 自动切入 LQR 吸引域椭球!")
    print(f"   -> 终端状态误差 ||[x, θ-π, dx, dθ]|| = {final_cp_err:.2e}")
    assert final_cp_err < 1e-2 and switch_idx > 0

    # 3. 绘制相图与 Cart-Pole 完整轨迹图
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 子图 1: 单摆相图、同宿轨道分界线与能量塑形螺旋起摆轨迹
    ax = axes[0]
    th_grid = np.linspace(-1.4 * np.pi, 1.4 * np.pi, 180)
    dth_grid = np.linspace(-8.0, 8.0, 140)
    TH, DTH = np.meshgrid(th_grid, dth_grid)
    E_grid = 0.5 * pend.m * (pend.l ** 2) * (DTH ** 2) - pend.m * pend.g * pend.l * np.cos(TH)
    E_top = pend.m * pend.g * pend.l
    ax.contour(TH, DTH, E_grid, levels=14, colors="lightgray", linewidths=0.8)
    ax.contour(TH, DTH, E_grid, levels=[E_top], colors="darkorange", linewidths=2.0, linestyles="--")
    ax.plot(p_hist[:, 0], p_hist[:, 1], "b-", lw=2.0, label="能量塑形 -> LQR 轨迹")
    ax.scatter([0.0], [0.0], c="green", s=70, zorder=5, label="起点 (碗底 θ=0)")
    ax.scatter([-np.pi, np.pi], [0.0, 0.0], c="crimson", s=110, marker="*", zorder=6, label="目标鞍点 (θ=±π)")
    ax.set_xlim(-1.4 * np.pi, 1.4 * np.pi)
    ax.set_ylim(-8.0, 8.0)
    ax.set_title("单摆相图、同宿轨道(橙虚线)与受限扭矩起摆")
    ax.set_xlabel("角度 θ (rad)")
    ax.set_ylabel("角速度 dθ/dt (rad/s)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # 子图 2: Cart-Pole 小车位置与摆杆角度演化
    t_arr = np.arange(steps_c) * dt
    ax = axes[1]
    th_wrapped = np.array([wrap_to_pi(th) for th in cp_hist[:, 1]])
    ax.plot(t_arr, cp_hist[:, 0], "teal", lw=2.0, label="小车位置 x_c (m)")
    ax.plot(t_arr, th_wrapped, "crimson", lw=2.0, label="摆杆角度 θ (rad, ±π为倒立)")
    ax.axvline(switch_idx * dt, color="purple", ls="--", lw=1.6, label=f"切入 LQR (t={switch_idx*dt:.2f}s)")
    ax.axhline(np.pi, color="gray", ls=":", lw=1.0)
    ax.axhline(-np.pi, color="gray", ls=":", lw=1.0)
    ax.set_title("欠驱动 Cart-Pole 全局能量起摆与稳摆")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("位置 (m) / 角度 (rad)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # 子图 3: Cart-Pole 水平推力与控制模式切换
    ax = axes[2]
    ax.plot(t_arr, u_cp_hist, "navy", lw=1.8, label="小车推力 u (N)")
    ax.axvline(switch_idx * dt, color="purple", ls="--", lw=1.6, label="Lyapunov 吸引域交接点")
    ax.axhline(cp.u_max, color="r", ls=":", alpha=0.6, label="推力上限 ±18N")
    ax.axhline(-cp.u_max, color="r", ls=":", alpha=0.6)
    ax.set_title("控制输入 u(t)：借势往复泵能 -> 精细线性锁死")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("水平力 u (N)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab02_pendulum_and_cartpole_swingup.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
