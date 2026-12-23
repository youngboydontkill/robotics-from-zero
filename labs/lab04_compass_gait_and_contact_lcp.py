"""
Lab 04: 足式混杂动力学 (轮缘轮 Rimless Wheel 被动行走极限环) 与接触摩擦锥互补求解
对应讲义: lectures/02_dynamics_underactuation_and_contact.md & lectures/04_trajopt_mpc_and_hybrid_locomotion.md
致敬经典: MIT 6.8210 Underactuated Robotics Chapter 4 (Simple Models of Walking)

实验目标:
1. 仿真全身 0 个电机、0 块电池的被动行走模型 (Rimless Wheel):
   - 连续支撑相 (倒立摆重力翻转 ODE) + 离散碰撞映射 (角动量守恒 dtheta^+ = cos(2*alpha) * dtheta^-)；
   - 验证无论初始推得偏快还是偏慢，系统都会自动收敛到同一条稳定的周期行走【极限环 (Limit Cycle)】!
   - 绘制庞加莱返回映射 (Poincaré Return Map) 并验证不动点斜率 |dP/dw| = cos^2(2*alpha) < 1。
2. 手写接触力学【法向互补 + 库仑摩擦锥投影】求解器 (PGD / LCP 原理)，直观理解粘滞 (Stick) 与滑移 (Slip) 边界!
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
# 1. MIT 经典轮缘轮 (Rimless Wheel) 混杂动力系统仿真
# =====================================================================
class RimlessWheelWalker:
    """
    8 根辐条的轮缘轮 (半夹角 alpha = pi/8 = 22.5 度)，置于倾角 gamma = 0.14 rad (约 8 度) 的斜坡上.
    theta 定义为当前着地支撑腿相对于竖直向上方向的顺时针倾角:
      - 刚触地瞬间: theta = gamma - alpha
      - 下一条腿触地碰撞触发面 (Guard): theta = gamma + alpha
    """
    def __init__(self, l=1.0, g=9.81, alpha=np.pi / 8.0, gamma=0.14):
        self.l, self.g, self.alpha, self.gamma = l, g, alpha, gamma

    def theoretical_poincare_map(self, omega_plus: np.ndarray) -> np.ndarray:
        """
        解析庞加莱映射: 输入第 n 步刚触地后的角速度 w_n^+，输出第 n+1 步刚触地后的角速度 w_{n+1}^+.
        能量增加: ΔU = 2 * m * g * l * sin(alpha) * sin(gamma)
        碰撞衰减: w_{n+1}^+ = cos(2*alpha) * sqrt( (w_n^+)^2 + (4*g/l)*sin(alpha)*sin(gamma) )
        """
        # 翻越最高点 theta = 0 所需的最小临界初速度
        E_barrier = 2.0 * (self.g / self.l) * (1.0 - np.cos(self.gamma - self.alpha))
        out = np.zeros_like(omega_plus)
        for i, w in enumerate(omega_plus):
            if w ** 2 <= E_barrier:
                out[i] = 0.0  # 动能不足翻过山顶，跌回原地停止
            else:
                w_minus_sq = w ** 2 + (4.0 * self.g / self.l) * np.sin(self.alpha) * np.sin(self.gamma)
                out[i] = np.cos(2.0 * self.alpha) * np.sqrt(w_minus_sq)
        return out

    def theoretical_fixed_point(self) -> float:
        """解析稳态极限环触地后角速度 w^* (满足能量注入 == 碰撞损耗)."""
        num = (4.0 * self.g / self.l) * np.sin(self.alpha) * np.sin(self.gamma) * (np.cos(2.0 * self.alpha) ** 2)
        den = 1.0 - (np.cos(2.0 * self.alpha) ** 2)
        return float(np.sqrt(num / den))

    def simulate_hybrid_trajectory(self, omega0: float, num_steps: int = 10, dt: float = 0.001):
        """步进仿真混杂 ODE + 碰撞事件检测与状态重置 (Reset Map)."""
        theta = self.gamma - self.alpha
        omega = omega0
        th_hist, om_hist = [theta], [omega]
        post_impact_omegas = [omega0]
        impacts = []

        steps_taken = 0
        max_ticks = 40000
        for _ in range(max_ticks):
            if steps_taken >= num_steps:
                break
            # RK4 积分倒立摆方程 ddtheta = (g / l) * sin(theta)
            f = lambda s: np.array([s[1], (self.g / self.l) * np.sin(s[0])])
            s = np.array([theta, omega])
            k1 = f(s)
            k2 = f(s + 0.5 * dt * k1)
            k3 = f(s + 0.5 * dt * k2)
            k4 = f(s + dt * k3)
            s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            # 检测碰撞触发面 Guard: theta >= gamma + alpha 且 omega > 0
            if s_next[0] >= self.gamma + self.alpha and s_next[1] > 0:
                # 线性插值精确命中碰撞面
                frac = (self.gamma + self.alpha - s[0]) / (s_next[0] - s[0] + 1e-12)
                omega_minus = s[1] + frac * (s_next[1] - s[1])
                th_hist.append(self.gamma + self.alpha)
                om_hist.append(omega_minus)

                # 离散碰撞跳跃映射 (Impact Reset Map): 换新支撑腿 + 角动量守恒衰减
                theta = self.gamma - self.alpha
                omega = omega_minus * np.cos(2.0 * self.alpha)
                impacts.append((self.gamma + self.alpha, omega_minus, theta, omega))
                post_impact_omegas.append(omega)
                steps_taken += 1
            else:
                theta, omega = s_next[0], s_next[1]

            th_hist.append(theta)
            om_hist.append(omega)

        return np.array(th_hist), np.array(om_hist), np.array(post_impact_omegas), impacts


# =====================================================================
# 2. 刚体接触互补与库仑摩擦锥求解 (Contact LCP / Cone Projection)
# =====================================================================
def solve_2d_contact_impulse(mass: float, v_free: np.ndarray, gap: float, dt: float, mu: float):
    """
    质点在二维平面 (切向 x, 法向 z) 靠近地面:
      1) 法向互补条件: 0 <= gap_next ⊥ lambda_n >= 0, 其中 gap_next = gap + dt * (v_free_z + lambda_n / m)
      2) 库仑摩擦锥与最大耗散原理: |lambda_t| <= mu * lambda_n, 尽量抵消切向速度 v_next_x!
    返回接触冲量 [lambda_t, lambda_n] 与接触后速度 v_next, 以及接触状态 ('悬空 Free' / '静摩擦粘滞 Stick' / '动摩擦滑移 Slip').
    """
    vx, vz = v_free
    pred_gap = gap + dt * vz
    if pred_gap >= 0.0:
        return np.zeros(2), v_free.copy(), "Free"

    # 发生接触穿透趋势 -> 法向互补激活 gap_next = 0 => lambda_n > 0
    lambda_n = -mass * (vz + gap / dt)

    # 假定完全粘滞静止 (v_next_x = 0) 所需的切向摩擦冲量
    lambda_t_stick = -mass * vx
    max_friction = mu * lambda_n

    if abs(lambda_t_stick) <= max_friction:
        lambda_t = lambda_t_stick
        mode = "Stick"
    else:
        # 超出摩擦锥边界 -> 投影到摩擦锥表面，发生动摩擦滑移!
        lambda_t = np.clip(lambda_t_stick, -max_friction, max_friction)
        mode = "Slip"

    impulse = np.array([lambda_t, lambda_n])
    v_next = v_free + impulse / mass
    return impulse, v_next, mode


def main():
    print("=" * 72)
    print("Lab 04: 被动行走混杂极限环 (Rimless Wheel) 与接触摩擦锥互补验证")
    print("=" * 72)

    walker = RimlessWheelWalker()
    w_star = walker.theoretical_fixed_point()
    eigenval = np.cos(2.0 * walker.alpha) ** 2  # Poincaré 不动点处导数严格等于 cos^2(2*alpha)!

    # 从两个截然不同的初速度出发 (一个偏慢 1.15 rad/s，一个太快 2.80 rad/s)
    th_slow, om_slow, post_slow, _ = walker.simulate_hybrid_trajectory(omega0=1.15, num_steps=12)
    th_fast, om_fast, post_fast, _ = walker.simulate_hybrid_trajectory(omega0=2.80, num_steps=12)

    print(f"[验证 1 通过] 全身 0 电机的轮缘轮被动行走极限环收敛:")
    print(f"   -> 理论庞加莱不动点稳态触地角速度 ω* = {w_star:.4f} rad/s, 特征值 |dP/dω| = {eigenval:.4f} < 1 (指数稳定!)")
    print(f"   -> 偏慢初速度 (1.15 rad/s) 走 12 步后收敛至: {post_slow[-1]:.4f} rad/s")
    print(f"   -> 偏快初速度 (2.80 rad/s) 走 12 步后收敛至: {post_fast[-1]:.4f} rad/s")
    assert abs(post_slow[-1] - w_star) < 1e-2 and abs(post_fast[-1] - w_star) < 1e-2

    # 验证 2: 接触互补与摩擦锥三种物理模态切换
    m_foot, dt, mu = 2.0, 0.01, 0.5
    imp_free, _, m1 = solve_2d_contact_impulse(m_foot, np.array([1.0, 0.5]), gap=0.02, dt=dt, mu=mu)
    imp_stick, v_stick, m2 = solve_2d_contact_impulse(m_foot, np.array([0.8, -3.0]), gap=0.0, dt=dt, mu=mu)
    imp_slip, v_slip, m3 = solve_2d_contact_impulse(m_foot, np.array([3.5, -3.0]), gap=0.0, dt=dt, mu=mu)

    print(f"[验证 2 通过] 接触互补与摩擦锥 (μ={mu}) 三态精确求解:")
    print(f"   -> 抬脚离地: 状态={m1:5s}, 法向冲量={imp_free[1]:.2f} N·s")
    print(f"   -> 慢速落地: 状态={m2:5s}, 冲量=({imp_stick[0]:.2f}, {imp_stick[1]:.2f}), 触地后切向滑移速度={v_stick[0]:.4f} m/s")
    print(f"   -> 高速擦地: 状态={m3:5s}, 冲量=({imp_slip[0]:.2f}, {imp_slip[1]:.2f}) 顶死摩擦锥边界 |λ_t|/λ_n={abs(imp_slip[0])/imp_slip[1]:.2f}, 剩余滑移={v_slip[0]:.2f} m/s")
    assert m1 == "Free" and m2 == "Stick" and abs(v_stick[0]) < 1e-12 and m3 == "Slip"

    # 绘制相空间极限环、庞加莱返回映射与摩擦锥图
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))

    # 子图 1: 相空间混杂极限环
    ax = axes[0]
    ax.plot(th_fast, om_fast, "r-", lw=1.4, alpha=0.75, label="过快初速 (2.80 rad/s) 自动减速收敛")
    ax.plot(th_slow, om_slow, "b-", lw=1.6, alpha=0.85, label="偏慢初速 (1.15 rad/s) 自动加速收敛")
    ax.axvline(walker.gamma - walker.alpha, color="green", ls=":", label="新支撑腿落地角")
    ax.axvline(walker.gamma + walker.alpha, color="purple", ls=":", label="碰撞触发面 (Guard)")
    ax.set_title("被动行走相空间混杂极限环 (Limit Cycle)")
    ax.set_xlabel("支撑腿倾角 θ (rad)")
    ax.set_ylabel("角速度 dθ/dt (rad/s)")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(True, alpha=0.3)

    # 子图 2: 庞加莱返回映射蛛网图 (Cobweb Plot)
    ax = axes[1]
    w_grid = np.linspace(0.0, 3.2, 300)
    ax.plot(w_grid, walker.theoretical_poincare_map(w_grid), "navy", lw=2.3, label="庞加莱映射 ω_{n+1} = P(ω_n)")
    ax.plot(w_grid, w_grid, "k--", lw=1.2, label="不动点参考线 ω_{n+1} = ω_n")
    # 画偏快初速度的蛛网收敛线
    for i in range(len(post_fast) - 1):
        ax.plot([post_fast[i], post_fast[i]], [post_fast[i], post_fast[i + 1]], "r-", lw=1.2, alpha=0.7)
        ax.plot([post_fast[i], post_fast[i + 1]], [post_fast[i + 1], post_fast[i + 1]], "r-", lw=1.2, alpha=0.7)
    ax.scatter([w_star], [w_star], c="crimson", s=100, marker="*", zorder=6, label=f"稳定不动点 ω*={w_star:.2f}")
    ax.set_title("庞加莱截面蛛网收敛图 (斜率 < 1)")
    ax.set_xlabel("第 n 步触地后角速度 ω_n (+)")
    ax.set_ylabel("第 n+1 步触地后角速度 ω_{n+1} (+)")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(True, alpha=0.3)

    # 子图 3: 库仑摩擦锥与粘滞/滑移分布扫描
    ax = axes[2]
    vxs = np.linspace(-5.0, 5.0, 120)
    lts, lns = [], []
    for vx_test in vxs:
        imp, _, _ = solve_2d_contact_impulse(m_foot, np.array([vx_test, -3.0]), gap=0.0, dt=dt, mu=mu)
        lts.append(imp[0])
        lns.append(imp[1])
    fn_val = lns[0]
    cone_y = np.linspace(0, fn_val * 1.3, 50)
    ax.fill_betweenx(cone_y, -mu * cone_y, mu * cone_y, color="gold", alpha=0.25, label=f"可行摩擦锥 |λ_t| ≤ {mu} λ_n")
    ax.plot(mu * cone_y, cone_y, "darkorange", lw=2.0)
    ax.plot(-mu * cone_y, cone_y, "darkorange", lw=2.0)
    ax.scatter([imp_stick[0]], [imp_stick[1]], c="green", s=90, zorder=5, label="Stick 粘滞点 (锥内部)")
    ax.scatter([imp_slip[0]], [imp_slip[1]], c="crimson", s=90, zorder=5, label="Slip 滑移点 (锁在锥边界)")
    ax.set_title("库仑摩擦锥几何约束与最大耗散投影")
    ax.set_xlabel("切向摩擦冲量 λ_t (N·s)")
    ax.set_ylabel("法向支撑冲量 λ_n ≥ 0 (N·s)")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab04_walking_limit_cycle_and_friction_cone.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
