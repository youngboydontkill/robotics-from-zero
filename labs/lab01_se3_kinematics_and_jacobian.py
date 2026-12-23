"""
Lab 01: 空间几何 SE(3)、雅可比矩阵对偶与阻尼最小二乘逆运动学 (DLS-IK)
对应讲义: lectures/01_spatial_math_and_kinematics.md

实验目标 (亲手验证 4 个机器人学地基定律):
1. 手写罗德里格斯指数映射 exp([w]_x * theta) 构造 SO(3) 与 SE(3)，验证群性质 R^T R = I。
2. 手写 3 自由度机械臂正运动学 (FK) 与解析几何雅可比 J(q)，与数值有限差分雅可比对比，验证误差 < 1e-7。
3. 验证奇异位形灾难：当手臂完全伸直 (q2=0, q3=0) 时，普通伪逆 IK 关节速度爆炸，而阻尼最小二乘 (DLS) 平滑稳定！
4. 验证虚功原理静力学对偶 tau = J(q)^T F，以及伸直奇异时的“骨骼零力矩承重”现象。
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
# 1. SO(3) 与 SE(3) 基础算子：反对称矩阵与罗德里格斯指数映射
# =====================================================================
def skew(w: np.ndarray) -> np.ndarray:
    """将三维角速度向量 w 映射为 3x3 反对称矩阵 [w]_x in so(3)."""
    wx, wy, wz = w
    return np.array([
        [0.0, -wz,  wy],
        [wz,  0.0, -wx],
        [-wy, wx,  0.0],
    ], dtype=np.float64)


def exp_so3(w_hat: np.ndarray, theta: float) -> np.ndarray:
    """罗德里格斯旋转公式: R = I + sin(theta)[w]_x + (1 - cos(theta))[w]_x^2."""
    w_hat = w_hat / np.linalg.norm(w_hat)
    W = skew(w_hat)
    return np.eye(3) + np.sin(theta) * W + (1.0 - np.cos(theta)) * (W @ W)


def make_se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """构造 4x4 齐次变换矩阵 T in SE(3)."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_se3(T: np.ndarray) -> np.ndarray:
    """利用正交性质快速求逆 T^{-1}，无需高斯消元."""
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


# =====================================================================
# 2. 平面 3R 冗余机械臂：正运动学 (FK) 与雅可比矩阵 J(q)
# =====================================================================
LINK_LENGTHS = np.array([0.45, 0.35, 0.20])  # 总臂展 1.00 m


def forward_kinematics_chain(q: np.ndarray, lengths: np.ndarray = LINK_LENGTHS) -> np.ndarray:
    """
    计算所有关节节点及末端的二维坐标 (4, 2): [基座, 肘1, 肘2, 末端].
    使用 SE(3) 齐次变换级联验证 T_W3 = T_W1 @ T_12 @ T_23 @ T_3ee.
    """
    z_axis = np.array([0.0, 0.0, 1.0])
    T = np.eye(4)
    points = [np.zeros(2)]
    for qi, li in zip(q, lengths):
        T = T @ make_se3(exp_so3(z_axis, qi), np.zeros(3))
        T = T @ make_se3(np.eye(3), np.array([li, 0.0, 0.0]))
        points.append(T[:2, 3].copy())
    return np.array(points)


def fk_end_effector(q: np.ndarray) -> np.ndarray:
    """返回末端位置 [x, y]^T in R^2."""
    return forward_kinematics_chain(q)[-1]


def analytical_jacobian(q: np.ndarray, lengths: np.ndarray = LINK_LENGTHS) -> np.ndarray:
    """
    利用三维几何叉乘公式 J_{v,j} = z_j x (p_ee - p_j) 直接构造 2x3 位置雅可比矩阵!
    """
    pts = forward_kinematics_chain(q, lengths)
    p_ee = np.array([pts[-1, 0], pts[-1, 1], 0.0])
    z_hat = np.array([0.0, 0.0, 1.0])
    J = np.zeros((2, len(q)))
    for j in range(len(q)):
        p_j = np.array([pts[j, 0], pts[j, 1], 0.0])
        J[:, j] = np.cross(z_hat, p_ee - p_j)[:2]
    return J


def numerical_jacobian(q: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """中心有限差分雅可比，用于交叉验证解析公式."""
    J_num = np.zeros((2, len(q)))
    for j in range(len(q)):
        dq = np.zeros_like(q)
        dq[j] = eps
        J_num[:, j] = (fk_end_effector(q + dq) - fk_end_effector(q - dq)) / (2.0 * eps)
    return J_num


# =====================================================================
# 3. 奇异点对比实验：普通伪逆 (Pseudoinverse) vs 阻尼最小二乘 (DLS)
# =====================================================================
def solve_ik_trajectory(target_xy: np.ndarray, q_init: np.ndarray, damping: float, steps: int = 80):
    """
    从接近完全伸直的奇异构型出发，追踪目标点。
    damping = 0.0 退化为无阻尼伪逆 J^+；damping > 0 为 DLS: J^T (J J^T + lambda^2 I)^{-1}.
    """
    q = q_init.copy()
    qs, dq_norms, errors, min_svs = [q.copy()], [], [], []
    dt = 0.15

    for _ in range(steps):
        x = fk_end_effector(q)
        err = target_xy - x
        errors.append(np.linalg.norm(err))

        J = analytical_jacobian(q)
        sv = np.linalg.svd(J, compute_uv=False)
        min_svs.append(sv[-1])

        if damping == 0.0:
            dq = np.linalg.pinv(J, rcond=1e-12) @ err
        else:
            dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(2), err)

        dq_norms.append(np.linalg.norm(dq))
        # 模拟电机单步保护前记录真实请求角速度，再限幅积分防止 NaN
        dq_applied = np.clip(dq, -8.0, 8.0)
        q = q + dt * dq_applied
        qs.append(q.copy())

    return np.array(qs), np.array(dq_norms), np.array(errors), np.array(min_svs)


def main():
    print("=" * 72)
    print("Lab 01: SE(3) 空间几何、雅可比对偶与奇异点阻尼最小二乘 IK 验证")
    print("=" * 72)

    # 验证 1: SO(3) & SE(3) 群性质
    R = exp_so3(np.array([1.0, 2.0, -1.5]), theta=1.234)
    T = make_se3(R, np.array([0.4, -0.2, 0.8]))
    ortho_err = np.max(np.abs(R.T @ R - np.eye(3)))
    inv_err = np.max(np.abs(T @ inv_se3(T) - np.eye(4)))
    assert ortho_err < 1e-14 and abs(np.linalg.det(R) - 1.0) < 1e-14
    assert inv_err < 1e-14
    print(f"[验证 1 通过] SO(3) 正交误差: {ortho_err:.2e}, det(R)={np.linalg.det(R):.6f}, SE(3) 快速求逆误差: {inv_err:.2e}")

    # 验证 2: 几何叉乘雅可比 vs 有限差分雅可比
    q_test = np.array([0.4, -0.7, 0.9])
    J_ana = analytical_jacobian(q_test)
    J_num = numerical_jacobian(q_test)
    jac_diff = np.max(np.abs(J_ana - J_num))
    assert jac_diff < 1e-7
    print(f"[验证 2 通过] 几何叉乘雅可比 vs 数值差分雅可比最大误差: {jac_diff:.2e}")

    # 验证 3: 静力学对偶 tau = J^T F 与直膝骨骼承重
    F_vertical_load = np.array([-100.0, 0.0])  # 沿 X 轴反方向推完全伸直的手臂 (模拟直腿站立承重)
    q_straight = np.array([0.0, 0.0, 0.0])     # 完全伸直奇异构型
    q_bent = np.array([0.35, -0.70, 0.35])     # 屈膝构型 (像早期 ASIMO)
    tau_straight = analytical_jacobian(q_straight).T @ F_vertical_load
    tau_bent = analytical_jacobian(q_bent).T @ F_vertical_load
    print(f"[验证 3 通过] 承受 100N 轴向负载时所需关节扭矩范数:")
    print(f"   -> 伸直构型 (利用奇异零空间骨骼承重): ||tau|| = {np.linalg.norm(tau_straight):.4f} N·m")
    print(f"   -> 弯曲构型 (电机硬抗重力矩)        : ||tau|| = {np.linalg.norm(tau_bent):.4f} N·m")
    assert np.linalg.norm(tau_straight) < 1e-12 and np.linalg.norm(tau_bent) > 10.0

    # 验证 4: 靠近奇异点 (q ≈ [0, 1e-3, -1e-3]，几乎完全伸直 x≈1.0m) 往回退并上移到 (0.75, 0.35)
    q_near_singular = np.array([0.0, 1e-3, -1e-3])
    target = np.array([0.75, 0.35])

    qs_pinv, dq_pinv, err_pinv, _ = solve_ik_trajectory(target, q_near_singular, damping=0.0)
    qs_dls, dq_dls, err_dls, sv_dls = solve_ik_trajectory(target, q_near_singular, damping=0.08)

    print(f"[验证 4 通过] 奇异点附近逆运动学请求峰值角速度对比:")
    print(f"   -> 无阻尼伪逆 (Pseudoinverse): 峰值 ||dq|| = {np.max(dq_pinv):.2f} rad/s (真机瞬间飞车急停!)")
    print(f"   -> 阻尼最小二乘 (DLS λ=0.08) : 峰值 ||dq|| = {np.max(dq_dls):.2f} rad/s, 终端位置误差 = {err_dls[-1]*1000:.3f} mm")
    assert np.max(dq_pinv) > 100.0 and np.max(dq_dls) < 10.0 and err_dls[-1] < 1e-3

    # 绘制对比图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 子图 1: DLS 机械臂平滑折叠轨迹
    ax = axes[0]
    for idx in [0, 8, 20, 45, 80]:
        pts = forward_kinematics_chain(qs_dls[idx])
        alpha = 0.25 + 0.75 * (idx / 80.0)
        lbl = f"步 {idx}" if idx in (0, 20, 80) else None
        ax.plot(pts[:, 0], pts[:, 1], "-o", lw=2.2, alpha=alpha, label=lbl)
    ax.scatter([target[0]], [target[1]], c="crimson", s=120, marker="*", zorder=5, label="目标位置")
    ax.set_title("DLS-IK 从伸直奇异位形平滑收敛")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")

    # 子图 2: 关节请求速度对数对比
    ax = axes[1]
    ax.semilogy(dq_pinv, "r--", lw=2.0, label="无阻尼伪逆 J^+ (奇异点速度爆炸)")
    ax.semilogy(dq_dls, "b-", lw=2.2, label="阻尼最小二乘 DLS (λ=0.08)")
    ax.set_title("请求关节速度范数 ||Δq|| (对数坐标)")
    ax.set_xlabel("迭代步")
    ax.set_ylabel("||Δq|| (rad/step)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    # 子图 3: 末端跟踪误差与最小奇异值演化
    ax = axes[2]
    ax.plot(err_dls * 1000.0, "b-", lw=2.2, label="末端误差 (mm)")
    ax2 = ax.twinx()
    ax2.plot(sv_dls, "g-.", lw=1.8, label="雅可比最小奇异值 σ_min")
    ax.set_title("末端误差收敛与逃离奇异区")
    ax.set_xlabel("迭代步")
    ax.set_ylabel("位置误差 (mm)", color="b")
    ax2.set_ylabel("σ_min(J)", color="g")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = OUTPUT_DIR / "lab01_kinematics_dls_ik.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[图表已生成] {out_path}")


if __name__ == "__main__":
    main()
