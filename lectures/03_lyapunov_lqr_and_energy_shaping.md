# 第 3 讲：【路径一】局部最优稳定与全局能量塑形——LQR、Riccati 方程、李雅普诺夫吸引域与 SOS 验证

> **反溯定位（为什么要学这一讲？）**：
> 这是 **MIT 6.8210《欠驱动机器人学》全书最精华的皇冠章节**！
> 初学者做欠驱动控制（比如让小车倒立摆或双足机器人站稳），第一反应往往是去手工凑一堆 PID 参数：小车有一个位置 PID，摆杆角度又有一个姿态 PID，两个 PID 互相打架，调三天三夜还是倒！
> 学完本讲，你会掌握控制理论史上最优雅的三把利剑：
> 1. **LQR（线性二次型调节器）**：不用手凑参数，直接解一个代数 Riccati 方程，一次性算出多变量强耦合欠驱动系统的**全局最优线性状态反馈增益 $K$**！
> 2. **能量塑形（Energy Shaping）**：当电机扭矩受限、没法一把将倒立摆硬举起来时，用 3 行代码顺应相图同宿轨道把机械能“荡”上山顶，再与 LQR 无缝交接！
> 3. **李雅普诺夫函数与 SOS 吸引域（ROA）**：严格回答“机器人歪到多少度以内，LQR 一定能救回来？”——把安全性从“玄学试跑”变成严格的数学凸优化证明！

---

## 一、泰勒展开的力量：在平衡点附近，万物皆线性

面对高度非线性的状态空间动力学 $\dot{x} = f(x, u)$，我们的目标是让机器人稳稳停在某个不稳定平衡点 $(x^*, u^*)$（例如倒立摆垂直向上 $\theta^* = \pi, \dot{\theta}^* = 0, u^* = 0$，满足 $f(x^*, u^*) = 0$）。

定义偏离平衡点的误差状态 $\bar{x} = x - x^*$ 与误差控制量 $\bar{u} = u - u^*$。在 $(x^*, u^*)$ 处做一阶多元泰勒展开：

$$\dot{\bar{x}} = f(x^* + \bar{x}, u^* + \bar{u}) \approx \underbrace{f(x^*, u^*)}_{=0} + \underbrace{\left.\frac{\partial f}{\partial x}\right|_{(x^*,u^*)}}_{A} \bar{x} + \underbrace{\left.\frac{\partial f}{\partial u}\right|_{(x^*,u^*)}}_{B} \bar{u}$$

瞬间，张牙舞爪的非线性方程在局部变成了清爽的线性时不变系统：

$$\dot{\bar{x}} = A\bar{x} + B\bar{u}$$

### 1.1 先问一个生死问题：欠驱动系统到底“可控”吗？（Controllability）
在小车倒立摆（Cart-Pole）中，$\bar{x} = [x_c, \theta - \pi, \dot{x}_c, \dot{\theta}]^T \in \mathbb{R}^4$，而推力 $\bar{u} \in \mathbb{R}^1$ 只有一个标量！1 个输入怎么同时管住 4 个状态？
卡尔曼（Kalman）给出了**线性可控性秩判据**：构造可控性矩阵

$$\mathcal{C} = \begin{bmatrix} B & AB & A^2B & \cdots & A^{n-1}B \end{bmatrix}$$

只要 $\operatorname{rank}(\mathcal{C}) = n$（满秩），哪怕系统是欠驱动的（$\operatorname{rank}(B) < n/2$），我们依然可以在有限时间内通过状态之间的动力学耦合 $A$，把所有状态驱动到原点！
- **物理直觉**：虽然你没法直接扭摆杆，但你往右猛推一下小车，摆杆因为惯性往左倒；趁它倒向左边时小车再追上去顶住——通过时间上的加速与减速配合（$AB, A^2B, A^3B$），1 个电机完全能管住 4 个状态！

---

## 二、从 HJB 动态规划推导 LQR：为什么最优代价天生是个二次型“能量碗”？

既然可控，该怎么设计反馈律 $\bar{u} = -K\bar{x}$？
与其去凑极点，不如直接定义我们**真正关心的物理代价**：既希望状态误差 $\bar{x}$ 尽快归零，又不想电机扭矩 $\bar{u}$ 大到烧毁线圈。于是定义无限时域二次型总代价（Cost-to-Go）：

$$J(\bar{x}_0) = \int_0^\infty \Big( \bar{x}(t)^T Q \bar{x}(t) + \bar{u}(t)^T R \bar{u}(t) \Big) dt, \qquad Q = Q^T \succeq 0,\; R = R^T \succ 0$$

### 2.1 连续时间贝尔曼最优性：HJB 方程（3 行推导直达本质）
设从任意初始状态 $\bar{x}$ 出发所能取得的**最小剩余总代价（最优值函数 Value Function）**为 $J^*(\bar{x})$。
根据动态规划原理：当前无穷小时间片 $dt$ 花掉的瞬时代价，加上下一时刻状态 $\bar{x} + \dot{\bar{x}}dt$ 的最优剩余代价，必须等于当前的 $J^*(\bar{x})$。两边消去 $J^*(\bar{x})$ 并除以 $dt$，立刻得到大名鼎鼎的 **Hamilton-Jacobi-Bellman (HJB) 方程**：

$$0 = \min_{\bar{u}} \left[ \bar{x}^T Q \bar{x} + \bar{u}^T R \bar{u} + \frac{\partial J^*}{\partial \bar{x}} (A\bar{x} + B\bar{u}) \right]$$

对于一般非线性系统，HJB 是一个无法求解析解的高维偏微分方程；**但对于线性系统 + 二次代价，奇迹发生了**！
猜想最优值函数是一个对称正定二次型（一个高维抛物面大碗）：

$$J^*(\bar{x}) = \bar{x}^T S \bar{x}, \qquad S = S^T \succ 0 \implies \frac{\partial J^*}{\partial \bar{x}} = 2\bar{x}^T S$$

代入上面的 HJB 方括号中，对 $\bar{u}$ 求偏导并令其等于 $0$：

$$2\bar{u}^T R + 2\bar{x}^T S B = 0 \implies \bar{u}^* = -\underbrace{R^{-1} B^T S}_{K} \bar{x}$$

看！**全局最优控制律竟然严格是一个简洁到极致的线性状态反馈 $\bar{u}^* = -K\bar{x}$！**
再把 $\bar{u}^* = -R^{-1}B^T S\bar{x}$ 代回 HJB 方程，因为对任意 $\bar{x}$ 恒成立，矩阵系数必须为零，这就得到了现代控制工程的基石——**连续代数 Riccati 方程（CARE）**：

$$A^T S + S A - S B R^{-1} B^T S + Q = 0$$

在 Python 里，只需一行 `S = scipy.linalg.solve_continuous_are(A, B, Q, R)`，微秒级就能解出正定矩阵 $S$ 和最优增益 $K = R^{-1}B^T S$！

> **老师教你一眼调好 $Q$ 和 $R$（Bryson 法则）**：
> 很多同学问 $Q$ 和 $R$ 的对角线数字怎么填？记住航空航天泰斗 Arthur Bryson 的黄金经验法则：
> $$Q_{ii} = \frac{1}{(\text{第 } i \text{ 个状态允许的最大偏差})^2}, \qquad R_{jj} = \frac{1}{(\text{第 } j \text{ 个电机允许的最大输出})^2}$$
> 这样就把米、弧度、牛顿等不同量纲自动归一化到了无量纲的 `1.0` 量级，基本一把就能调出极佳的物理响应！

---

## 三、李雅普诺夫（Lyapunov）稳定性与吸引域（ROA）：机器人到底有多安全？

我们在平衡点 $\theta = \pi$ 算出了 LQR 控制器 $\bar{u} = -K\bar{x}$。它对**线性化近似系统**是全局渐近稳定的。
但别忘了！**真实机器人是非线性的 $\dot{x} = f(x, -K(x - x^*))$！**
- 如果倒立摆只歪了 $5^\circ$，$\sin\bar{\theta} \approx \bar{\theta}$ 非常准，LQR 稳稳救回来；
- 如果被人猛推一掌歪到了 $75^\circ$，外加电机扭矩撞上了上限 $|u| \le u_{\max}$，LQR 还救得回来吗？

这就是 **吸引域（Region of Attraction, ROA）** 问题：所有最终能收敛回目标平衡点 $x^*$ 的初始状态集合。

### 3.1 李雅普诺夫第二方法（不用解微分方程就能证稳定！）
俄国数学家 Lyapunov 提出了一个天才的物理洞察：**如果一个系统存在某个类似“广义能量”的碗状正定函数 $V(\bar{x}) > 0$（仅在碗底 $V(0)=0$），并且系统在运动过程中能量永远在流失 $\dot{V}(\bar{x}) = \nabla V(\bar{x}) \cdot f_{\text{cl}}(\bar{x}) < 0$，那么状态无论怎么绕弯，最终必定滑落到碗底 $\bar{x} = 0$！**

那么去哪找这个神秘的 Lyapunov 函数 $V(\bar{x})$ 呢？
**Russ Tedrake 敲黑板：不用找！刚才 LQR 算出来的最优剩余代价 $V(\bar{x}) = J^*(\bar{x}) = \bar{x}^T S \bar{x}$ 本身就是最天然的 Lyapunov 候选函数！**
因为在线性闭环下：

$$\dot{V}_{\text{linear}}(\bar{x}) = \bar{x}^T \big((A-BK)^T S + S(A-BK)\big) \bar{x} = -\bar{x}^T (Q + K^T R K) \bar{x} < 0$$

### 3.2 刻画非线性吸引域与平方和规划（SOS）直觉
把 $V(\bar{x}) = \bar{x}^T S \bar{x}$ 放到**真实非线性闭环系统** $\dot{\bar{x}} = f_{\text{cl}}(\bar{x})$ 上检验导数 $\dot{V}(\bar{x}) = 2\bar{x}^T S f_{\text{cl}}(\bar{x})$：
只要我们找到一个最大的等值面椭球 $\mathcal{B}_\rho = \{ \bar{x} \mid V(\bar{x}) \le \rho \}$，使得在这个椭球内部除了原点外处处都有 $\dot{V}(\bar{x}) < 0$，那么：
1. 一旦状态进入这个椭球 $\mathcal{B}_\rho$，因为边缘上 $\dot{V} < 0$（向量场全部指向椭球内部），它**绝对不可能再逃出这个椭球**（正向不变集）；
2. 它必定一路滑回平衡点 $x^*$！也就是说，**$\mathcal{B}_\rho$ 是经数学严格担保的 100% 安全吸引域子集！**

**在 MIT 6.8210 中怎么自动求出高维系统的最大安全半径 $\rho$？**
如果靠网格采样检查 $\dot{V}(x) < 0$，10 维状态每维采 100 个点就要算 $10^{20}$ 次，而且还可能漏掉两个网格点中间的坏点！
MIT 学派的独门绝技是 **平方和规划（Sums-of-Squares, SOS）**：
- 把三角函数多项式化（或泰勒逼近）后，证明高维区域内多项式 $-\dot{V}(x) > 0$，可以转化为寻找多项式平方和分解 $p(x) = \sum_i g_i^2(x) = z(x)^T Q_{\text{sos}} z(x)$（其中 $Q_{\text{sos}} \succeq 0$ 是半正定矩阵）！
- 这就神奇地把“检查无穷多个状态点的正负号”变成了一个可以用半定规划（SDP 凸优化求解器，如 Mosek）在几秒钟内解出全局证书的矩阵问题！

---

## 四、全局非线性起摆：能量塑形（Energy Shaping）+ LQR 混合切换

现在我们来解决一个极具成就感的完整闭环难题：
> 单摆（或小车倒立摆）一开始自然垂在最底下 $\theta = 0$，电机最大扭矩受限为 $u_{\max} = \frac{1}{3} mgl$（**注意：哪怕电机输出 100% 最大扭矩，连把摆杆举到水平 $\theta = 90^\circ$ 所需的静态重力矩 $mgl$ 的三分之一都不够！**）。怎么让它倒立稳定在最高点 $\theta = \pi$？

如果你只开 LQR：底部离顶部差了 $180^\circ$，远远在顶部 LQR 的吸引域椭球 $\mathcal{B}_\rho$ 之外，而且扭矩直接饱和卡死在底部。

### 4.1 能量塑形控制器推导（四两拨千斤的杰作！）
回顾第 2 讲的单摆相图！倒立最高点 $(\theta = \pi, \dot{\theta} = 0)$ 对应的那条“大眼睛”同宿轨道，总机械能恰好是：

$$E_{\text{desired}} = 2mgl \quad (\text{若取 }\theta=0\text{ 处势能为 }-mgl\text{，则顶部能量为 }+mgl)$$

设当前单摆机械能为 $E(\theta, \dot{\theta}) = \frac{1}{2}ml^2\dot{\theta}^2 - mgl\cos\theta$，期望顶部能量为 $E_d = +mgl$。定义**能量误差** $\tilde{E} = E - E_d$。
我们对总机械能求时间导数（功率等于外力矩乘角速度！）：

$$\dot{\tilde{E}} = \dot{E} = \dot{\theta} \cdot u \quad (\text{无阻尼时；若有阻尼 }b\text{，先补偿 }+b\dot{\theta})$$

我们想让能量误差平方 $V_E = \frac{1}{2}\tilde{E}^2$ 单调递减归零！算一下它的导数：

$$\dot{V}_E = \tilde{E} \dot{\tilde{E}} = \tilde{E} \dot{\theta} u$$

怎么选 $u$ 能让上式**永远小于等于 $0$**？一眼看出，只需令：

$$u_{\text{swing-up}} = -k_E \dot{\theta} \tilde{E} = -k_E \dot{\theta} (E - E_d), \qquad (k_E > 0)$$

代回去看结果：

$$\dot{V}_E = -k_E \dot{\theta}^2 \tilde{E}^2 \le 0 \quad \text{恒成立！！}$$

读懂这短短一行控制律 $u = -k_E \dot{\theta}(E - E_d)$ 的物理智慧，你会拍案叫绝：
- 当能量还不够上山顶（$\tilde{E} = E - E_d < 0$）时，$-k_E\tilde{E} > 0$，于是 $u$ **与当前角速度 $\dot{\theta}$ 同号**——摆往右荡我就往右推一把，摆往左荡我就往左推一把！就像大人在秋千后面顺着节奏推小孩，哪怕推力只有重力的 $\frac{1}{10}$，来回荡两三下能量就满了！
- 万一推猛了能量超标（$\tilde{E} > 0$），$u$ 自动变成**与 $\dot{\theta}$ 反号**，自动温柔刹车消耗多余动能！

### 4.2 双阶段漏斗交接（Funnel Composition）：从同宿轨道切入 LQR 吸引域
当能量塑形把轨迹推上 $E \to E_d$ 的同宿轨道时，摆杆一定会慢悠悠地滑向山顶 $(\theta \to \pi, \dot{\theta} \to 0)$。
一旦状态 $\bar{x}$ 踏入顶部 LQR 的李雅普诺夫吸引域椭球：

$$\bar{x}^T S \bar{x} < \rho$$

控制器瞬间从 $u_{\text{swing-up}}$ 切换为 $u_{\text{LQR}} = -K\bar{x}$！LQR 像一只精准的铁腕一把接住滑上山顶的摆杆，稳稳钉死在 $\theta = \pi$！
（对于 Cart-Pole 小车倒立摆，只需给小车加速度设计同样的摆杆能量泵入项并加上小车回中阻尼 $\ddot{x}_{c,d} = k_E \dot{\theta}\cos\theta\,\tilde{E} - k_p x_c - k_d \dot{x}_c$，就能用极小的推力完成起摆接 LQR 稳摆！我们在 `labs/lab02_underactuated_pendulum_and_cartpole.py` 中会完整手写并验证全过程！）

---

## 五、本讲课堂小结与自检题

1. **局部线性化与可控性**：在平衡点泰勒展开得到 $\dot{\bar{x}} = A\bar{x} + B\bar{u}$；只要卡尔曼矩阵 $\mathcal{C} = [B, AB, \dots, A^{n-1}B]$ 满秩，欠驱动系统在局部依然完全可控。
2. **LQR 与 Riccati 方程**：从 HJB 动态规划推导出最优代价 $J^*(\bar{x}) = \bar{x}^T S \bar{x}$ 与最优反馈 $\bar{u}^* = -R^{-1}B^T S \bar{x}$，其中 $S$ 由 CARE 方程一步解出。
3. **价值函数即 Lyapunov 函数**：利用 $V(\bar{x}) = \bar{x}^T S \bar{x} \le \rho$ 内 $\dot{V}(\bar{x}) < 0$，可以严格界定非线性闭环控制器的安全吸引域（ROA）。
4. **能量塑形 + LQR 漏斗组合**：在全局非线性区顺应自然动力学泵入能量迫近同宿轨道，进入 $\bar{x}^T S \bar{x} < \rho$ 后无缝切换至 LQR 锁定目标。

### 课后思考题
> **问题**：观察我们的能量塑形控制律 $u = -k_E \dot{\theta}(E - E_d)$。如果单摆在 $t=0$ 时刻**一动不动地彻底静止在最低点**（$\theta(0) = 0, \dot{\theta}(0) = 0$），直接运行这行公式会发生什么？为什么 $\dot{V}_E = -k_E \dot{\theta}^2 \tilde{E}^2 \le 0$ 是“半负定”而不是“严格负定”，工程上怎么用 1 行代码解决？

<details>
<summary>点击查看老师参考解析</summary>

非常敏锐的洞察！这正是李雅普诺夫分析中 **LaSalle 不变集原理（LaSalle's Invariance Principle）** 的经典案例：
1. **死点现象**：在最低点完全静止时，$\theta = 0, \dot{\theta} = 0$。虽然能量误差 $\tilde{E} = -2mgl \neq 0$，但因为公式里乘了一个 $\dot{\theta} = 0$，算出来的扭矩 $u = 0$！系统会永远僵死在最低点不动！
2. **数学本质**：$\dot{V}_E = 0$ 有两个解集：要么是我们想要的 $\tilde{E} = 0$（同宿轨道），要么是讨厌的平衡不动点 $\dot{\theta} \equiv 0$（静止在最低点）！所以能量塑形只能保证收敛到*除了最低静止点以外的所有初始状态*（Almost Global Convergence）。
3. **工程 1 行代码破局**：当检测到 $|\theta| < 0.05$ 且 $|\dot{\theta}| < 0.05$（卡在碗底死点）时，给一个极小的时间窗脉冲扰动 $u = +0.5\,u_{\max}$ 轻轻踢它一脚，一旦 $\dot{\theta} \neq 0$，能量塑形闭环立刻接管并一路荡上山顶！

</details>
