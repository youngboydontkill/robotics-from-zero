# 第 7 讲：【路径二核心】多模态动作生成革命——为什么 MSE 会撞墙？ACT、Diffusion Policy 与 Flow Matching 原理深剖

> **反溯定位（现代具身操作真正的范式分水岭！）**：
> 如果问过去五年（2022–2026）机器人操作领域最重要的一项算法突破是什么，十位顶尖学者里有九位会回答：**将图像/视频生成领域的扩散模型（Diffusion）与流匹配（Flow Matching）引入机器人连续动作轨迹块生成！**
> 从哥伦比亚大学/MIT/TRI 的 **Diffusion Policy**（Chi et al., RSS 2023），到斯坦福 ALOHA 的 **ACT**（Zhao et al., RSS 2023），再到今天 Physical Intelligence 最强具身基座 **$\pi_0$ 的 Conditional Flow Matching Action Expert**——它们的数学心脏全都在本讲之中！而且在 `labs/lab07_mse_vs_flow_matching_policy.py` 中，我们将亲手用 PyTorch 从零写出它并亲眼见证 MSE 撞墙而 Flow Matching 优雅绕障！

---

## 一、直观几何证明：为什么确定性回归（MSE）在多模态机器人数据面前必败？

让我们把第 6 讲结尾的悬念用最清晰的数学写出来。
假设机器人面前 $(0, 0)$ 处到目标 $(1, 0)$ 的连线正中央 $(0.5, 0)$ 立着一根柱子。
人类示教集 $\mathcal{D}$ 中，在起点 $o_0$ 处有一半轨迹往左上绕 $A^{(1)} = [+1]$，另一半轨迹往右下绕 $A^{(2)} = [-1]$。真实条件概率密度是双峰分布：

$$p(A \mid o_0) = \frac{1}{2}\mathcal{N}(A;\, +1, \sigma^2) + \frac{1}{2}\mathcal{N}(A;\, -1, \sigma^2)$$

如果我们训练一个确定性策略网络 $f_\theta(o_0)$ 最小化均方误差：

$$\mathcal{L}_{\text{MSE}}(\theta) = \mathbb{E}_{A \sim p(A \mid o_0)} \Big[ \| f_\theta(o_0) - A \|_2^2 \Big]$$

将展开式对网络输出 $\hat{a} = f_\theta(o_0)$ 求偏导并令为 $0$：

$$\frac{\partial}{\partial \hat{a}} \int \| \hat{a} - A \|_2^2 \, p(A \mid o_0)\,dA = 2 \int (\hat{a} - A) p(A \mid o_0)\,dA = 0 \implies \hat{a}^* = \int A\,p(A \mid o_0)\,dA = \mathbb{E}[A \mid o_0]$$

代入我们的双峰分布：$\hat{a}^* = \frac{1}{2}(+1) + \frac{1}{2}(-1) = 0$ ——**不偏不倚，100% 迎头撞死在正中央的柱子上！**

那怎么让神经网络输出**概率分布 $p_\theta(A_t \mid o_t)$** 并从中随机采样其中一个峰，而不是输出期望平均值？历史走过了极其精彩的**三代演进**（隐式能量模型 EBM / 离散混合高斯 GMM $\rightarrow$ 变分自编码器 ACT $\rightarrow$ 扩散模型 Diffusion Policy $\rightarrow$ 流匹配 Flow Matching）。下面我们重点深剖最主流的三大现代架构！

---

## 二、方案一：ACT（Action Chunking with Transformers）——用隐变量 $z$ 锚定操作风格

斯坦福 ALOHA 团队（Tony Zhao et al., 2023）提出了一个非常轻量高效的思路：**条件变分自编码器（Conditional VAE, CVAE）+ Transformer 动作块解码器**。

### 2.1 ACT 的训练与推理双模态机制
为什么 MSE 会取平均？因为同一个观测 $o_t$ 对应了“走左边”和“走右边”两种不同的隐含意图（Style）！
1. **训练阶段（同时开启 CVAE 编码器与解码器）**：
   - 把**未来真实专家动作序列** $A_t = a_{t:t+k}$ 和当前关节状态一起喂给一个 **风格编码器（CVAE Encoder）**，压缩成一个低维高斯隐变量 $z \sim q_\phi(z \mid A_t, q_t)$（比如 32 维向量：左边轨迹被编码到 $z \approx [+2, \dots]$，右边轨迹被编码到 $z \approx [-2, \dots]$！）；
   - 再把**隐变量 $z$ + 多相机图像特征 + 当前关节角**一起喂给 **Transformer 解码器** $\hat{A}_t = D_\theta(o_t, z)$，用 L1 Loss 重建整段 $k$ 步动作块，同时用 KL 散度约束后验靠近标准正态先验：
     $$\mathcal{L}_{\text{ACT}} = \| \hat{A}_t - A_t \|_1 + \beta \, D_{\text{KL}}\Big( q_\phi(z \mid A_t, q_t) \;\|\; \mathcal{N}(0, I) \Big)$$
   - **妙在哪？** 一旦给定了具体的 $z$（明确告诉解码器“这次走左边！”），条件分布 $p(A_t \mid o_t, z)$ 就变回**单峰**了！此时用 L1/MSE 重建再也不会左右打架取平均！
2. **测试部署阶段（扔掉编码器）**：
   - 直接令 $z = 0$（或从 $\mathcal{N}(0, I)$ 采样），只需**单次 Transformer 前向传播**就能极速输出整段 50～100 步动作，配合指数加权的**时域集成（Temporal Ensembling）**在廉价硬件上丝滑穿针、撕胶带、开瓶盖！
- **局限性**：当任务极其复杂、多峰高度纠缠非高斯时，单一高斯先验 CVAE 的表达能力不如多步迭代去噪的扩散/流模型（甚至固定 $z=0$ 时仍会在强对称分叉处轻微塌缩）。

---

## 三、方案二：Diffusion Policy（扩散策略）——把动作生成变成在能量地形上顺梯度滑落

Shuran Song 教授团队（Chi et al., RSS 2023）石破天惊地发问：**“既然 DDPM 扩散模型能从一团高斯白噪声里一步步去噪生成一张 512×512 的高清人脸图像，为什么不能从一团白噪声动作轨迹里，根据当前相机画面 $o_t$，一步步去噪雕琢出未来 $H=16$ 步的机器人动作矩阵 $A_t \in \mathbb{R}^{16 \times d_a}$？”**

### 3.1 前向加噪与反向去噪（Score Matching 物理直觉）
设干净的专家动作序列块为 $A_t^0 \sim p(A_t \mid o_t)$（注意上标 $0$ 表示噪声为零，下标 $t$ 表示物理时间步）。
1. **训练时（随机加噪并预测噪声）**：
   随机抽一个扩散步 $k \in \{1, \dots, K\}$ 和标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$，把干净动作块揉碎成带噪动作块：
   $$A_t^k = \sqrt{\bar{\alpha}_k}\, A_t^0 + \sqrt{1 - \bar{\alpha}_k}\, \epsilon$$
   训练一个以视觉观测 $o_t$ 为条件的一维时序 U-Net 或 Diffusion Transformer（DiT）噪声预测网络 $\epsilon_\theta(A_t^k, o_t, k)$：
   $$\mathcal{L}_{\text{DDPM}}(\theta) = \mathbb{E}_{A_t^0, k, \epsilon} \Big[ \big\| \epsilon_\theta(A_t^k, o_t, k) - \epsilon \big\|_2^2 \Big]$$
2. **为什么这里同样写了 $\|\cdot\|_2^2$（MSE），它却不会在左右两条路中间撞墙？！（最关键的理论顿悟！）**
   根据 Tweedie 公式，预测噪声 $\epsilon_\theta$ 在数学上等价于学习带噪分布对数概率密度的**梯度场（Score Function）**：
   $$\epsilon_\theta(A^k, o_t, k) \propto -\nabla_{A^k} \log p_k(A^k \mid o_t)$$
   **请闭上眼想象一幅三维地形图**：
   - 左边绕行轨迹 $+1$ 是一座深谷（高概率能量极小点），右边绕行轨迹 $-1$ 是另一座深谷，正中间障碍物 $0$ 是一道分水岭山脊！
   - 推理开始时，我们先从高斯分布随机扔一颗弹珠 $A^K \sim \mathcal{N}(0, I)$！
   - 哪怕弹珠刚落下时只往左边偏了 $0.001$，左边的引力梯度 $\nabla \log p$ 就会拉着它一步步（通常用 **DDIM** 只需 10 步迭代，耗时约 `10~15 ms`）稳稳滑进左边深谷 $+1$；如果随机弹珠偏右 $0.001$，就会滑进右边深谷 $-1$！
   - **随机初始噪声打破了对称性，多步向量场积分彻底消灭了跨峰平均！**

---

## 四、方案三：Flow Matching（条件流匹配策略）——更简洁、更笔直、驱动 $\pi_0$ 的最前沿引擎

到了 2024–2026 年（尤其是 Physical Intelligence 发布 **$\pi_0$** 与 **$\pi_{0.5}$** 之后），具身智能界正在快速从传统 DDPM 转向它的现代化升级版——**条件流匹配（Conditional Flow Matching / Rectified Flow，Lipman et al. 2023）**！

为什么大家都爱 Flow Matching？因为 DDPM 的 $\sqrt{\bar{\alpha}_k}$ 噪声调度表推导繁琐，且去噪路径是弯曲的随机游走；而 **Flow Matching 把从噪声到干净动作的路径直接拉成了一条欧氏空间里的笔直直线！**

### 4.1 5 行公式彻底吃透 Flow Matching（你会惊讶它竟然这么简单！）
设流时间（Flow Time）连续变量 $\tau \in [0, 1]$：
- 在 $\tau = 0$ 时，起点是标准高斯白噪声动作块 $A^0 \sim \mathcal{N}(0, I)$；
- 在 $\tau = 1$ 时，终点是真实的专家干净动作块 $A^1 \sim p_{\text{data}}(A \mid o_t)$。

1. **连接起点与终点的最优传输直线插值**：
   在任意中间时刻 $\tau \in [0, 1]$，插值状态就是最朴素的线性组合：
   $$A^\tau = (1 - \tau) A^0 + \tau A^1$$
2. **沿着这条直线匀速前进的速度向量是多少？**
   对上式关于流时间 $\tau$ 求导：
   $$\frac{d A^\tau}{d\tau} = A^1 - A^0$$
   是个常数向量（终点减起点）！
3. **训练目标（Conditional Flow Matching Loss）**：
   训练一个神经网络**速度场（Velocity Field）** $v_\theta(A^\tau, \tau, o_t)$ 去拟合这个直线速度 $A^1 - A^0$：
   $$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}(0,1),\; A^0 \sim \mathcal{N}(0,I),\; (o_t, A^1) \sim \mathcal{D}} \Big[ \big\| v_\theta\big((1-\tau)A^0 + \tau A^1,\; \tau,\; o_t\big) - (A^1 - A^0) \big\|_2^2 \Big]$$
4. **推理生成（只需最简单的欧拉法解 ODE！）**：
   真机部署拿到当前视觉观测 $o_t$ 后，先采样一团高斯噪声 $A^{\tau=0} \sim \mathcal{N}(0, I)$，取 $N=10$ 步（步长 $\Delta\tau = 0.1$），跑一个 10 次的 `for` 循环就得到了极其丝滑的多模态动作序列块 $A^{\tau=1}$：
   $$A^{\tau + \Delta\tau} = A^\tau + \Delta\tau \cdot v_\theta(A^\tau, \tau, o_t)$$

```mermaid
flowchart LR
    N["起点 τ = 0<br/>随机噪声轨迹块 A⁰ ~ N(0, I)"]
    M["中间态 τ ∈ (0,1)<br/>神经网络预测瞬时速度场 v_θ(A^τ, τ, o_t)"]
    C1["终点峰 A (τ = 1)<br/>从障碍物左侧丝滑绕行"]
    C2["终点峰 B (τ = 1)<br/>从障碍物右侧丝滑绕行"]

    N -->|"10步欧拉积分 Δτ=0.1"| M
    M -->|"若初始噪声微偏左"| C1
    M -->|"若初始噪声微偏右"| C2
```

- **训练无需任何复杂的 $\alpha_k, \beta_k$ 噪声表**！
- **因为轨迹被拉直（Straight Flows），欧拉法只需 5～10 步就能达到极高精度**，在车载 Orin / RTX 显卡上推理仅需几毫秒，轻松支撑 **50 Hz** 高频闭环灵巧操作！

---

## 五、滚动视界执行（Receding-Horizon Action Execution）：控制与生成的交响曲

你看，无论是 Diffusion Policy 还是 Flow Matching，在真机运行时的执行循环都与我们在**路径一第 4 讲学到的 MPC（模型预测控制）**异曲同工：
1. **输入观测窗口**：喂入过去 $T_o = 2$ 帧的相机画面与关节状态 $o_{t-1:t}$（提供隐式速度信息）；
2. **生成预测视界 $T_p$**：通过 10 步 Flow Matching ODE 一次性生成未来 $T_p = 16$ 步（或 $50$ 步）的完整动作轨迹块 $[a_t, a_{t+1}, \dots, a_{t+T_p-1}]$；
3. **仅执行动作视界 $T_a < T_p$**：机器人连续执行其中的前 $T_a = 8$ 步（保证这 $160\text{ ms}$ 内动作绝对平滑连贯、无步间抖动），同时后台并行采集新画面启动下一轮 Flow 推理，无缝衔接！

---

## 六、本讲课堂小结与自检题

1. **MSE 撞墙定理**：面对同一观测下的多模态正确动作分布 $p(A \mid o)$，最小化均方误差严格收敛至条件期望 $\mathbb{E}[A \mid o]$，导致多峰算术平均落入低概率禁区。
2. **三代多模态动作生成架构**：
   - **ACT**：用 CVAE 隐变量 $z$ 编码示范风格，将多峰分布条件化为单峰后用 Transformer 单步解码；
   - **Diffusion Policy**：学习带噪动作分布的对数概率梯度场（Score Function），从随机噪声经 DDIM 迭代去噪落入单一能量谷底；
   - **Flow Matching**：构造噪声 $A^0$ 到真值动作 $A^1$ 的直线最优传输路径 $A^\tau = (1-\tau)A^0 + \tau A^1$，用神经网络拟合速度场 $v_\theta \approx A^1 - A^0$，推理仅需几步欧拉 ODE 积分，简洁高速。

### 课后思考题
> **问题**：在训练 Diffusion Policy 或 Flow Matching 策略时，有一条**铁打的工程军规**：“所有关节角度或末端位置动作在送入网络加噪之前，**必须按每个维度的最小/最大值（或分位数）归一化到 $[-1, +1]$ 区间**，推理输出后再反归一化回物理单位（弧度或米）！”如果不做归一化——比如位置 $\Delta x$ 的量级是 $0.01\text{ m}$，而夹爪开合指令 $g$ 是 $0 \sim 100$——Flow Matching 会发生什么惨剧？

<details>
<summary>点击查看老师参考解析</summary>

不做动作归一化会直接废掉整个生成式策略，原因有二：
1. **各向同性高斯起点 $\mathcal{N}(0, I)$ 的信噪比严重失衡**：
   初始噪声 $A^0 \sim \mathcal{N}(0, I)$ 在每个维度的标准差都是 `1.0`！对于数值范围在 $[-0.01, +0.01]\text{ m}$ 的末端精细位移 $\Delta x$，标准差 `1.0` 的噪声相当于真实信号的 **100 倍**，直到 $\tau = 0.99$ 时真实位移都还完全淹没在噪声里；而对于范围在 $[0, 100]$ 的夹爪维度，标准差 `1.0` 的噪声连挠痒痒都算不上！
2. **损失函数梯度被大数值维度彻底绑架**：
   在 $\| v_\theta - (A^1 - A^0) \|_2^2$ 中，$[0, 100]$ 维度的平方误差是 $[-0.01, +0.01]$ 维度的 **$10^8$ 倍**！神经网络的梯度 99.9999% 都拿去拟合夹爪开合了，精细的三维空间位移根本学不到有效特征！
   **经验技巧**：工业界（如 Diffusion Policy & $\pi_0$）通常使用 **第 1% 和第 99% 分位数（Quantile Normalization）** 映射到 $[-1, +1]$，这样既对齐了所有维度的信噪比，又不会被遥操作集里偶尔出现的 1 个极端离群点把正常动作区间压缩坏！

</details>
