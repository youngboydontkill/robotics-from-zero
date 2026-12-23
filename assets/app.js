/* =====================================================================
   Robotics From Zero — Static GitHub Pages SPA Engine
   Supports: Math-safe KaTeX + Mermaid + Highlight.js + Full-text Search
             + Study Progress Tracker + Interactive Labs Code & Plot Viewer
   ===================================================================== */

const COURSE_GROUPS = [
  {
    title: "课程总览 & MIT 伴读",
    items: [
      { id: "home", title: "课程首页与学习导航", badge: "总览", badgeClass: "foundation", isHome: true },
      { id: "roadmap", title: "双路径反溯学习总图谱", file: "docs/00_dual_path_reverse_roadmap.md", badge: "路线图", badgeClass: "foundation" },
      { id: "mit-guide", title: "MIT 6.8210《欠驱动》伴读", file: "docs/01_mit_underactuated_companion_guide.md", badge: "MIT 6.8210", badgeClass: "foundation" },
    ],
  },
  {
    title: "阶段 1 · 共同物理与数学地基",
    items: [
      { id: "lec00", title: "第 0 讲：莫拉维克悖论与大小脑", file: "lectures/00_prologue_two_brains_of_robotics.md", badge: "导论", badgeClass: "foundation" },
      { id: "lec01", title: "第 1 讲：SE(3) 几何与雅可比 J(q)", file: "lectures/01_spatial_math_and_kinematics.md", badge: "共同地基", badgeClass: "foundation" },
      { id: "lec02", title: "第 2 讲：拉格朗日动力学与接触", file: "lectures/02_dynamics_underactuation_and_contact.md", badge: "共同地基", badgeClass: "foundation" },
    ],
  },
  {
    title: "阶段 2 · 路径一：小脑与物理运动控制",
    items: [
      { id: "lec03", title: "第 3 讲：LQR、能量塑形与 Lyapunov", file: "lectures/03_lyapunov_lqr_and_energy_shaping.md", badge: "路径一 · 控制", badgeClass: "path1" },
      { id: "lec04", title: "第 4 讲：iLQR、MPC 与足式极限环", file: "lectures/04_trajopt_mpc_and_hybrid_locomotion.md", badge: "路径一 · 规划", badgeClass: "path1" },
      { id: "lec05", title: "第 5 讲：Sim-to-Real RL 与全身控制", file: "lectures/05_sim2real_rl_and_athletic_intelligence.md", badge: "路径一 · 前沿", badgeClass: "path1" },
    ],
  },
  {
    title: "阶段 3 · 路径二：大脑与通用具身操作",
    items: [
      { id: "lec06", title: "第 6 讲：行为克隆复合误差与 DAgger", file: "lectures/06_imitation_learning_and_visuomotor_spaces.md", badge: "路径二 · 模仿", badgeClass: "path2" },
      { id: "lec07", title: "第 7 讲：ACT、Diffusion 与 Flow", file: "lectures/07_act_diffusion_and_flow_matching_policies.md", badge: "路径二 · 生成", badgeClass: "path2" },
      { id: "lec08", title: "第 8 讲：VLA (π0) 与世界模型", file: "lectures/08_vla_world_models_and_rl_post_training.md", badge: "路径二 · 前沿", badgeClass: "path2" },
    ],
  },
  {
    title: "阶段 4 · 双路径大合流 & 实验",
    items: [
      { id: "lec09", title: "第 9 讲：10-50-1000Hz 分层与 CBF", file: "lectures/09_grand_synthesis_hierarchical_embodied_systems.md", badge: "双路径大合流", badgeClass: "synthesis" },
      { id: "labs", title: "7 个从零手写 Python 实验画廊", badge: "实证代码", badgeClass: "labs", isLabs: true },
    ],
  },
];

const LABS = [
  {
    id: "lab01",
    title: "Lab 01 · SE(3) 几何、直膝骨骼承重与奇异点 DLS-IK",
    badge: "共同地基 · 对应第 1 讲",
    badgeClass: "foundation",
    summary: "验证 SO(3) 罗德里格斯指数映射、叉乘几何雅可比与有限差分一致性 (误差 3.45e-10)，对比伸直奇异点处普通伪逆速度爆炸 (1556 rad/s) 与阻尼最小二乘平滑收敛 (1.11 rad/s)。",
    script: "labs/lab01_se3_kinematics_and_jacobian.py",
    image: "labs/outputs/lab01_kinematics_dls_ik.png",
    lectureId: "lec01",
  },
  {
    id: "lab02",
    title: "Lab 02 · MIT 经典：单摆相图同宿轨道与 Cart-Pole 能量塑形起摆",
    badge: "路径一 · 对应第 2–3 讲",
    badgeClass: "path1",
    summary: "最大扭矩仅为静态重力矩 25% 时，靠 1 行能量塑形往复泵能爬上同宿轨道并自动切入 CARE LQR 吸引域椭球；验证欠驱动 Cart-Pole (rank=4/4) 完整起摆稳摆。",
    script: "labs/lab02_underactuated_pendulum_and_cartpole.py",
    image: "labs/outputs/lab02_pendulum_and_cartpole_swingup.png",
    lectureId: "lec03",
  },
  {
    id: "lab03",
    title: "Lab 03 · 纯 NumPy 手写 iLQR 轨迹优化与在线滚动 MPC 抗猛踹",
    badge: "路径一 · 对应第 4 讲",
    badgeClass: "path1",
    summary: "手写 iLQR 前后向 Riccati 递推，在 ±5 N·m 限幅下自动涌现反向借力蓄能；在倒立最高点遭遇 -1.15 rad/s 猛踹后，开环翻车 (5.59 rad)，在线热启动 MPC 迅速拉回 (0.02 rad)。",
    script: "labs/lab03_ilqr_trajopt_and_mpc.py",
    image: "labs/outputs/lab03_ilqr_and_mpc_recovery.png",
    lectureId: "lec04",
  },
  {
    id: "lab04",
    title: "Lab 04 · 0 电机轮缘轮被动行走极限环与库仑摩擦锥互补求解",
    badge: "路径一 · 对应第 2 & 4 讲",
    badgeClass: "path1",
    summary: "复现 MIT 6.8210 第 4 章被动行走混杂动力学 (连续摆动 ODE + 离散碰撞角动量衰减)，验证庞加莱不动点指数稳定 (|dP/dω|=0.50 < 1) 及接触 Free/Stick/Slip 三态投影。",
    script: "labs/lab04_compass_gait_and_contact_lcp.py",
    image: "labs/outputs/lab04_walking_limit_cycle_and_friction_cone.png",
    lectureId: "lec04",
  },
  {
    id: "lab05",
    title: "Lab 05 · 256 并行环境 Sim-to-Real PPO (域随机化 + 非对称 Critic)",
    badge: "路径一前沿 · 对应第 5 讲",
    badgeClass: "path1",
    summary: "复刻 Isaac Lab 向量化 PPO 配方：纯标称仿真策略在理想环境存活 100%，但在 2.6 倍负载 + 未知 IMU 安装偏置 + 通信延迟与推击下存活率跌至 0%；Sim-to-Real 配方凭借历史隐式辨识达到 95% 存活！",
    script: "labs/lab05_sim2real_ppo_domain_randomization.py",
    image: "labs/outputs/lab05_sim2real_ppo_comparison.png",
    lectureId: "lec05",
  },
  {
    id: "lab06",
    title: "Lab 06 · 行为克隆 O(εT²) 复合误差爆炸 vs Action Chunking vs DAgger",
    badge: "路径二 · 对应第 6 讲",
    badgeClass: "path2",
    summary: "单步 BC 在窄管道专家集上训练 MSE 低至 4.4e-5，却因历史因果捷径与分布偏移在闭环中漂移至 0.326 m；Action Chunking 降至 0.137 m；3 轮 DAgger 交互纠偏将误差锁死在 0.019 m！",
    script: "labs/lab06_bc_covariate_shift_and_dagger.py",
    image: "labs/outputs/lab06_bc_covariate_shift_vs_dagger.png",
    lectureId: "lec06",
  },
  {
    id: "lab07",
    title: "Lab 07 · 多模态绕障下 MSE 100% 撞墙 vs Flow Matching (π0 核心引擎) 100% 分流",
    badge: "路径二前沿 · 对应第 7–8 讲",
    badgeClass: "path2",
    summary: "面对 50% 上绕与 50% 下绕的对称人类示教，传统 MSE 回归求条件期望 100% 直撞圆柱中心；Conditional Flow Matching 经 12 步欧拉 ODE 积分实现 0% 撞障、100% 丝滑分流绕障！",
    script: "labs/lab07_mse_vs_flow_matching_policy.py",
    image: "labs/outputs/lab07_mse_crash_vs_flow_matching.png",
    lectureId: "lec07",
  },
];

// Flatten ordered course items for prev/next & progress tracking
const FLAT_ITEMS = COURSE_GROUPS.flatMap((g) => g.items);
const TRACKABLE_ITEMS = FLAT_ITEMS.filter((it) => it.file);
const STORAGE_KEY_DONE = "robotics_from_zero_done_v1";
const STORAGE_KEY_THEME = "robotics_from_zero_theme_v1";

const mdCache = new Map();
const codeCache = new Map();
let completedSet = new Set(JSON.parse(localStorage.getItem(STORAGE_KEY_DONE) || "[]"));

// ==================== Theme Management ====================
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(STORAGE_KEY_THEME, theme);
  const toggleBtn = document.getElementById("theme-toggle");
  if (toggleBtn) toggleBtn.textContent = theme === "dark" ? "☀️" : "🌙";
  const hljsLink = document.getElementById("hljs-theme");
  if (hljsLink) {
    hljsLink.href =
      theme === "dark"
        ? "https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.10.0/build/styles/github-dark.min.css"
        : "https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.10.0/build/styles/github.min.css";
  }
  if (window.mermaid) {
    window.mermaid.initialize({
      startOnLoad: false,
      theme: theme === "dark" ? "dark" : "default",
      securityLevel: "loose",
    });
  }
}

// ==================== Math-Safe Markdown + KaTeX + Mermaid Renderer ====================
function renderMarkdownWithMath(rawMd) {
  const mathTokens = [];
  const codeBlocks = [];

  // 1) Protect fenced code blocks (```...```) so $ inside code is untouched
  let text = rawMd.replace(/```([\s\S]*?)```/g, (match) => {
    const id = codeBlocks.length;
    codeBlocks.push(match);
    return `@@CODEBLOCK_${id}@@`;
  });

  // 2) Protect inline code (`...`)
  const inlineCodes = [];
  text = text.replace(/`([^`\n]+)`/g, (match) => {
    const id = inlineCodes.length;
    inlineCodes.push(match);
    return `@@INLINECODE_${id}@@`;
  });

  // 3) Extract display math $$...$$
  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => {
    const id = mathTokens.length;
    mathTokens.push({ expr: expr.trim(), display: true });
    return `\n\n@@MATH_${id}@@\n\n`;
  });

  // 4) Extract inline math $...$ (avoid matching escaped \$ or currency like $100)
  text = text.replace(/(?<!\\)\$(?!\s)([^\n$]+?)(?<!\s)\$/g, (_, expr) => {
    const id = mathTokens.length;
    mathTokens.push({ expr: expr.trim(), display: false });
    return `@@MATH_${id}@@`;
  });

  // 5) Restore inline code & fenced code blocks before marked.parse
  text = text.replace(/@@INLINECODE_(\d+)@@/g, (_, idx) => inlineCodes[Number(idx)]);
  text = text.replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => codeBlocks[Number(idx)]);

  // 6) Parse Markdown with Marked
  marked.setOptions({
    gfm: true,
    breaks: false,
  });
  let html = marked.parse(text);

  // 7) Render saved math tokens via KaTeX
  html = html.replace(/@@MATH_(\d+)@@/g, (_, idx) => {
    const tok = mathTokens[Number(idx)];
    if (!window.katex) return tok.expr;
    try {
      return window.katex.renderToString(tok.expr, {
        displayMode: tok.display,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return `<code>${tok.expr}</code>`;
    }
  });

  return html;
}

async function postProcessArticle(container) {
  // 1) Convert ```mermaid blocks into rendered Mermaid SVGs
  const mermaidBlocks = container.querySelectorAll("pre code.language-mermaid");
  for (let i = 0; i < mermaidBlocks.length; i++) {
    const codeEl = mermaidBlocks[i];
    const preEl = codeEl.parentElement;
    const graphDef = codeEl.textContent;
    const wrapper = document.createElement("div");
    wrapper.className = "mermaid-wrapper";
    const id = `mermaid-svg-${Date.now()}-${i}`;
    try {
      const { svg } = await window.mermaid.render(id, graphDef);
      wrapper.innerHTML = svg;
      preEl.replaceWith(wrapper);
    } catch (err) {
      wrapper.innerHTML = `<pre>${graphDef}</pre>`;
      preEl.replaceWith(wrapper);
    }
  }

  // 2) Syntax highlight all remaining code blocks
  if (window.hljs) {
    container.querySelectorAll("pre code").forEach((el) => {
      window.hljs.highlightElement(el);
    });
  }

  // 3) Build Right-hand Table of Contents (H2 & H3)
  buildTOC(container);
}

function buildTOC(container) {
  const tocNav = document.getElementById("toc-nav");
  tocNav.innerHTML = "";
  const headings = container.querySelectorAll("h2, h3");
  if (!headings.length) {
    tocNav.innerHTML = `<span style="font-size:0.8rem;color:var(--text-muted)">本页无子章节</span>`;
    return;
  }
  headings.forEach((h, i) => {
    if (!h.id) h.id = `sec-${i}`;
    const a = document.createElement("a");
    a.href = "javascript:void(0)";
    a.textContent = h.textContent;
    a.className = h.tagName === "H3" ? "toc-h3" : "toc-h2";
    a.addEventListener("click", () => {
      h.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    tocNav.appendChild(a);
  });
}

// ==================== Sidebar & Progress ====================
function renderSidebar(activeId) {
  const nav = document.getElementById("sidebar-nav");
  nav.innerHTML = "";

  COURSE_GROUPS.forEach((group) => {
    const sec = document.createElement("div");
    sec.className = "nav-group";
    const title = document.createElement("div");
    title.className = "nav-group-title";
    title.textContent = group.title;
    sec.appendChild(title);

    group.items.forEach((item) => {
      const a = document.createElement("a");
      a.href = `#/${item.id}`;
      a.className = "nav-link" + (item.id === activeId ? " active" : "");
      const isDone = completedSet.has(item.id);
      a.innerHTML = `<span>${item.title}</span>${isDone ? '<span class="nav-check" title="已完成">✓</span>' : ""}`;
      a.addEventListener("click", () => closeMobileSidebar());
      sec.appendChild(a);
    });
    nav.appendChild(sec);
  });

  // Update progress bar
  const doneCount = TRACKABLE_ITEMS.filter((it) => completedSet.has(it.id)).length;
  const total = TRACKABLE_ITEMS.length;
  const pct = total ? Math.round((doneCount / total) * 100) : 0;
  document.getElementById("progress-text").textContent = `${doneCount} / ${total} 节 (${pct}%)`;
  document.getElementById("progress-bar").style.width = `${pct}%`;
}

function toggleComplete(id) {
  if (completedSet.has(id)) completedSet.delete(id);
  else completedSet.add(id);
  localStorage.setItem(STORAGE_KEY_DONE, JSON.stringify([...completedSet]));
  renderSidebar(id);
  const btn = document.getElementById("complete-toggle-btn");
  if (btn) {
    const done = completedSet.has(id);
    btn.classList.toggle("done", done);
    btn.textContent = done ? "✓ 已学完本节" : "○ 标记为已学完";
  }
}

// ==================== Page Renderers ====================
async function renderHome() {
  const container = document.getElementById("page-container");
  container.innerHTML = `
    <section class="hero-banner">
      <span class="hero-kicker">MIT 6.8210 欠驱动哲学 × 现代 Sim-to-Real RL × Flow-VLA</span>
      <h1>从 0 到前沿：现代机器人学双路径反溯课</h1>
      <p>
        抛弃枯燥的编年史与黑盒调包。我们从 2026 年机器人学最核心的<strong>两条前沿主航道</strong>（高动态物理运动“小脑” vs 开放世界通用操作“大脑”）反溯回零基础，配以 <strong>10 讲教授级深度讲义</strong> 与 <strong>7 个纯白盒可运行 Python/PyTorch 实验</strong>。
      </p>
      <div class="hero-actions">
        <a class="btn btn-primary" href="#/roadmap">🚀 从双路径总图谱开始</a>
        <a class="btn btn-ghost" href="#/mit-guide">📘 MIT 欠驱动伴读指南</a>
        <a class="btn btn-ghost" href="#/labs">🧪 浏览 7 个实证实验画廊</a>
      </div>
    </section>

    <div class="dual-path-grid">
      <div class="path-card path1">
        <span class="path-tag path1">路径一 · 机器人的“小脑与躯干” (500–1000 Hz)</span>
        <h3>物理动力学、最优控制与 Sim-to-Real RL</h3>
        <p>借鉴 MIT 6.8210《欠驱动机器人学》第一性原理：不靠蛮力对抗牛顿力学，而是顺应自然动力学与接触约束，打通从 LQR/能量塑形、iLQR/MPC 到万级并行 PPO 的运动控制全栈。</p>
        <div class="path-links">
          <a href="#/lec03">→ 第 3 讲：LQR、Riccati 方程、能量塑形与 Lyapunov 吸引域</a>
          <a href="#/lec04">→ 第 4 讲：直接配点法、iLQR/DDP、在线 MPC 与足式极限环</a>
          <a href="#/lec05">→ 第 5 讲：万级并行 PPO、非对称特权 Critic 与 Sim-to-Real</a>
        </div>
      </div>

      <div class="path-card path2">
        <span class="path-tag path2">路径二 · 机器人的“大脑与手眼” (10–50 Hz)</span>
        <h3>模仿学习、生成式动作策略与具身基座 VLA</h3>
        <p>面对揉皱的衣物与开放厨房等状态不可建模场景，直击行为克隆复合误差与多模态 MSE 撞墙本质，深入剖析 ACT、Diffusion Policy、Conditional Flow Matching 与 π0 VLA 架构。</p>
        <div class="path-links">
          <a href="#/lec06">→ 第 6 讲：行为克隆 O(εT²) 复合误差、DAgger 与动作分块</a>
          <a href="#/lec07">→ 第 7 讲：多模态生成革命 (ACT / Diffusion / Flow Matching)</a>
          <a href="#/lec08">→ 第 8 讲：具身基座 VLA (π0 架构)、世界模型与真机 RL 微调</a>
        </div>
      </div>
    </div>

    <div class="markdown-body">
      <h2>🎯 推荐的四阶段学习路径</h2>
      <table>
        <thead>
          <tr><th>学习阶段</th><th>核心讲义</th><th>配套白盒实验</th><th>通关自检能力</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>阶段 1：共同地基</strong></td>
            <td><a href="#/lec00">第 0 讲</a> · <a href="#/lec01">第 1 讲</a> · <a href="#/lec02">第 2 讲</a></td>
            <td><a href="#/lab/lab01">lab01</a> · <a href="#/lab/lab02">lab02</a></td>
            <td>掌握 SE(3)、虚功对偶 τ = JᵀF、奇异点 DLS-IK 与拉格朗日操纵器方程、接触摩擦锥</td>
          </tr>
          <tr>
            <td><strong>阶段 2：路径一小脑</strong></td>
            <td><a href="#/lec03">第 3 讲</a> · <a href="#/lec04">第 4 讲</a> · <a href="#/lec05">第 5 讲</a></td>
            <td><a href="#/lab/lab02">lab02</a> · <a href="#/lab/lab03">lab03</a> · <a href="#/lab/lab04">lab04</a> · <a href="#/lab/lab05">lab05</a></td>
            <td>手写能量塑形+LQR、iLQR+MPC 抗踹、被动行走极限环与域随机化 Sim-to-Real PPO</td>
          </tr>
          <tr>
            <td><strong>阶段 3：路径二大脑</strong></td>
            <td><a href="#/lec06">第 6 讲</a> · <a href="#/lec07">第 7 讲</a> · <a href="#/lec08">第 8 讲</a></td>
            <td><a href="#/lab/lab06">lab06</a> · <a href="#/lab/lab07">lab07</a></td>
            <td>复现 O(εT²) 复合误差与 DAgger 纠偏，用 PyTorch 训练 Flow Matching 绕障策略对比 MSE 撞墙</td>
          </tr>
          <tr>
            <td><strong>阶段 4：终极大合流</strong></td>
            <td><a href="#/lec09">第 9 讲：双路径大合流</a></td>
            <td><a href="#/labs">全 7 实验画廊</a></td>
            <td>设计 10Hz VLM + 50Hz Flow + 1000Hz 全身 RL/阻抗力控 + CBF-QP 物理安全护栏架构</td>
          </tr>
        </tbody>
      </table>
    </div>
  `;
  buildTOC(container);
}

async function fetchMarkdown(path) {
  if (mdCache.has(path)) return mdCache.get(path);
  const res = await fetch(path);
  if (!res.ok) throw new Error(`无法加载 ${path} (HTTP ${res.status})`);
  const txt = await res.text();
  mdCache.set(path, txt);
  return txt;
}

async function renderMarkdownPage(item) {
  const container = document.getElementById("page-container");
  container.innerHTML = `<div class="loading-state">正在加载《${item.title}》...</div>`;

  try {
    const raw = await fetchMarkdown(item.file);
    const html = renderMarkdownWithMath(raw);

    const idx = FLAT_ITEMS.findIndex((x) => x.id === item.id);
    const prev = idx > 0 ? FLAT_ITEMS[idx - 1] : null;
    const next = idx < FLAT_ITEMS.length - 1 ? FLAT_ITEMS[idx + 1] : null;
    const isDone = completedSet.has(item.id);

    container.innerHTML = `
      <div class="article-meta-bar">
        <span class="path-tag ${item.badgeClass}">${item.badge}</span>
        <button id="complete-toggle-btn" class="complete-btn ${isDone ? "done" : ""}">
          ${isDone ? "✓ 已学完本节" : "○ 标记为已学完"}
        </button>
      </div>
      <article class="markdown-body">${html}</article>
      <div class="pager-bar">
        ${
          prev
            ? `<a class="pager-card prev" href="#/${prev.id}">
                 <div class="pager-dir">← 上一节</div>
                 <div class="pager-title">${prev.title}</div>
               </a>`
            : `<div></div>`
        }
        ${
          next
            ? `<a class="pager-card next" href="#/${next.id}">
                 <div class="pager-dir">下一节 →</div>
                 <div class="pager-title">${next.title}</div>
               </a>`
            : `<div></div>`
        }
      </div>
    `;

    document.getElementById("complete-toggle-btn").addEventListener("click", () => toggleComplete(item.id));
    await postProcessArticle(container.querySelector(".markdown-body"));
  } catch (err) {
    container.innerHTML = `
      <div class="markdown-body">
        <h2>页面加载失败</h2>
        <p>${err.message}</p>
        <p>如果你是在本地直接双击打开 <code>index.html</code>（<code>file://</code> 协议），浏览器会拦截本地 Markdown 读取。请在项目根目录运行 <code>python -m http.server 8000</code> 后访问 <code>http://localhost:8000</code>，或部署到 GitHub Pages 访问！</p>
      </div>
    `;
  }
}

function renderLabsGallery() {
  const container = document.getElementById("page-container");
  const cardsHtml = LABS.map(
    (lab) => `
    <article class="lab-card" id="${lab.id}">
      <div class="lab-card-head">
        <div>
          <span class="path-tag ${lab.badgeClass}">${lab.badge}</span>
          <h2>${lab.title}</h2>
          <p>${lab.summary}</p>
        </div>
        <div style="display:flex;gap:8px;">
          <a class="btn-small" href="#/${lab.lectureId}">📖 对应讲义</a>
          <a class="btn-small" href="#/lab/${lab.id}">💻 查看完整源码</a>
        </div>
      </div>
      <div class="lab-figure-wrap">
        <img class="lab-figure" src="${lab.image}" alt="${lab.title}" data-caption="${lab.title}" loading="lazy" />
        <div class="lab-figure-hint">点击图片可全屏放大查看细节</div>
      </div>
      <div class="lab-card-foot">
        <code class="cmd-box">python ${lab.script}</code>
        <button class="btn-small copy-cmd-btn" data-cmd="python ${lab.script}">📋 复制运行命令</button>
      </div>
    </article>
  `
  ).join("");

  container.innerHTML = `
    <div style="margin-bottom:22px;">
      <span class="path-tag labs">7 个零黑盒白盒实证实验</span>
      <h1 style="margin:8px 0 6px;font-size:1.75rem;">动手实验画廊与可运行 Python 源码</h1>
      <p style="margin:0;color:var(--text-muted);">所有实验均仅依赖标准 <code>numpy / scipy / torch / matplotlib</code>，无需外部黑盒物理引擎，点击任意实验即可查看高清仿真结果图与完整注释源码。</p>
    </div>
    <div class="labs-grid">${cardsHtml}</div>
  `;

  container.querySelectorAll(".lab-figure").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.dataset.caption));
  });
  container.querySelectorAll(".copy-cmd-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      navigator.clipboard?.writeText(btn.dataset.cmd);
      btn.textContent = "✓ 已复制";
      setTimeout(() => (btn.textContent = "📋 复制运行命令"), 1500);
    });
  });

  buildTOC(container);
}

async function renderLabDetail(labId) {
  const lab = LABS.find((l) => l.id === labId);
  if (!lab) return renderLabsGallery();

  const container = document.getElementById("page-container");
  container.innerHTML = `<div class="loading-state">正在加载实验源码 ${lab.script}...</div>`;

  let codeText = codeCache.get(lab.script);
  if (!codeText) {
    const res = await fetch(lab.script);
    codeText = res.ok ? await res.text() : `# 无法加载源码 ${lab.script}`;
    codeCache.set(lab.script, codeText);
  }

  const escaped = codeText
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  container.innerHTML = `
    <div class="article-meta-bar">
      <a class="btn-small" href="#/labs">← 返回全部 7 个实验画廊</a>
      <a class="btn-small" href="#/${lab.lectureId}">📖 阅读对应理论讲义</a>
    </div>
    <div class="lab-card" style="margin-bottom:20px;">
      <div class="lab-card-head">
        <div>
          <span class="path-tag ${lab.badgeClass}">${lab.badge}</span>
          <h2>${lab.title}</h2>
          <p>${lab.summary}</p>
        </div>
      </div>
      <div class="lab-figure-wrap">
        <img class="lab-figure" src="${lab.image}" alt="${lab.title}" data-caption="${lab.title}" />
        <div class="lab-figure-hint">点击图片可全屏放大查看实验输出</div>
      </div>
      <div class="lab-card-foot">
        <code class="cmd-box">python ${lab.script}</code>
        <button id="copy-code-btn" class="btn-small">📋 复制全部 Python 源码</button>
      </div>
    </div>
    <div class="markdown-body" style="padding:20px 24px;">
      <h2 style="margin-top:0;">完整白盒源码：<code>${lab.script}</code></h2>
      <pre><code class="language-python">${escaped}</code></pre>
    </div>
  `;

  const img = container.querySelector(".lab-figure");
  img.addEventListener("click", () => openLightbox(img.src, img.dataset.caption));
  document.getElementById("copy-code-btn").addEventListener("click", (e) => {
    navigator.clipboard?.writeText(codeText);
    e.target.textContent = "✓ 源码已复制";
    setTimeout(() => (e.target.textContent = "📋 复制全部 Python 源码"), 1600);
  });

  if (window.hljs) {
    container.querySelectorAll("pre code").forEach((el) => window.hljs.highlightElement(el));
  }
  buildTOC(container);
}

// ==================== Lightbox ====================
function openLightbox(src, caption) {
  const lb = document.getElementById("lightbox");
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-caption").textContent = caption || "";
  lb.classList.remove("hidden");
}

function closeLightbox() {
  document.getElementById("lightbox").classList.add("hidden");
}

// ==================== Client-Side Full-Text Search ====================
let searchIndexReady = false;
async function ensureSearchIndex() {
  if (searchIndexReady) return;
  await Promise.all(
    TRACKABLE_ITEMS.map(async (it) => {
      try {
        await fetchMarkdown(it.file);
      } catch {}
    })
  );
  searchIndexReady = true;
}

async function handleSearch(query) {
  const dropdown = document.getElementById("search-results");
  const q = query.trim().toLowerCase();
  if (!q) {
    dropdown.classList.add("hidden");
    return;
  }
  await ensureSearchIndex();

  const matches = [];
  for (const item of TRACKABLE_ITEMS) {
    const content = mdCache.get(item.file) || "";
    const idx = content.toLowerCase().indexOf(q);
    if (item.title.toLowerCase().includes(q) || idx !== -1) {
      const start = Math.max(0, idx - 35);
      const snippet = idx !== -1 ? content.slice(start, idx + 95).replace(/[#*`$\n]+/g, " ") : item.title;
      matches.push({ id: item.id, title: item.title, snippet });
    }
  }
  for (const lab of LABS) {
    if (lab.title.toLowerCase().includes(q) || lab.summary.toLowerCase().includes(q)) {
      matches.push({ id: `lab/${lab.id}`, title: lab.title, snippet: lab.summary });
    }
  }

  if (!matches.length) {
    dropdown.innerHTML = `<div class="search-item"><div class="search-item-title">未找到匹配结果</div></div>`;
  } else {
    dropdown.innerHTML = matches
      .slice(0, 8)
      .map(
        (m) => `
      <a class="search-item" href="#/${m.id}">
        <div class="search-item-title">${m.title}</div>
        <div class="search-item-snippet">${m.snippet}</div>
      </a>`
      )
      .join("");
  }
  dropdown.classList.remove("hidden");
}

// ==================== Mobile Drawer & Router ====================
function closeMobileSidebar() {
  document.getElementById("sidebar").classList.remove("open");
  document.getElementById("sidebar-backdrop").classList.add("hidden");
}

async function router() {
  const rawHash = (location.hash || "#/home").replace(/^#\/?/, "");
  window.scrollTo({ top: 0, behavior: "instant" });

  if (rawHash.startsWith("lab/")) {
    renderSidebar("labs");
    await renderLabDetail(rawHash.slice(4));
    return;
  }

  const item = FLAT_ITEMS.find((it) => it.id === rawHash) || FLAT_ITEMS[0];
  renderSidebar(item.id);

  if (item.isHome) {
    await renderHome();
  } else if (item.isLabs) {
    renderLabsGallery();
  } else {
    await renderMarkdownPage(item);
  }
}

// ==================== Bootstrap ====================
window.addEventListener("DOMContentLoaded", () => {
  const savedTheme = localStorage.getItem(STORAGE_KEY_THEME) || "light";
  applyTheme(savedTheme);

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme");
    applyTheme(curr === "dark" ? "light" : "dark");
    router(); // Re-render Mermaid with updated theme
  });

  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  menuBtn.addEventListener("click", () => {
    sidebar.classList.toggle("open");
    backdrop.classList.toggle("hidden");
  });
  backdrop.addEventListener("click", closeMobileSidebar);

  document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
  document.getElementById("lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      document.getElementById("search-results").classList.add("hidden");
    }
    if (e.key === "/" && document.activeElement.tagName !== "INPUT") {
      e.preventDefault();
      document.getElementById("search-input").focus();
    }
  });

  const searchInput = document.getElementById("search-input");
  searchInput.addEventListener("input", (e) => handleSearch(e.target.value));
  searchInput.addEventListener("focus", () => ensureSearchIndex());
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap")) {
      document.getElementById("search-results").classList.add("hidden");
    }
  });

  window.addEventListener("hashchange", () => {
    document.getElementById("search-results").classList.add("hidden");
    router();
  });

  router();
});
