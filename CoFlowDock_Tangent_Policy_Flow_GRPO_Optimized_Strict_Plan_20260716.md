# CoFlowDock Tangent-Policy Flow-GRPO

## Pocket-Conditioned Online Reinforcement Post-Training for Multi-DOF Flexible Docking

**推荐简称：TPFlow-GRPO**  
**完整名称：Pocket-Conditioned Tangent-Policy Flow Group Relative Policy Optimization**  
**中文：口袋条件化切空间策略 Flow-GRPO**  
**文档日期：2026-07-16**  
**适用项目：CoFlowDock / MultiFlowDock 的 predicted-pocket-conditioned local refinement 阶段**

---

# 0. 执行摘要

CoFlowDock 的正式推理分为两个解耦阶段：

\[
(P,G)
\xrightarrow[\text{frozen}]{\text{Pocket Locator}}
\hat b
\xrightarrow[\text{frozen}]{\text{Direct Placement}}
x_K
\xrightarrow[\text{trainable}]{\text{Multi-DOF Flow Refinement}}
x_0,
\]

其中：

- \(P\)：apo receptor；
- \(G\)：ligand graph / identity；
- \(\hat b\)：冻结 locator 预测的 top-1 pocket condition；
- \(x_K\)：配体已放入预测口袋后的局部初始状态；
- \(x_0\)：最终 refined holo-like complex。

强化后训练只优化最后一个条件分布：

\[
p_\theta(x_0\mid x_K,P,G,\hat b),
\]

不更新 Pocket Locator，不让局部精修器跨蛋白表面重新寻找口袋。

原始精修过程是确定性 Flow ODE：

\[
\dot x_t=V_\theta(x_t,t,c).
\]

确定性 ODE 没有普通的随机策略概率，不能直接使用标准 GRPO。TPFlow-GRPO 的核心做法是：

1. 将现有 integrator 在每一步产生的多自由度增量定义为策略均值；
2. 在与各自由度一致的切空间坐标中采样显式随机动作；
3. 通过现有 \(SO(3)\) 指数映射、周期角 wrap 和安全约束更新复合物；
4. 保存真实采样动作及旧策略 log-probability；
5. 对每条终态结构计算机制分解 reward；
6. 通过 reference-gated group advantage 判断哪些轨迹值得强化；
7. 使用精确 action likelihood ratio、PPO clipping、解析 reference KL 和监督 FM replay 更新 Dynamic StateFlow / Strict SE(3) Decoder；
8. 正式推理时关闭探索噪声，恢复确定性 Flow refinement。

主方法为：

\[
\boxed{\text{TPFlow-GRPO}}
\]

低风险基线保留为：

\[
\boxed{\text{Reward-Weighted Flow Matching}}
\]

未来理论扩展才考虑完整的：

\[
\boxed{\text{same-marginal manifold ODE-to-SDE}}
\]

---

# 1. 相比旧方案的关键修正

旧 `PC-MART-AWFM` 方案曾使用：

\[
\ell_{\mathrm{FM}}(\theta)
=
-\mathcal L_{\mathrm{FM}}(\theta)
\]

并构造：

\[
\exp
\left[
\ell_{\mathrm{FM}}(\theta)
-
\ell_{\mathrm{FM}}(\theta_{\mathrm{old}})
\right]
\]

作为 PPO/GRPO ratio。

这个量最多是 Flow Matching surrogate，不能严格解释为：

\[
\frac{\pi_\theta(a\mid s)}
{\pi_{\theta_{\mathrm{old}}}(a\mid s)}.
\]

优化后的 TPFlow-GRPO 删除这一解释，改为显式定义随机策略：

\[
z_k
\sim
\pi_\theta(\cdot\mid s_k),
\]

并直接计算：

\[
\rho_{i,k}(\theta)
=
\frac{
\pi_\theta(z_{i,k}\mid s_{i,k})
}{
\pi_{\theta_{\mathrm{old}}}(z_{i,k}\mid s_{i,k})
}.
\]

因此，主方法具有真正的：

- online rollout；
- stochastic policy；
- exact sampled-action log-probability；
- old-to-new policy ratio；
- clipped policy-gradient update；
- analytic reference KL。

同时必须明确：

> TPFlow-GRPO 不声称其随机过程与原确定性 Flow ODE 在所有时刻具有相同边缘分布。

原始 Flow-GRPO 在欧氏 Rectified Flow 上推导了 marginal-preserving ODE-to-SDE；TPFlow-GRPO 则针对分子多自由度状态显式定义切空间策略。二者共享在线 Flow RL 的核心思想，但理论声明不同。

---

# 2. 任务边界与冻结模块

## 2.1 冻结定位条件

给定 apo receptor \(P\) 和 ligand \(G\)，冻结 locator：

\[
\hat b
=
\mathcal L_\phi(P,G),
\qquad
\nabla_\phi \mathcal L_{\mathrm{RL}}=0.
\]

冻结 placement operator：

\[
x_K
\sim
p_{\mathrm{local-init}}
(x\mid P,G,\hat b).
\]

允许的局部初始化随机性包括：

- ligand conformer；
- predicted-pocket-local orientation；
- ligand torsion；
- 小幅 pocket-center jitter；
- 与正式推理相同的 local placement contract。

禁止：

- whole-protein random placement；
- 从远离预测口袋的位置开始；
- 让 refiner 跨蛋白迁移到另一个口袋；
- 使用真实 holo pocket center 作为 forward condition；
- 用 RL 梯度更新 locator。

## 2.2 条件变量

定义条件：

\[
c
=
(P,G,\hat b,H_{\mathrm{static}}),
\]

其中 \(H_{\mathrm{static}}\) 是 Static Trunk / Holo-like Prior Encoder 的静态表征。

第一阶段推荐冻结：

```text
Pocket Locator
Direct placement logic
Static Trunk
Terminal NCI scorer
Terminal affinity scorer
Frozen reference refiner
Protein chi/frame heads
```

第一阶段只训练：

```text
Dynamic StateFlow 后部
Strict SE(3) Decoder ligand path
ligand translation head
ligand rotation head
ligand torsion head
```

StaticTrunkFusion 是否开放，应放到稳定后的小学习率消融中，而不是第一轮同时更新。

---

# 3. 多自由度状态空间

## 3.1 Ligand-only 第一阶段

对具有 \(m\) 个有效 rotatable bonds 的 ligand：

\[
x
=
(r,R,\varphi),
\]

其中：

\[
r\in\mathbb R^3,
\qquad
R\in SO(3),
\qquad
\varphi\in\mathbb T^m,
\]

\[
\mathbb T^m=(S^1)^m.
\]

状态空间：

\[
\boxed{
\mathcal M_L
=
\mathbb R^3
\times SO(3)
\times\mathbb T^m
}
\]

对应神经向量场：

\[
V_\theta(x,t,c)
=
\left(
v_{\mathrm{tr}},
\omega,
\dot\varphi
\right).
\]

## 3.2 加入局部受体自由度

若 rollout group 中固定：

- active chi 数 \(q\)；
- local residue-frame 数 \(n\)；

完整状态写为：

\[
x
=
\left(
r,R,\varphi,\chi,
\{u_j,Q_j\}_{j=1}^{n}
\right),
\]

其中：

\[
\chi\in\mathbb T^q,
\qquad
u_j\in\mathbb R^3,
\qquad
Q_j\in SO(3).
\]

完整 group-specific 状态空间：

\[
\boxed{
\mathcal M_{m,q,n}
=
\mathbb R^3
\times SO(3)
\times\mathbb T^m
\times\mathbb T^q
\times(\mathbb R^3)^n
\times SO(3)^n
}
\]

对应输出：

\[
V_\theta
=
\left(
v_{\mathrm{tr}},
\omega,
\dot\varphi,
\dot\chi,
v_{\mathrm{res}},
\omega_{\mathrm{res}}
\right).
\]

## 3.3 固定 action support

对每个 rollout group \(g\)，在开始采样前冻结：

\[
M_g
=
\left(
M_{\mathrm{tor}},
M_{\chi},
M_{\mathrm{res}}
\right).
\]

动作维数：

\[
d_g
=
3+3+m_g+q_g+3n_g+3n_g.
\]

同一个 group 的：

- 所有 candidate trajectories；
- old-policy log-prob 计算；
- 当前 policy replay；
- reference KL；

必须使用相同 \(M_g\)。

若 runtime interface selection 发生变化，可更新环境表征，但不得悄悄改变已采样 trajectory 的 action support。若 support 无法保持一致，该 trajectory 不进入 GRPO ratio。

---

# 4. 原监督 Flow Matching 的形式

## 4.1 DOF-native path

训练期真实 holo target 记为 \(x_0^\star\)，pocket-local start 记为 \(x_K\)。

定义：

\[
x_t
=
\Psi_t(x_0^\star,x_K),
\qquad
t\in[0,1].
\]

### Translation

\[
r_t=(1-t)r_0^\star+t r_K.
\]

### Rotation

令：

\[
\Omega
=
\operatorname{Log}
\left(
R_K(R_0^\star)^{-1}
\right)^\vee.
\]

一种路径为：

\[
R_t
=
\operatorname{Exp}
(t\widehat\Omega)R_0^\star.
\]

旋转的左乘或右乘约定必须与当前 inference integrator 完全一致，不能在 RL 模块中自行更换 reference frame。

### Periodic torsion

\[
\Delta_{\mathbb T}
=
\operatorname{wrap}
(\varphi_K-\varphi_0^\star)
\in(-\pi,\pi]^m,
\]

\[
\varphi_t
=
\operatorname{wrap}
\left(
\varphi_0^\star+t\Delta_{\mathbb T}
\right).
\]

protein chi 和 residue-frame rotation 分别使用周期角与项目既有 \(SO(3)\) 约定。

## 4.2 State-consistent target

目标向量场：

\[
U^\star(x_t,t)
=
\frac{d}{dt}
\Psi_t(x_0^\star,x_K)
\in T_{x_t}\mathcal M.
\]

监督损失：

\[
\boxed{
\mathcal L_{\mathrm{FM}}(\theta)
=
\mathbb E
\left[
\left\|
V_\theta(x_t,t,c)
-
U^\star(x_t,t)
\right\|_g^2
\right].
}
\]

所有 torsion、chi、residue-frame target 必须从真正送入 forward 的 current state \(x_t\) 重新计算，继续遵守项目已有的 `current_geom` 原则。

---

# 5. Tangent-Policy：概率从哪里来

## 5.1 确定性 integrator mean

时间网格：

\[
1=t_K>t_{K-1}>\cdots>t_0=0,
\qquad
h_k=t_k-t_{k-1}>0.
\]

定义：

\[
m_{\theta,k}(s_k)
=
\operatorname{StepIncrement}_\theta
(x_k,t_k,c),
\]

其中 `StepIncrement` 是项目真实使用的 Euler 或 Heun whole-step increment。

它不是单纯网络原始输出，而应完整复用正式 integrator 的：

- time direction；
- scale；
- Euler/Heun 组合；
- canonical DOF convention；
- local masks；
- existing step contract。

零噪声时必须满足：

\[
x_{k-1}^{\mathrm{det}}
=
F_k
\left(
x_k,
\mathcal C_{s_k}
(m_{\theta,k})
\right),
\]

与当前确定性推理逐步一致。

## 5.2 Raw policy action

定义 RL state：

\[
s_k
=
(c,t_k,x_k,M_g).
\]

定义 raw tangent action：

\[
z_k
=
\left(
z_k^{\mathrm{tr}},
z_k^{\mathrm{rot}},
z_k^{\mathrm{tor}},
z_k^\chi,
z_k^{\mathrm{res,tr}},
z_k^{\mathrm{res,rot}}
\right)
\in\mathbb R^{d_g}.
\]

策略：

\[
\boxed{
z_k
=
m_{\theta,k}(s_k)
+
\sqrt{h_k}\,S_k\epsilon_k,
\qquad
\epsilon_k\sim\mathcal N(0,I)
}
\]

即：

\[
\boxed{
\pi_\theta(z_k\mid s_k)
=
\mathcal N
\left(
z_k;
m_{\theta,k}(s_k),
h_k\Lambda_k
\right),
\qquad
\Lambda_k=S_kS_k^\top.
}
\]

使用 \(\sqrt{h_k}\) 缩放噪声的原因是：当训练 rollout 的步数变化时，随机增量随时间步长一致缩放，避免将同一个 \(\sigma\) 生硬用于不同离散步数。

第一版采用固定 block-diagonal covariance：

\[
\Lambda_k
=
\operatorname{diag}
\left(
\sigma_{\mathrm{tr},k}^2I_3,
\sigma_{\mathrm{rot},k}^2I_3,
\sigma_{\mathrm{tor},k}^2I_m,
\sigma_{\chi,k}^2I_q,
\sigma_{\mathrm{res,tr},k}^2I_{3n},
\sigma_{\mathrm{res,rot},k}^2I_{3n}
\right).
\]

第一版不学习方差。探索强度由外部 schedule 控制。

## 5.3 Rotation 坐标约定

rotation action：

\[
z_k^{\mathrm{rot}}\in\mathbb R^3
\cong\mathfrak{so}(3).
\]

必须明确当前 decoder 的 \(\omega\) 属于：

- spatial / world-frame left-trivialized coordinates；或
- body-frame right-trivialized coordinates。

RL policy、log-prob 和 state update 必须使用同一种约定。

文档中用统一映射表示：

\[
R_{k-1}
=
\operatorname{RotUpdate}
(R_k,a_k^{\mathrm{rot}}),
\]

而不是在未审计代码前擅自认定左乘或右乘。

## 5.4 Raw action 与 executed action

为了兼容现有 step clipping 和 cumulative caps，区分：

\[
z_k
=
\text{raw sampled policy action},
\]

\[
a_k
=
\mathcal C_{s_k}(z_k)
=
\text{executed safe action}.
\]

其中 \(\mathcal C_{s_k}\) 是确定性安全变换，包括：

- per-step norm cap；
- torsion/chi increment cap；
- stable-core zero mask；
- residue-frame cumulative cap；
- optional bounded squashing。

环境 transition：

\[
x_{k-1}
=
F_k(x_k,a_k)
=
F_k
\left(
x_k,\mathcal C_{s_k}(z_k)
\right).
\]

**策略概率始终对 raw action \(z_k\) 计算。**

这意味着即使环境对 raw action 做确定性 clipping，仍然可以严格写：

\[
\pi_\theta(z_k\mid s_k).
\]

无需错误地把 clipped action 按未截断 Gaussian 重新计算概率，也不必在第一版实现高维 truncated Gaussian 正规化常数。

不过，若大量 raw actions 被 clipping，策略梯度的有效性会下降，因此必须记录：

```text
action_saturation_rate
per-DOF clip rate
mean raw-to-executed change
cumulative-cap hit rate
```

建议正式训练时 saturation rate 保持较低。

---

# 6. 几何 transition

给定 executed action \(a_k\)：

## Ligand translation

\[
r_{k-1}
=
r_k+a_k^{\mathrm{tr}}.
\]

## Ligand rotation

\[
R_{k-1}
=
\operatorname{RotUpdate}
(R_k,a_k^{\mathrm{rot}}),
\qquad
R_{k-1}\in SO(3).
\]

若当前项目使用左乘：

\[
R_{k-1}
=
\operatorname{Exp}
(\widehat{a_k^{\mathrm{rot}}})R_k.
\]

若当前项目使用右乘：

\[
R_{k-1}
=
R_k
\operatorname{Exp}
(\widehat{a_k^{\mathrm{rot}}}).
\]

二者只能选择与现有 integrator 一致的一个。

## Ligand torsion

\[
\varphi_{k-1}
=
\operatorname{wrap}
\left(
\varphi_k+a_k^{\mathrm{tor}}
\right).
\]

## Active chi

\[
\chi_{k-1}
=
\operatorname{wrap}
\left(
\chi_k+a_k^\chi
\right).
\]

## Residue frame

\[
u_{j,k-1}
=
u_{j,k}
+
a_{j,k}^{\mathrm{res,tr}},
\]

\[
Q_{j,k-1}
=
\operatorname{RotUpdate}
(Q_{j,k},a_{j,k}^{\mathrm{res,rot}}).
\]

最终通过项目现有 canonical-DOF-to-coordinate 几何函数更新 ligand / protein coordinates。

---

# 7. MDP 的严格定义

定义有限时域 MDP：

\[
\mathfrak M
=
(\mathcal S,\mathcal Z,\rho_K,P,\mathcal R,K).
\]

## State

\[
s_k=(c,t_k,x_k,M_g).
\]

## Raw action

\[
z_k\in\mathcal Z(s_k)=\mathbb R^{d_g}.
\]

## Policy

\[
z_k\sim\pi_\theta(\cdot\mid s_k).
\]

## Executed action

\[
a_k=\mathcal C_{s_k}(z_k).
\]

## Transition

\[
P(s_{k-1}\mid s_k,z_k)
=
\delta
\left[
x_{k-1}
-
F_k
\left(
x_k,\mathcal C_{s_k}(z_k)
\right)
\right]
\delta_{t_{k-1}}
\delta_c
\delta_{M_g}.
\]

## Initial state

\[
s_K
\sim
p(c)
p_{\mathrm{local-init}}(x_K\mid c)
\delta_{t_K}
\delta_{M_g}.
\]

## Terminal reward

\[
R_k
=
\begin{cases}
\mathcal R(\tau,x_0,c),&k=0,\\
0,&k>0.
\end{cases}
\]

轨迹：

\[
\tau
=
(s_K,z_K,s_{K-1},z_{K-1},\ldots,s_0).
\]

轨迹概率：

\[
p_\theta(\tau\mid s_K)
=
\prod_{k=1}^{K}
\pi_\theta(z_k\mid s_k),
\]

因为给定 raw action 后，环境 transition 是确定性的。

---

# 8. 精确 action log-probability

对 group \(g\)：

\[
\Sigma_k=h_k\Lambda_k.
\]

精确 log-prob：

\[
\boxed{
\log\pi_\theta(z_k\mid s_k)
=
-\frac12
\left[
(z_k-m_{\theta,k})^\top
\Sigma_k^{-1}
(z_k-m_{\theta,k})
+
\log\det(2\pi\Sigma_k)
\right].
}
\]

分块计算：

\[
\log\pi_\theta
=
\sum_{d\in\mathcal D}
\log\pi_{\theta,d},
\]

\[
\mathcal D
=
\{
\mathrm{tr},
\mathrm{rot},
\mathrm{tor},
\chi,
\mathrm{res,tr},
\mathrm{res,rot}
\}.
\]

对第 \(i\) 条 trajectory、第 \(k\) 步：

\[
\boxed{
\rho_{i,k}(\theta)
=
\exp
\left[
\log\pi_\theta(z_{i,k}\mid s_{i,k})
-
\log\pi_{\theta_{\mathrm{old}}}
(z_{i,k}\mid s_{i,k})
\right].
}
\]

这里的 ratio 是真实 sampled-action likelihood ratio，不再使用 FM loss 代替。

数值实现：

\[
\Delta\ell_{i,k}
=
\operatorname{clip}
\left(
\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}},
-\ell_{\max},\ell_{\max}
\right),
\]

\[
\rho_{i,k}
=
e^{\Delta\ell_{i,k}}.
\]

必须通过单元测试验证：

\[
\theta=\theta_{\mathrm{old}}
\quad\Rightarrow\quad
\rho_{i,k}\approx1.
\]

---

# 9. Reward：结构如何得到分数

Reward evaluator 不是必须为神经网络。第一阶段优先使用冻结、可审计、不可微的几何与物理化学函数：

\[
\mathcal R
=
\mathcal R(x_0,\tau,x_K,x^\star,\hat b).
\]

其中：

- \(x^\star\) 只在训练期 oracle reward 中使用；
- \(x^\star\) 不进入模型 forward condition；
- 正式推理不运行 reward evaluator。

## 9.1 两类 reward

### Label-based training-only reward

需要 holo label：

- symmetry-corrected ligand RMSD improvement；
- native interaction / PLIF recovery；
- holo torsion / orientation agreement。

### Label-free structural reward

不需要 holo：

- pocket retention；
- protein–ligand clash；
- ligand strain；
- bond/angle/planarity validity；
- local protein geometry；
- stable-core drift；
- path oscillation。

第一阶段应同时包含 label-based 和 label-free 项，避免模型只学 RMSD 或只学降低 clash。

## 9.2 数值错误与结构失败必须分开

### Numerical / implementation failure

例如：

```text
NaN / Inf
shape mismatch
illegal indexing
corrupted topology
```

这类 trajectory 从 RL batch 中排除并单独计数，不能当作正常的低 reward 样本。

### Semantic structural failure

例如：

```text
ligand leaves selected pocket
severe protein–ligand overlap
extreme ligand strain
excessive protein deformation
```

这类 trajectory 应给予显著负 terminal reward，并可提前终止，从而让策略学习避免这些动作。

## 9.3 Pose improvement

symmetry-corrected RMSD：

\[
d_{\mathrm{sym}}(x,x^\star)
=
\min_{\pi\in\mathcal G_L}
\left[
\frac1{N_L}
\sum_{a=1}^{N_L}
\|
r_a(x)-r_{\pi(a)}(x^\star)
\|_2^2
\right]^{1/2}.
\]

相对改善：

\[
R_{\mathrm{pose}}
=
\frac{
d_{\mathrm{sym}}(x_K,x^\star)
-
d_{\mathrm{sym}}(x_0,x^\star)
}{
d_{\mathrm{sym}}(x_K,x^\star)+\epsilon
}.
\]

## 9.4 Interaction recovery

真实 holo interaction set：

\[
\mathcal I^\star.
\]

候选 interaction set：

\[
\mathcal I(x_0).
\]

\[
P_{\mathrm{int}}
=
\frac{
|\mathcal I(x_0)\cap\mathcal I^\star|
}{
|\mathcal I(x_0)|+\epsilon
},
\]

\[
Q_{\mathrm{int}}
=
\frac{
|\mathcal I(x_0)\cap\mathcal I^\star|
}{
|\mathcal I^\star|+\epsilon
}.
\]

\[
R_{\mathrm{int}}
=
\frac{
(1+\beta_I^2)
P_{\mathrm{int}}Q_{\mathrm{int}}
}{
\beta_I^2P_{\mathrm{int}}+Q_{\mathrm{int}}+\epsilon
}.
\]

必须同时惩罚 false contact 和 overpacking，不能只奖励接触数量。

## 9.5 Clash relief

\[
E_{\mathrm{clash}}(x)
=
\frac1{|\mathcal P|}
\sum_{(i,j)\in\mathcal P}
\operatorname{softplus}
\left(
\frac{
d_{ij}^{\mathrm{vdW}}
-\delta
-d_{ij}(x)
}{
\tau_c
}
\right)^2.
\]

\[
R_{\mathrm{clash}}
=
E_{\mathrm{clash}}(x_K)
-
E_{\mathrm{clash}}(x_0).
\]

只有 pocket retained 时，clash relief 才允许成为正项：

\[
R_{\mathrm{clash}}^{\mathrm{gated}}
=
\mathbf1[
d_{\mathrm{pocket}}(x_0)\le d_{\max}
]
R_{\mathrm{clash}}.
\]

## 9.6 Pocket retention

\[
d_{\mathrm{pocket}}(x)
=
\|
c_L(x)-\hat c_{\mathrm{pocket}}
\|_2.
\]

soft reward：

\[
R_{\mathrm{pocket}}
=
-
\operatorname{softplus}
\left(
\frac{
d_{\mathrm{pocket}}(x_0)-d_{\max}
}{
\tau_p
}
\right).
\]

若：

\[
d_{\mathrm{pocket}}(x_k)>d_{\mathrm{hard}},
\]

可提前终止并给予负 reward。

## 9.7 Ligand strain

若使用冻结的 ligand energy / strain evaluator：

\[
R_{\mathrm{strain}}
=
-
\frac{
\max
\left(
0,
E_L(x_0)-E_L^{\mathrm{ref}}
\right)
}{
s_E
}.
\]

也可加入 torsion statistical potential：

\[
R_{\mathrm{tor-prior}}
=
-\frac1m
\sum_{j=1}^{m}
\psi_j(\varphi_{0,j}).
\]

## 9.8 Protein stability

开放 protein DOF 后：

\[
R_{\mathrm{protein}}
=
-\lambda_{\mathrm{core}}D_{\mathrm{core}}
-\lambda_{\mathrm{outside}}D_{\mathrm{outside}}
-\lambda_{\mathrm{rotamer}}P_{\mathrm{invalid}}.
\]

不能简单奖励“protein 完全不动”，而应要求 protein motion 与 ligand improvement 耦合：

\[
R_{\mathrm{couple}}
=
\Delta Q_{\mathrm{ligand}}
\exp
\left(
-\frac{D_{\mathrm{local}}}{\tau_D}
\right).
\]

## 9.9 Path regularity

在 canonical DOF 坐标中：

\[
C_{\mathrm{osc}}
=
\frac1{K-1}
\sum_{k=2}^{K}
\|
a_{k-1}-a_k
\|_g^2.
\]

\[
R_{\mathrm{path}}
=
-\lambda_{\mathrm{osc}}C_{\mathrm{osc}}
-\lambda_{\mathrm{late}}
\sum_{k\in\mathcal K_{\mathrm{late}}}
\|a_k\|_g^2.
\]

这只表示生成路径 regularity，不表示真实物理时间或 MD 动力学。

## 9.10 Reward normalization

每个 component 使用 reward-audit calibration split 上预先计算并冻结的统计量：

\[
\bar R_j
=
\operatorname{clip}
\left(
\frac{R_j-\mu_j}{s_j+\epsilon},
-c_j,c_j
\right).
\]

总 reward：

\[
\boxed{
R(\tau)
=
\sum_j w_j\bar R_j
-
\lambda_{\mathrm{leave}}I_{\mathrm{leave}}
-
\lambda_{\mathrm{severe}}I_{\mathrm{severe}}
}
\]

第一阶段 ligand-only 起始权重可采用：

```text
pose improvement         0.30–0.40
interaction recovery     0.20–0.30
clash relief             0.15–0.25
ligand strain            0.05–0.15
pocket retention         0.05–0.15
```

这些只作为 sweep 起点，不是理论常数。

---

# 10. Group rollout 与 reference 的两个不同作用

## 10.1 在线 candidate group

同一个：

- condition \(c\)；
- pocket-local start \(x_K\)；
- fixed support \(M_g\)；

使用旧策略采样：

\[
\tau_i
\sim
\pi_{\theta_{\mathrm{old}}},
\qquad
i=1,\ldots,G.
\]

得到：

\[
R_i=R(\tau_i).
\]

## 10.2 Reference role A：reward floor

冻结监督模型从相同 \(x_K\)、使用相同 rollout step schedule、零探索噪声运行：

\[
\tau_{\mathrm{ref}}
=
\operatorname{DetRefine}
(\theta_{\mathrm{ref}},x_K,c).
\]

\[
R_{\mathrm{ref}}
=
R(\tau_{\mathrm{ref}}).
\]

其作用是判断：

> candidate 是否真正超过原监督 refiner。

## 10.3 Reference role B：per-state KL anchor

对每个 candidate 保存的状态 \(s_{i,k}\)，冻结 reference model 在**同一个状态和同一个 mask**上计算：

\[
m_{\mathrm{ref},i,k}
=
\operatorname{StepIncrement}_{\theta_{\mathrm{ref}}}
(s_{i,k}).
\]

reference KL 必须比较：

\[
\pi_\theta(\cdot\mid s_{i,k})
\quad\text{和}\quad
\pi_{\mathrm{ref}}(\cdot\mid s_{i,k}),
\]

不能拿 reference 自己轨迹上的另一个状态代替。

这两个 reference 作用必须在代码和论文中分开：

```text
Reference trajectory → reward floor
Reference policy on stored states → KL regularization
```

---

# 11. Reference-gated Group Advantage

## 11.1 Group-relative advantage

对有效 reward 先进行 winsorization 或固定区间 clipping，得到 \(\tilde R_i\)。

\[
A_i^{\mathrm{grp}}
=
\frac{
\tilde R_i-\overline{\tilde R}
}{
\operatorname{Std}(\tilde R)+\epsilon_A
}.
\]

## 11.2 Reference improvement

\[
\Delta_i
=
R_i-R_{\mathrm{ref}}.
\]

## 11.3 Conservative reference gate

定义：

\[
I_{\mathrm{learn}}
=
\mathbf1
\left[
\max_i\Delta_i>m
\right].
\]

最终 advantage：

\[
\boxed{
A_i
=
\begin{cases}
0,
&I_{\mathrm{learn}}=0,\\[4pt]
A_i^{\mathrm{grp}},
&A_i^{\mathrm{grp}}\le0,\\[4pt]
A_i^{\mathrm{grp}}
\mathbf1[\Delta_i>m],
&A_i^{\mathrm{grp}}>0.
\end{cases}
}
\]

因此：

- 只有超过 reference \(m\) 的 candidate 可以获得正 advantage；
- 存在优于 reference 的 candidate 时，差轨迹仍可得到负 advantage；
- 整组都未超过 reference 时，该组不做 policy-gradient update；
- 该组仍执行 supervised FM replay 和 reference KL audit。

## 11.4 All-worse guarantee

如果：

\[
\forall i,\quad
R_i\le R_{\mathrm{ref}}+m,
\]

则：

\[
I_{\mathrm{learn}}=0
\]

并且：

\[
\forall i,\quad A_i=0.
\]

从而不会把“全组都差时最不差的结构”当成正样本强化。

---

# 12. GRPO 目标

## 12.1 Old-to-new ratio

rollout 数据来自固定的 \(\theta_{\mathrm{old}}\)。

对 stored raw action：

\[
\rho_{i,k}(\theta)
=
\frac{
\pi_\theta(z_{i,k}\mid s_{i,k})
}{
\pi_{\theta_{\mathrm{old}}}(z_{i,k}\mid s_{i,k})
}.
\]

## 12.2 Clipped policy objective

\[
\boxed{
\mathcal L_{\mathrm{policy}}
=
-
\frac1{GK}
\sum_{i=1}^{G}
\sum_{k=1}^{K}
\min
\left[
\rho_{i,k}A_i,
\operatorname{clip}
(\rho_{i,k},1-\varepsilon,1+\varepsilon)
A_i
\right].
}
\]

终态 advantage 默认作用于整条轨迹。第一版不声称具有精细 step-level credit assignment。

## 12.3 Analytic reference KL

reference policy 使用相同 covariance：

\[
\pi_{\mathrm{ref}}
(z\mid s)
=
\mathcal N
(z;m_{\mathrm{ref}},\Sigma_k).
\]

因此：

\[
\boxed{
D_{\mathrm{KL}}
\left(
\pi_\theta\Vert\pi_{\mathrm{ref}}
\right)
=
\frac12
(m_\theta-m_{\mathrm{ref}})^\top
\Sigma_k^{-1}
(m_\theta-m_{\mathrm{ref}}).
}
\]

按 action block 计算并按有效维数归一化：

\[
\mathcal L_{\mathrm{KL}}
=
\frac1{GK}
\sum_{i,k}
\sum_{d\in\mathcal D}
\beta_d
\frac{
D_{\mathrm{KL},i,k}^{(d)}
}{
n_{i,d}+\epsilon
}.
\]

## 12.4 Supervised FM replay

继续从真实 holo training batch 计算：

\[
\mathcal L_{\mathrm{FM}}
=
\mathbb E
\left[
\|
V_\theta-U^\star
\|_g^2
\right].
\]

## 12.5 Mean-action safety regularization

对策略均值加入软约束：

\[
\mathcal L_{\mathrm{safe}}
=
\sum_d
\operatorname{softplus}
\left(
\frac{
\|m_\theta^{(d)}\|-c_d
}{
\tau_d
}
\right)^2.
\]

## 12.6 最终目标

\[
\boxed{
\mathcal L_{\mathrm{total}}
=
\lambda_{\mathrm{policy}}
\mathcal L_{\mathrm{policy}}
+
\mathcal L_{\mathrm{KL}}
+
\lambda_{\mathrm{FM}}
\mathcal L_{\mathrm{FM}}
+
\lambda_{\mathrm{safe}}
\mathcal L_{\mathrm{safe}}.
}
\]

第一阶段建议起点：

```text
lambda_policy     1.0
lambda_FM         0.25–0.50
lambda_safe       0.05–0.10
PPO clip epsilon  0.10
```

KL 使用 adaptive coefficient 或独立 \(\beta_d\) 控制，不应与所有 DOF 共用一个未经审计的固定权重。

---

# 13. 为什么这是在线 RL

第 \(u\) 轮：

\[
\tau
\sim
\pi_{\theta_{\mathrm{old}}^{(u)}}.
\]

更新后：

\[
\theta^{(u+1)}
\ne
\theta^{(u)}.
\]

下一轮刷新：

\[
\theta_{\mathrm{old}}^{(u+1)}
\leftarrow
\theta^{(u+1)}
\]

并重新采样。

因此：

\[
p_{\theta^{(u+1)}}(\tau)
\ne
p_{\theta^{(u)}}(\tau).
\]

这属于 online on-policy 或 near-on-policy reinforcement post-training。

第一版建议：

- 每次 rollout 后只做 1 个 PPO epoch；
- 下一组 rollout 立即刷新 \(\theta_{\mathrm{old}}\)；
- 不使用长期 replay buffer；
- 不反复训练陈旧轨迹。

---

# 14. 训练时与推理时

## RL rollout

\[
z_k
=
m_{\theta,k}
+
\sqrt{h_k}S_k\epsilon_k.
\]

存在每步随机探索和显式 policy likelihood。

## 正式推理

关闭探索：

\[
\epsilon_k=0,
\]

直接执行：

\[
z_k=m_{\theta,k}.
\]

然后：

\[
x_{k-1}
=
F_k
\left(
x_k,
\mathcal C_{s_k}
(m_{\theta,k})
\right).
\]

因此正式推理仍然是：

> RL-post-trained deterministic multi-DOF Flow refinement。

推理时不需要：

- reward evaluator；
- old policy；
- frozen reference policy；
- GRPO loss；
- rollout buffer；
- critic；
- 额外 RL controller。

---

# 15. Refinement Step Reduction

正式推理：

\[
K_{\mathrm{infer}}=25.
\]

第一轮正确性验证建议先使用：

\[
K_{\mathrm{train}}=25.
\]

只有在完整 rollout 闭环正确后，才测试：

\[
K_{\mathrm{train}}\in\{8,10,12\}.
\]

对同一批 candidate 计算：

\[
R_i^{\mathrm{short}},
\qquad
R_i^{\mathrm{full}}.
\]

报告：

\[
\rho_{\mathrm{rank}}
=
\operatorname{Spearman}
\left(
R^{\mathrm{short}},
R^{\mathrm{full}}
\right),
\]

以及：

\[
C_{\mathrm{top1}}
=
\mathbf1
\left[
\arg\max_iR_i^{\mathrm{short}}
=
\arg\max_iR_i^{\mathrm{full}}
\right].
\]

建议只有在：

\[
\rho_{\mathrm{rank}}\ge0.7
\]

且 top-1 consistency 达到预设验证标准后，才正式采用 reduced-step rollout。

不能直接把图像 Flow-GRPO 的 10/40 经验机械复制为 CoFlowDock 的 10/25。

---

# 16. Shared-prefix Tree Rollout

第一版不要先做 tree。先用完整独立 trajectories 验证概率、reward 和更新闭环。

后续若加入 tree：

- 共享 prefix transition 只存一次；
- 叶节点具有终态 advantage \(A_i\)；
- 对共享节点 \(v\)，使用后代叶 advantage 聚合：

\[
A_v
=
\frac1{|\operatorname{Desc}(v)|}
\sum_{i\in\operatorname{Desc}(v)}
A_i.
\]

节点 ratio：

\[
\rho_v
=
\frac{
\pi_\theta(z_v\mid s_v)
}{
\pi_{\theta_{\mathrm{old}}}(z_v\mid s_v)
}.
\]

树式 objective：

\[
\mathcal L_{\mathrm{tree}}
=
-
\frac1{|\mathcal N|}
\sum_{v\in\mathcal N}
\min
\left[
\rho_vA_v,
\operatorname{clip}(\rho_v,1-\varepsilon,1+\varepsilon)A_v
\right].
\]

不能把共享 prefix 为每个 leaf 重复复制进 loss，否则会人为放大 prefix 权重。

---

# 17. 分阶段训练路线

## Stage 0A：Reward audit

冻结模型，构建结构 bank：

```text
reference structure
near-native candidates
wrong-orientation candidates
high-clash candidates
high-strain candidates
pocket-leaving candidates
```

检查 reward：

- near-native 是否稳定高于 decoy；
- clash relief 是否被 pocket gate 约束；
- interaction reward 是否偏爱 overpacked pose；
- ligand strain 是否识别扭曲构象；
- wrong-pocket 样本是否被归为 locator failure；
- reward component 是否存在极端尺度支配。

未通过 audit，禁止开始 RL。

## Stage 0B：Stochastic-policy audit

必须通过：

1. `sigma=0` 与原 deterministic inference 逐步一致；
2. \(\theta=\theta_{\mathrm{old}}\) 时 ratio 约等于 1；
3. old log-prob 可重复；
4. raw action、executed action、mask 均可完整重放；
5. action support 在 rollout/replay 中一致；
6. rotation frame convention 与当前 integrator 一致；
7. numerical-invalid trajectory 能被单独识别；
8. saturation rate 可控。

## Stage 1A：Ligand-only heads-only smoke

状态：

\[
\mathbb R^3\times SO(3)\times\mathbb T^m.
\]

只更新：

```text
translation head
rotation head
torsion head
Strict SE(3) Decoder ligand readout
```

先不更新 Dynamic StateFlow 主干。

目的：

- 验证 policy gradient 符号；
- 验证 ratio / clip / KL；
- 验证 reward 能产生稳定改进。

## Stage 1B：Ligand-only dynamic-tail

在 Stage 1A 稳定后开放：

```text
Dynamic StateFlow 后部 blocks
decoder 后部
```

保持 Static Trunk、locator、protein heads 冻结。

## Stage 1C：Fusion small-LR ablation

只有 ligand-only top-1 指标稳定后，才允许 StaticTrunkFusion 使用较小 LR：

\[
\eta_{\mathrm{fusion}}
=
0.1\sim0.25
\times
\eta_{\mathrm{RL}}.
\]

## Stage 2：Active chi

扩展：

\[
\mathcal M_L\times\mathbb T^q.
\]

要求：

- 每个 rollout group 固定 active chi mask；
- protein exploration variance 小于 ligand；
- stable-core 永久冻结；
- chi improvement 与 interaction/clash improvement 相关；
- outside-context drift 不增加。

## Stage 3：Residue-frame SE(3)

扩展：

\[
\mathcal M_L
\times\mathbb T^q
\times(\mathbb R^3)^n
\times SO(3)^n.
\]

必须保留：

```text
local/context apply scope
stable-core zero mask
per-step clip
cumulative displacement cap
per-block KL normalization
protein-motion / ligand-improvement coupling reward
```

`res_chi_update_all` 和 low-rank outputs 在进入 RL 前，必须先完成正式 inference closed-loop 接入和独立 smoke test。

---

# 18. 在线训练伪代码

```python
reference_model.eval().requires_grad_(False)
locator.eval().requires_grad_(False)

for update in range(num_updates):

    # ------------------------------------------------------------
    # 1. Construct one GRPO group
    # ------------------------------------------------------------
    condition = sample_condition()
    pocket = frozen_locator(condition)
    start_state = frozen_local_placement(condition, pocket)
    support_mask = freeze_action_support(start_state)

    old_model.load_state_dict(train_model.state_dict())
    old_model.eval().requires_grad_(False)

    trajectories = []

    # ------------------------------------------------------------
    # 2. Online stochastic rollout
    # ------------------------------------------------------------
    with torch.no_grad():
        for i in range(group_size):
            state = clone_state(start_state)
            steps = []
            numerical_failure = False

            for k in reversed(range(num_rollout_steps)):
                mean_old = exact_integrator_increment(
                    old_model, state, time_grid[k], support_mask
                )

                raw_action, old_logprob = tangent_policy_sample(
                    mean=mean_old,
                    covariance=step_scaled_covariance(k),
                    support_mask=support_mask,
                )

                executed_action, saturation_stats = safety_transform(
                    raw_action, state, support_mask
                )

                next_state, transition_flags = geometric_transition(
                    state, executed_action
                )

                if transition_flags.numerical_failure:
                    numerical_failure = True
                    break

                steps.append({
                    "state": snapshot_or_reconstructable_state(state),
                    "raw_action": raw_action,
                    "executed_action": executed_action,
                    "old_logprob": old_logprob,
                    "support_mask": support_mask,
                    "time_index": k,
                    "saturation_stats": saturation_stats,
                })

                state = next_state

                if transition_flags.semantic_terminal_failure:
                    break

            if numerical_failure:
                continue

            reward, reward_components = frozen_reward_evaluator(
                start_state=start_state,
                final_state=state,
                trajectory_steps=steps,
                condition=condition,
            )

            trajectories.append({
                "steps": steps,
                "reward": reward,
                "reward_components": reward_components,
                "final_state": state,
            })

        # --------------------------------------------------------
        # 3. Deterministic reference reward floor
        # --------------------------------------------------------
        reference_trajectory = deterministic_rollout(
            reference_model,
            start_state,
            support_mask,
            same_time_grid=True,
        )
        reference_reward = frozen_reward_evaluator(reference_trajectory)

    # ------------------------------------------------------------
    # 4. Reference-gated group advantages
    # ------------------------------------------------------------
    advantages = compute_reference_gated_advantages(
        rewards=[t["reward"] for t in trajectories],
        reference_reward=reference_reward,
    )

    # ------------------------------------------------------------
    # 5. One near-on-policy update
    # ------------------------------------------------------------
    optimizer.zero_grad(set_to_none=True)

    if has_nonzero_advantage(advantages):
        policy_loss = 0.0
        kl_loss = 0.0

        for traj, advantage in zip(trajectories, advantages):
            for step in traj["steps"]:
                current_mean = exact_integrator_increment(
                    train_model,
                    reconstruct_state(step["state"]),
                    step["time_index"],
                    step["support_mask"],
                )

                new_logprob = tangent_policy_logprob(
                    raw_action=step["raw_action"],
                    mean=current_mean,
                    covariance=step_scaled_covariance(step["time_index"]),
                    support_mask=step["support_mask"],
                )

                ratio = torch.exp(
                    (new_logprob - step["old_logprob"]).clamp(-logratio_max, logratio_max)
                )

                policy_loss += clipped_grpo_term(
                    ratio=ratio,
                    advantage=advantage,
                    clip_epsilon=clip_epsilon,
                )

                with torch.no_grad():
                    reference_mean = exact_integrator_increment(
                        reference_model,
                        reconstruct_state(step["state"]),
                        step["time_index"],
                        step["support_mask"],
                    )

                kl_loss += analytic_same_covariance_kl(
                    current_mean,
                    reference_mean,
                    step_scaled_covariance(step["time_index"]),
                    block_normalize=True,
                )
    else:
        policy_loss = 0.0
        kl_loss = 0.0

    supervised_fm_loss = next_supervised_holo_fm_batch(train_model)
    safety_loss = mean_action_safety_regularization(train_model)

    total_loss = (
        lambda_policy * policy_loss
        + beta_kl * kl_loss
        + lambda_fm * supervised_fm_loss
        + lambda_safe * safety_loss
    )

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable_parameters, max_grad_norm)
    optimizer.step()
```

---

# 19. 轨迹记录格式

每条 trajectory 至少保存：

```python
TrajectoryRecord = {
    "complex_id": str,
    "start_id": str,
    "condition_hash": str,
    "pocket_condition": ...,
    "support_mask": {
        "torsion": ...,
        "chi": ...,
        "residue_frame": ...,
    },
    "steps": [
        {
            "time_index": int,
            "state_snapshot_or_seed": ...,
            "raw_action": Tensor,
            "executed_action": Tensor,
            "old_logprob": Tensor,
            "old_mean": Tensor,
            "covariance_spec": ...,
            "clip_flags": ...,
            "cumulative_caps": ...,
        }
    ],
    "final_state": ...,
    "reward_total": float,
    "reward_components": dict,
    "reference_reward": float,
    "advantage": float,
    "semantic_failure_flags": dict,
    "numerical_failure_flags": dict,
    "checkpoint_hash": str,
    "integrator_config_hash": str,
    "reward_config_hash": str,
}
```

GRPO 必须保存 raw action，而不能只保存最终 PDB/SDF。

---

# 20. 推荐代码结构

```text
multiflowdock/
    inference/
        flow_integrator.py
        canonical_state_update.py

    rl/
        tangent_policy.py
        action_support.py
        action_safety_transform.py
        rollout_buffer.py
        rollout_collector.py
        mechanism_rewards.py
        reward_calibration.py
        reference_gate.py
        grpo_objective.py
        analytic_kl.py
        trajectory_types.py

    train/
        trainer_tpflow_grpo.py

scripts/
    audit_tpflow_reward.py
    audit_tpflow_policy_contract.py
    build_tpflow_rollout_bank.py
    train_tpflow_grpo_ligand.py
    evaluate_tpflow_grpo.py

configs/
    tpflow_grpo_ligand_smoke.yaml
    tpflow_grpo_ligand_full.yaml
    tpflow_grpo_chi.yaml
    tpflow_grpo_frame.yaml
```

训练和 inference 必须调用同一个 `flow_integrator.py`，禁止复制两套几何更新逻辑。

---

# 21. 第一版建议配置

```yaml
method: tpflow_grpo
stage: ligand_only_heads

localization:
  freeze_locator: true
  freeze_placement: true
  enforce_selected_pocket: true

policy:
  action_parameterization: raw_tangent_increment
  covariance: fixed_block_diagonal
  variance_scales_with_dt: true
  learn_variance: false

  sigma_translation: 0.05
  sigma_rotation_rad: 0.03
  sigma_torsion_rad: 0.05

  rotation_frame: audit_from_existing_integrator
  raw_action_logprob: true
  safety_transform_after_sampling: true

rollout:
  group_size_smoke: 4
  group_size_formal: 8
  train_steps_initial: 25
  ppo_epochs_per_rollout: 1
  refresh_old_policy_every_rollout: true
  long_replay_buffer: false

advantage:
  normalization: group_mean_std
  reference_positive_gate: true
  positive_margin: 0.03
  all_worse_policy_update: false
  advantage_clip: 3.0

loss:
  clip_epsilon: 0.10
  lambda_policy: 1.0
  beta_kl: adaptive
  lambda_supervised_fm: 0.35
  lambda_safety: 0.05

optimizer:
  name: adamw
  lr: 1.0e-6
  weight_decay: 0.01
  max_grad_norm: 0.5
  precision: bf16

trainable:
  static_trunk: false
  pocket_locator: false
  fusion: false
  dynamic_tail: false
  ligand_decoder: true
  ligand_translation_head: true
  ligand_rotation_head: true
  ligand_torsion_head: true
  protein_chi_head: false
  residue_frame_heads: false

reward:
  pose_improvement: 0.35
  interaction_recovery: 0.25
  clash_relief: 0.20
  ligand_strain: 0.10
  pocket_retention: 0.10
  learned_nci: 0.00
  learned_affinity: 0.00
```

完成 heads-only smoke 后，再开放 Dynamic StateFlow 后部 blocks。

---

# 22. 必须记录的训练指标

```text
reward_total
reward_pose
reward_interaction
reward_clash
reward_strain
reward_pocket

reference_reward
better_than_reference_rate
all_worse_group_rate
positive_advantage_fraction
advantage_mean/std

raw_action_norm/per-DOF
executed_action_norm/per-DOF
action_saturation_rate/per-DOF
cumulative-cap hit rate

old_logprob
new_logprob
log-ratio mean/max
ratio mean/max
PPO clip fraction

KL total
KL translation
KL rotation
KL torsion
KL chi
KL residue frame

numerical_failure_rate
semantic_failure_rate
pocket_leave_rate
severe_clash_rate

supervised FM validation loss
top-1 symmetry-corrected RMSD
top-1 RMSD < 2 Å success
PLIF recovery
PoseBusters-valid rate
ligand strain
stable-core drift
```

固定 covariance 时，policy entropy 不依赖模型参数。日志中应记录实际 \(\sigma\) 和 action diversity，而不要把恒定 entropy 曲线误解为模型探索能力变化。

---

# 23. Go / No-Go 审计

## 23.1 Policy contract

必须满足：

\[
\sigma=0
\Rightarrow
x_k^{\mathrm{TPFlow}}
\approx
x_k^{\mathrm{original}}
\]

逐步坐标和 canonical DOF 误差接近数值精度。

\[
\theta=\theta_{\mathrm{old}}
\Rightarrow
\rho\approx1.
\]

old/new log-prob 必须在相同 state、mask、covariance 下计算。

## 23.2 Reward audit

要求：

- near-native reward 显著高于 severe decoy；
- pocket-leaving 不会因 clash 降低获得高 reward；
- overpacked pose 不会因 contact 数量得到高 interaction reward；
- high-strain pose 被明确惩罚；
- reward component 不被单一数值尺度支配；
- frozen evaluator 版本可追踪。

## 23.3 Exploration audit

若：

```text
reward variance 接近 0
action saturation 低
```

可以适度增加 \(\sigma\)。

若：

```text
semantic failure 高
action saturation 高
better-than-reference 低
```

应减小对应 DOF 的 \(\sigma\)，而不是盲目增加 group size。

## 23.4 Training stability

必须监控：

- ratio 是否爆炸；
- clip fraction 是否长期过高；
- KL 是否持续上升；
- supervised FM validation 是否退化；
- better-than-reference rate 是否真实提高；
- top-1 指标是否优于同预算基线。

---

# 24. 消融实验

| 实验 | 目的 |
|---|---|
| Supervised CoFlowDock | 原始基线 |
| Best-of-\(G\) + reward rerank | 排除仅靠采样筛选的提升 |
| Reward-Weighted Flow Matching | 低风险非 policy-gradient 基线 |
| TPFlow-GRPO | 主方法 |
| TPFlow-GRPO without reference gate | 验证 all-worse 风险 |
| TPFlow-GRPO without KL | 验证 reward hacking 与漂移 |
| TPFlow-GRPO without FM replay | 验证灾难性遗忘 |
| Fixed \(\sigma\) vs scheduled \(\sigma\) | 验证探索调度 |
| \(G=4/8/16\) | group size 稳定性 |
| \(K_{\mathrm{train}}=8/10/12/25\) | step reduction |
| heads-only vs dynamic-tail | 参数更新范围 |
| ligand-only vs +chi vs +frame | receptor flexibility 收益与风险 |
| independent rollout vs tree | tree 的计算与 credit 贡献 |

---

# 25. 正确的论文表述

## 可以声称

> We formulate each deterministic multi-DOF flow increment as the mean of an explicit tangent-coordinate stochastic policy.

> The policy provides exact likelihoods for the sampled raw tangent actions under fixed rollout supports and coordinate conventions.

> We perform online, reference-gated GRPO to align pocket-conditioned ligand and local-receptor refinement.

> At inference, exploration and reward modules are removed and the model retains deterministic Flow refinement.

## 不能声称

不能声称：

- TPFlow-GRPO 已证明与原 Flow ODE 在所有时刻具有相同边缘分布；
- 直接复制了图像 Flow-GRPO 的 marginal-preserving ODE-to-SDE；
- 所有 protein DOF 已在第一阶段完成 RL；
- 生成轨迹是真实 MD dynamics；
- reward 是严格自由能；
- reward 上升必然等价于真实结合亲和力提高；
- affinity label 可以天然排序同一 pair 的不同 pose；
- locator failure 可以由局部 refiner 任意修复。

## 与原 Flow-GRPO 的正确关系

> Flow-GRPO converts a Euclidean Rectified-Flow ODE into a marginal-preserving SDE. In contrast, TPFlow-GRPO defines an explicit stochastic policy over the native tangent-coordinate increments of flexible docking, enabling exact sampled-action likelihoods without assuming marginal equivalence on the molecular product manifold.

---

# 26. 推荐方法图文字

```text
Apo Protein + Ligand
        ↓
Frozen Top-1 Pocket Locator
        ↓
Direct Pocket Placement
        ↓
Pocket-Local State xk
        ↓
Dynamic StateFlow + Strict SE(3) Decoder
        ↓
Deterministic Flow Increment mθ,k
        ↓
Tangent-Policy Sampling
z_k ~ N(mθ,k, hkΛk)
        ↓
Safety Transform + Geometric Update
        ↓
xk−1
        ↺ K steps
        ↓
G Candidate Refinement Trajectories
        ↓
Mechanism-Aware Structural Reward
        ↓
Reference-Gated Group Advantage
        ↓
Exact Old-to-New Policy Ratio
        ↓
Clipped GRPO + Reference KL + Supervised FM Replay
        ↓
Update Dynamic StateFlow / Decoder
```

简短图中文字：

```text
Trajectory Quality
      ×
Old-to-New Policy Ratio
      ↓
Advantage-Weighted Policy Update
```

或：

```text
Reinforce Better Refinement Actions
Suppress Worse Refinement Actions
```

---

# 27. 推荐摘要方法句

## 中文

> CoFlowDock 首先通过冻结的独立定位器预测 top-1 结合口袋，并将配体直接初始化到该预测口袋邻域。随后，状态一致的多自由度神经流在配体平移、刚体旋转、周期扭转及局部受体自由度上执行条件化精修。为进行严格的在线强化后训练，我们将正式 integrator 的每一步确定性 Flow 增量定义为显式切空间随机策略的均值，采样 raw tangent actions，并通过与原推理一致的安全变换、\(SO(3)\) 更新和周期映射推进复合物状态。该构造提供精确的 sampled-action log-probability、新旧策略概率比和解析 reference KL。候选终态依据 pose refinement、interaction recovery、clash relief、ligand strain 与 pocket retention 获得结构 reward；只有超过冻结监督 refiner 的轨迹才允许获得正 advantage。训练完成后移除探索、reward 和 reference 模块，模型仍以确定性 Flow ODE 完成正式精修。

## English

> CoFlowDock first predicts a top-1 binding pocket using a frozen localization module and directly initializes the ligand within the predicted pocket neighborhood. A state-consistent multi-DOF neural flow then performs conditioned refinement over ligand translation, rigid rotation, periodic torsions and local receptor degrees of freedom. For rigorous online reinforcement post-training, we formulate each deterministic whole-step Flow increment produced by the deployment integrator as the mean of an explicit tangent-coordinate stochastic policy. Raw tangent actions are sampled and passed through the same safety transformations, \(SO(3)\) updates and periodic mappings used by deterministic inference. This construction provides exact sampled-action log-likelihoods, old-to-new policy ratios and analytic reference KL terms. Candidate endpoints receive structural rewards based on pose refinement, interaction recovery, clash relief, ligand strain and pocket retention, while positive advantages are permitted only for trajectories that outperform a frozen supervised refiner. At inference, exploration, reward and reference modules are removed and the model retains its deterministic Flow sampler.

---

# 28. 最终执行顺序

```text
1. 冻结 locator、placement、scorers 和 reference checkpoint
2. 抽取训练/推理共用的 exact flow integrator
3. 审计 rotation frame、torsion convention 和 update order
4. 暴露 whole-step deterministic increment mθ,k
5. 实现 raw tangent policy 与 sqrt(dt) noise scaling
6. 实现 raw-action log-prob
7. 实现 raw → executed safety transform
8. 实现 support-mask freeze 与 trajectory replay
9. 完成 reward audit
10. 完成 sigma=0 equivalence 与 ratio=1 单元测试
11. 先做 ligand-only heads-only smoke
12. 再开放 Dynamic StateFlow 后部
13. 验证 full 25-step online rollout
14. 验证 short/full reward rank consistency 后再减步数
15. 加入 active chi
16. 最后加入 residue-frame SE(3)
17. 稳定后再实现 shared-prefix tree credit
18. 完成 rerank、RWFM、无 gate、无 KL、无 FM replay 等消融
```

---

# 29. 最终一句话

> **TPFlow-GRPO 不再把 Flow Matching loss 当作伪策略概率，也不声称已经完成整个分子乘积流形上的同边缘分布 ODE-to-SDE 证明；它把 CoFlowDock 正式 integrator 的多自由度确定性增量作为切空间策略均值，显式记录 raw stochastic actions 并计算精确 likelihood，再通过 reference-gated GRPO、解析 KL 和监督 FM replay，直接强化预测口袋内的 Dynamic StateFlow / Strict SE(3) Decoder。**
