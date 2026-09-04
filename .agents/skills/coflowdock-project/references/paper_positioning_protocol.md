# Paper Positioning Protocol

## Purpose

Use this reference only for paper-facing positioning and manuscript method text.
Do not put concrete engineering run state, commands, diagnostics, or unfinished
implementation status here. Those belong in project / engineering docs.

## One-Sentence Positioning

CoFlowDock is a state-aware full-DOF flexible blind docking generative flow that
models coupled protein-ligand recognition through ligand pose/torsion, receptor
frame/chi/low-rank motion, CoFlow current-state correction, ColdBridge path
priors, and RL-guided recognition-path control.

## Confirmed Chinese Abstract

```text
蛋白质—配体对接方法通常将问题表述为终态构象预测，侧重几何误差的最小化。然而，真实分子识别是一个复杂的持续耦合的动态过程，因此，仅依赖终态几何监督的模型容易学习数据集中的静态构象偏置，生成几何上接近但在局部理化相互作用和柔性适配机制上不一定可信的结合构象。
为此，我们提出 CoFlowDock，一种面向柔性盲对接的生成流网络。CoFlowDock 可感知当前分子识别状态，并协同建模蛋白质—配体复合物构象变化的多自由度速度场。不同于简单拟合初始构象与晶体构象几何插值办法，CoFlowDock通过强化学习引导相互作用形成、碰撞缓解以及构象平滑演化，从而学习符合分子识别过程的生成路径。
```

## Paper Doc Map

Use these paper-facing documents:

```text
PAPER_Core_Ideas_Claim_Boundaries.md
PAPER_Forward_Network_Architecture_Methods.md
PAPER_Output_Taxonomy_NCI_Energy_Clash.md
PAPER_NCI_CoLDDT_Affinity_Method_Design.md
PAPER_Confidence_Reward_RL_Integration_Design.md
PAPER_RL_Posttraining_Mainline.md
```

## Boundary Between FM, CoFlow, ColdBridge, Confidence, And RL

- FM: main supervised flow-matching velocity field.
- CoFlow: online current-state correction and auxiliary state-consistent
  supervision.
- ColdBridge: apo-to-holo structural path prior used to shape/fuse protein
  current states.
- Confidence/ranking: post-generation reliability and candidate selection layer.
- RL: recognition controller that guides branch scales, modes, stop/refine
  decisions, and reward-constrained path behavior over a pretrained generator.

## Paper-Safe Claims

Use:

```text
state-aware molecular recognition
multi-DOF coupled velocity field
hierarchical receptor flexibility
apo-to-holo protein response
CoFlow current-state correction
ColdBridge path prior
confidence/reward-guided recognition trajectory
RL-guided recognition-path control
```

Avoid:

```text
generic rigid docking
binding free energy predictor
MD simulator
fully validated allosteric dynamics
RL directly outputs all molecular coordinates
reranking alone is RL
```

## Implementation Versus Paper Text

Paper docs may describe the intended final method, but empirical claims must
match validated experiments. If an experiment is pending, keep that status in
project docs and avoid result-style wording such as "we demonstrate" until the
evidence exists.

Preferred wording for method-stage claims:

```text
We introduce ...
We formulate ...
We design ...
```

Preferred wording for validated results only:

```text
We demonstrate ...
We observe ...
The model improves ...
```

## English Phrasing

Use phrasing such as:

```text
CoFlowDock formulates flexible blind docking as a state-aware generative flow
over coupled protein-ligand degrees of freedom.
```

For RL:

```text
We further introduce an RL-guided recognition-control stage that post-trains a
lightweight controller over the pretrained multi-DOF flow to favor interaction
formation, clash mitigation, and smooth conformational evolution.
```
