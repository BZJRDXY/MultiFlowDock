# CoFlowDock Paper Core Ideas And Claim Boundaries

Last updated: 2026-06-17

Document family: paper / method.

This is a paper-facing document. It records the final manuscript positioning,
core method claims, contribution structure, and claim boundaries for CoFlowDock.

Do not use this file as a project-progress log. Concrete engineering run state,
commands, diagnostics, and unfinished implementation status belong in:

```text
README.md
00_PROJECT_NAV_AUDIT_CURRENT_STATE.md
coflowdock_training_guidance.md
03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md
04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md
05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md
```

---

## 1. Confirmed Chinese Abstract

```text
蛋白质—配体对接方法通常将问题表述为终态构象预测，侧重几何误差的最小化。然而，真实分子识别是一个复杂的持续耦合的动态过程，因此，仅依赖终态几何监督的模型容易学习数据集中的静态构象偏置，生成几何上接近但在局部理化相互作用和柔性适配机制上不一定可信的结合构象。

为此，我们提出 CoFlowDock，一种面向柔性盲对接的生成流网络。CoFlowDock 可感知当前分子识别状态，并协同建模蛋白质—配体复合物构象变化的多自由度速度场。不同于简单拟合初始构象与晶体构象几何插值办法，CoFlowDock通过强化学习引导相互作用形成、碰撞缓解以及构象平滑演化，从而学习符合分子识别过程的生成路径。
```

---

## 2. One-Sentence Technical Summary

CoFlowDock formulates flexible blind docking as a state-aware generative flow
over coupled protein-ligand degrees of freedom, and uses CoFlow current-state
correction, ColdBridge path priors, confidence/reward scoring, and
recognition-oriented RL control to bias generated recognition trajectories
toward physically plausible binding paths.

---

## 3. Scientific Problem

Conventional endpoint docking or endpoint-supervised neural docking often treats
the task as:

```text
apo/input complex -> holo endpoint
```

This hides the fact that molecular recognition is path-dependent. The correct
next update depends on the current:

```text
ligand pose
ligand conformer
receptor residue-frame response
side-chain chi state
clash/contact pattern
pocket openness
recognition progress
```

A torsion target that is correct for one ligand conformer can be wrong for
another. A receptor-frame response that is reasonable in a local refinement
state may be unreasonable during global search. CoFlowDock therefore models
docking as state-dependent velocity prediction rather than one-shot coordinate
regression.

---

## 4. Method Overview

CoFlowDock receives an apo receptor and ligand identity/graph, samples or
constructs a current recognition state \(x_t\), and predicts a multi-DOF update
that advances the ligand-receptor complex toward a holo-like binding state.

The predicted update covers:

```text
ligand translation
ligand rotation
ligand rotatable-bond torsion
protein residue-frame translation / rotation
protein side-chain chi motion
low-rank/domain-like receptor motion
local pocket refinement
```

The model is not a rigid docking scorer and not an unrestricted all-atom MD
simulator. The intended claim is hierarchical flexible docking: coarse receptor
motion is represented through residue-frame and low-rank/domain-like updates,
while local high-resolution capacity is focused around the current ligand pose
and pocket region.

---

## 5. Core Method Components

### 5.1 State-Aware Multi-DOF Flow

The central object is a state-conditioned velocity field:

```text
v_theta(x_t, t, apo receptor, ligand graph)
```

where \(x_t\) is the current ligand-receptor recognition state. The output is a
coupled ligand/protein update rather than an isolated ligand pose prediction.

### 5.2 State-Consistent Target Construction

The method follows a strict target-consistency principle:

```text
the target velocity must be computed from the same current state that the model sees.
```

For ligand torsion, this means:

```text
theta_target = wrap(theta_holo - theta_current_from_actual_coordinates)
```

This principle is essential for online current-state training, because different
current conformers can require different torsion directions.

### 5.3 CoFlow Current-State Correction

CoFlow introduces online current states during training and teaches the model to
repair recognition-like complex states. It is not merely another loss term; it
exposes the generator to states that resemble closed-loop docking/refinement
states.

Important method nuance:

```text
FM and CoFlow are different current-state teachers.
```

They can disagree because their current states differ. CoFlowDock manages this
through state-consistent targets and conflict-aware weighting rather than by
forcing all teachers to share identical directions.

### 5.4 ColdBridge-CoFlow Path Prior

ColdBridge supplies an apo-to-holo structural path prior. CoFlow supplies online
current-state correction. Their fusion creates more structured protein current
states along a recognition-like path:

```text
apo receptor state
-> ColdBridge path prior
-> CoFlow online current state
-> state-consistent current-to-holo correction
```

ColdBridge should be described as a path prior, not as an absolute command that
overwrites all receptor motion.

### 5.5 Global-To-Local Receptor Flexibility

CoFlowDock represents receptor flexibility at multiple levels:

```text
coarse/global: low-rank/domain-like receptor motion
residue-level: full-residue frame translation and rotation
side-chain: chi-angle motion
local refinement: pocket/gate/current-ligand neighborhood
```

This design allows broader receptor response than a pocket-only model while
keeping training and inference cost tractable.

### 5.6 Interaction, Clash, And Confidence Signals

The local refinement branch exposes contact-aware and physicochemical signals
that support interaction formation and clash relief:

```text
candidate ligand-protein pair scores
candidate pair geometry
local physicochemical context
local force-like context
clash / repulsion / contact diagnostics
```

These signals should be described as interaction- and energy-aware hooks, not as
a complete binding free-energy predictor.

### 5.7 Recognition-Oriented RL Control

The RL component is best framed as recognition-path control over a pretrained
multi-DOF generator. The controller guides how existing branches are used during
closed-loop recognition:

```text
branch emphasis
step scale
stop/refine decisions
interaction/clash/path reward trade-offs
```

It should not be described as RL learning molecular coordinates from scratch.

---

## 6. Recommended Contribution Points

1. A state-aware generative flow formulation for flexible blind protein-ligand
   docking.
2. A coupled multi-DOF output space covering ligand rigid-body motion, ligand
   torsion, receptor frame motion, low-rank/domain-like receptor motion, and
   side-chain chi response.
3. A state-consistent target construction principle for online current-state
   supervision.
4. CoFlow current-state correction for recognition-like decoy states.
5. ColdBridge-CoFlow path-guided current-state construction for apo-to-holo
   receptor response.
6. A global-to-local receptor flexibility design that allocates coarse capacity
   to all-residue/domain-like motion and high-resolution capacity to the
   ligand-proximal pocket.
7. Contact/clash/physicochemical hooks for confidence, refinement, and reward
   construction.
8. A recognition-oriented RL control layer that guides interaction formation,
   collision mitigation, and smooth conformational evolution without replacing
   the pretrained molecular generator.

---

## 7. Paper-Safe Claim Boundaries

Use:

```text
state-aware generative flow
multi-DOF ligand-receptor velocity field
hierarchical receptor flexibility
current-state correction
path-guided recognition training
confidence/reward-guided trajectory selection
RL-guided recognition-path control
interaction and clash-aware refinement signals
```

Avoid:

```text
full molecular dynamics simulation
unrestricted all-atom protein dynamics
validated binding free-energy prediction
complete loop reconstruction from arbitrary apo structures
fully validated allosteric dynamics
RL directly outputs all molecular coordinates
reranking alone is reinforcement learning
```

Empirical result statements such as "we demonstrate improvement" should be used
only after the corresponding experiment is complete and analyzed. Until then,
use method wording such as "we introduce", "we formulate", or "we design".

---

## 8. Method Section Skeleton

Recommended Methods order:

1. Problem formulation: flexible blind docking as state-aware recognition.
2. Current-state representation and degrees of freedom.
3. Ligand-receptor-anchor forward architecture.
4. Global-to-local receptor flexibility.
5. State-consistent flow-matching targets.
6. CoFlow current-state correction.
7. ColdBridge path-guided current-state construction.
8. Multi-task training objectives.
9. Confidence/reward scoring layer.
10. RL-guided recognition controller.

Keep engineering status, active checkpoints, and current training commands out
of this paper skeleton.
