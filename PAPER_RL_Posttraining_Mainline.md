# CoFlowDock RL Post-Training Mainline

Last updated: 2026-06-16

Document family: paper / method design.

This is a paper/method and implementation-design document for RL post-training.
It is not a run diary. Current checkpoints, active output directories, OOM
blacklists, and unfinished training status belong in the project/engineering
docs.

The method boundary is:

```text
RL guides a pretrained CoFlowDock generator.
RL does not replace the molecular velocity field.
RL does not directly output unrestricted molecular coordinates in the first version.
```

---

## 1. Method Thesis

CoFlowDock first learns a state-aware multi-DOF molecular velocity field through
supervised flow matching, CoFlow current-state correction, and ColdBridge path
priors. RL post-training then learns a lightweight recognition controller that
chooses how to use the pretrained generator during closed-loop recognition.

The controller can modulate:

```text
recognition mode
step size
anchor exploration and routing diversity
global/local context mixture
local refinement budget
stop / continue decisions
```

The first controller should not place learned multiplicative gates directly on
raw ligand or protein DOF updates. If later experiments use bounded branch
scales, they must be centered on the no-op baseline, protected by amplitude and
stable-core diagnostics, and compared against a routing-only policy.

The controller should not modify target semantics. It must preserve:

```text
current_geom CoFlow targets
FM-CoFlow conflict guards
stable-core receptor safety
ligand geometry validity
OOM / graph-budget guards
```

---

## 2. Why RL Is Useful Here

Flexible blind docking is not only endpoint prediction. A closed-loop trajectory
must balance:

```text
global search
local refinement
ligand torsion correction
protein side-chain response
protein frame accommodation
clash mitigation
interaction formation
path smoothness
early stopping
```

These trade-offs are state-dependent. A supervised generator can learn the
velocity field, while RL can learn recognition-time decisions about when to
trust different branches and how strongly to apply them.

---

## 3. MDP Definition

### State

The RL state is a compact recognition-state summary, not the full training batch
graph by default. It may include:

```text
time / step index / mode
ligand pose and torsion diagnostics
predicted update magnitudes
FM-CoFlow conflict metrics
ColdBridge path availability and alpha
protein frame / chi / low-rank motion diagnostics
local candidate-pair and interaction summaries
clash / repulsion / contact scores
confidence scores
runtime and graph-budget safety flags
```

### Action

Recommended first-version action space:

```text
mode in {coarse_search, transition, local_refine, protein_accommodation, stop}
anchor_exploration_ratio
global_local_context_mix
candidate_context_budget
local_refine_budget_scale
step_size
accept_or_continue
```

Actions are bounded. They schedule routing and how the pretrained generator is
used; they do not replace generated coordinates or close raw DOF outputs with
a learned gate.

### Transition

The environment applies:

```text
pretrained generator update
-> controller routing/context/mode action
-> conflict and safety clamps
-> molecular state update
-> reward and diagnostics
```

### Reward

The reward is decomposed, not opaque:

```text
R_total =
  w_pose      R_pose
+ w_torsion   R_torsion
+ w_clash     R_clash
+ w_contact   R_contact
+ w_protein   R_protein
+ w_path      R_path
+ w_conf      R_confidence
+ w_budget    R_budget
```

Each component must be logged.

---

## 4. Reward Components

### Pose

Reward improvement in ligand placement and orientation when reference labels are
available. In inference-like settings, use proxy signals such as pocket
proximity, contact compatibility, and absence of severe clash.

### Torsion

Reward meaningful torsion correction without over-rotation:

```text
torsion residual reduction
amplitude ratio closer to useful range
sign/cos improvement when targets are available
penalty for under-amplified nonzero targets
penalty for torsion-induced clash or strain
```

### Clash

Reward clash reduction only when the ligand remains in a plausible pocket/contact
region. Do not allow the policy to move the ligand away from the protein merely
to reduce clash.

### Contact / Interaction

Reward native-like or chemically plausible interaction formation. Penalize fake
dense contacts, severe-clash contacts, and contacts formed by unrealistic
protein drift.

Terminal affinity may later be used as a weak candidate-level potency prior,
but only for final or near-bound generated complexes. Do not use experimental
affinity as a dense per-step reward for arbitrary intermediate states; use
CoLDDT/confidence, clash, contact recovery, and path-quality signals for
intermediate trajectory assessment.

### Protein Response

Reward receptor motion only when it improves pose/contact/clash/path quality.
Penalize stable-core drift, far-region overmotion, excessive frame rotation, and
side-chain over-rotation.

### ColdBridge Path

Reward useful path consistency and pocket accommodation. Penalize blind
ColdBridge alpha saturation when pose/contact/clash quality worsens.

### Smoothness And Budget

Reward smooth trajectories and efficient stopping. Penalize oscillation,
overshooting, and unnecessary long refinement.

---

## 5. Preferred First Algorithm

The recommended first version is **KL-regularized offline recognition RL** in an
AWR/AWAC style.

Workflow:

1. Freeze the pretrained CoFlowDock generator.
2. Build an offline trajectory bank under multiple controller settings.
3. Score trajectories with decomposed reward components.
4. Train a value model for reward-to-go.
5. Compute advantages per complex and per data root.
6. Train a lightweight stochastic controller with advantage-weighted behavior
   cloning and KL regularization to a reference/no-op controller.
7. Evaluate closed-loop against no-op, random, and confidence-reranked baselines.

High-level objective:

```text
L = L_value
  + lambda_actor L_advantage_weighted_actor
  + lambda_KL KL(pi || pi_ref)
  + lambda_reg L_action_regularization
```

Recommended starting properties:

```text
offline first
policy/controller only
frozen generator
short horizon first
bounded actions
per-complex reward normalization
per-root reward normalization
strict safety guards
```

---

## 6. Trajectory Bank

The trajectory bank is the bridge between supervised generation, confidence
learning, and RL.

Store per trajectory:

```text
complex_id
source_root
clean_or_recovered flag
seed
checkpoint identity
sampling/controller config
per-step observation
per-step action
per-step reward components
per-step safety flags
final pose metrics
final interaction/clash metrics
final protein response metrics
```

The bank should be balanced across datasets, clean/recovered roots, easy/hard
complexes, ligand torsion counts, receptor motion sizes, and known hard/OOM-risk
regions when safe.

---

## 7. Safety Rules

Reject or heavily penalize policies that:

```text
move ligand away from pocket only to reduce clash
create fake contacts by drifting protein globally
violate current_geom target semantics
worsen FM-CoFlow conflict metrics
destabilize stable-core residues
increase invalid ligand geometry
increase OOM/sample exclusion rate
saturate one branch scale for all states
```

RL action application order should be:

```text
base generator state and configured schedule
-> controller routing/context action
-> current_geom / conflict / stable-core / graph-budget clamp
-> final effective update
```

This lets RL learn useful scheduling while preserving the generator's safety
constraints.

---

## 8. Evaluation

Compare:

```text
pretrained generator with no-op controller
confidence-reranked candidates
offline RL controller
optional preference-only controller
optional short-horizon PPO refine ablation
```

Metrics:

```text
success rate / top-k success
clash-filtered success
trajectory reward win rate
torsion MAE / torsion amplitude ratio
contact recovery / false contact rate
stable-core drift
protein response magnitude reasonableness
trajectory smoothness
OOM/skip rate
per-root performance
```

RL should be considered useful only if it improves trajectory quality without
damaging ligand torsion, protein stability, current_geom consistency, or runtime
safety.

---

## 9. Paper-Safe Wording

Recommended English text:

```text
After supervised flow-matching pretraining, we introduce a recognition-oriented
RL post-training stage. Rather than replacing the learned molecular velocity
field, the RL controller modulates how pretrained CoFlowDock branches are used
at each recognition state. The controller selects bounded branch scales,
recognition modes, and stop/refine decisions, and is optimized with decomposed
rewards for pose progress, torsion correction, clash mitigation, interaction
formation, receptor stability, ColdBridge path consistency, and trajectory
smoothness.
```

Recommended Chinese text:

```text
在监督流匹配预训练之后，我们引入面向分子识别路径的强化学习后训练阶段。该阶段并不替代已经学习到的分子速度场，而是训练一个轻量级识别控制器，根据当前蛋白质—配体复合物状态调度已有的 CoFlowDock 分支。控制器选择有界的分支尺度、识别模式以及停止/精修决策，并通过位姿进展、扭转校正、碰撞缓解、相互作用形成、受体稳定性、ColdBridge 路径一致性和轨迹平滑性等分解奖励进行优化。
```

Do not claim that RL directly learns all-atom docking from scratch or that it
optimizes true binding free energy.
