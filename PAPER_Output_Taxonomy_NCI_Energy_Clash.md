# CoFlowDock Output Taxonomy And Energy/Clash Design

Document family: paper / method.

This document describes the output taxonomy of the current CoFlowDock /
MultiFlowDock v05 full-DOF model and the role of energy, clash, local
interaction, and state-routing signals in the method. It is meant to support
paper writing, especially the Methods and figure-caption sections.

It should not be used as a run log, checkpoint tracker, or command reference.
Training weights, current checkpoints, OOM state, and formal-run schedules
belong in the project / engineering documents.

---

## 1. Scope And Main Corrections

The previous draft was broadly aligned with the code, but several statements
needed tighter paper boundaries:

1. **Interaction outputs are auxiliary local interface predictions.** They are
   not final pose confidence, binding affinity, docking scores, or factual
   current-contact labels when the supervision comes from holo sidecars.
2. **Energy/clash is not the primary structural objective.** The current design
   supports local physicochemical context and optional weak energy-gradient
   alignment; it should not be described as a full learned force field or a
   binding free-energy model.
3. **Mechanism and anchor scores are belief/diagnostic signals.** They should
   not be claimed as experimentally validated mechanistic explanations.
4. **Forward support and active training loss are different.** The architecture
   exposes interaction, local physicochemical, and energy/clash hooks, while a
   particular training run may keep their loss weights weak or zero.
5. **RL is outside this document.** RL and confidence/ranking belong to the
   confidence/RL design documents, not this forward-output taxonomy.

The paper-safe summary is:

```text
CoFlowDock predicts a state-aware multi-DOF update field. Its primary outputs
directly update ligand and receptor degrees of freedom, while auxiliary
interaction, geometry, routing, and energy/clash signals shape local interface
representations and provide interpretable physical-consistency hooks.
```

For affinity, confidence, and target-contact recovery state semantics, use
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` as the project
boundary document.

---

## 2. High-Level Output Taxonomy

At each recognition state \(x_t\), CoFlowDock predicts a coupled update for the
protein-ligand complex:

```text
current complex state x_t
  -> state-aware ligand-receptor-anchor field
  -> output heads
  -> multi-DOF update Delta x_t
  -> next state x_{t+1}
```

The outputs are best divided into three groups.

| Group | Role | Directly changes structure? | Representative outputs |
|---|---|---:|---|
| A. Generative multi-DOF update outputs | Move ligand and receptor DOFs | Yes | `v_trans`, `omega`, `theta_dot`, `chi_dot`, `res_tr_update`, `res_rot_update`, `res_chi_update_all`, `lowrank_res_*` |
| B. Local interaction and geometry auxiliary outputs | Model local protein-ligand interface semantics | No direct coordinate update | `inter_pair_logits`, `inter_pair_dist_pred`, `inter_pair_geom_*`, `inter_inst_*` |
| C. State-routing, modulation, and diagnostic outputs | Route broad context and expose state descriptors | Usually no direct coordinate update | `p_anchor`, `p_res`, global-to-local residual statistics, mechanism-region scores |

This separation is important for paper writing:

```text
A outputs answer: how should the structure move?
B outputs answer: which local contacts/geometries are meaningful?
C outputs answer: where and when should the model focus or modulate branches?
```

---

## 3. A Outputs: Generative Multi-DOF Updates

These outputs define the actual state-dependent velocity/update field.

### 3.1 Ligand Rigid-Body Motion

Representative outputs:

```text
v_trans
omega
```

Meaning:

- `v_trans`: ligand translation velocity/update.
- `omega`: ligand rotational velocity/update.

These outputs control ligand pose but not ligand internal conformation. They
are responsible for global search, pocket approach, and local pose refinement.

Paper-safe wording:

```text
The ligand rigid-body head predicts translational and rotational updates that
move the current ligand pose toward a holo-like binding configuration.
```

### 3.2 Ligand Torsion

Representative output:

```text
theta_dot
```

`theta_dot` is the per-rotatable-bond torsion velocity/update. It is essential
because a ligand can have a reasonable rigid-body pose while still failing due
to wrong internal torsions.

Important diagnostics:

```text
torsion_target_abs
torsion_pred_abs
torsion_amp_ratio
torsion_sign_acc
cos_th
rel_th_err
rdkit_valid_frac
zero_bias / under-amplitude fraction
```

Paper-safe wording:

```text
The torsion head predicts per-bond internal conformational updates, allowing
the model to correct ligand flexibility beyond rigid-body docking.
```

### 3.3 Protein Side-Chain Chi Motion

Representative outputs:

```text
chi_dot
chi_step_dots
res_chi_update_all
res_chi_gate_all
```

Meaning:

- `chi_dot`: local selected flexible side-chain chi update.
- `chi_step_dots`: intermediate or staged chi diagnostic outputs.
- `res_chi_update_all`: all-residue K-slot chi update proposal.
- `res_chi_gate_all`: neutral compatibility field retained for the historical
  output contract; it does not gate the strict decoder update.

This branch models side-chain induced-fit behavior, especially in
ligand-proximal and pocket/gate residues.

Claim boundary:

```text
This is a side-chain torsion model, not a full rotamer-sampling engine or an
all-atom molecular dynamics simulator.
```

### 3.4 Protein Residue-Frame Motion

Representative outputs:

```text
res_tr_update
res_rot_update
res_frame_gate
```

Meaning:

- `res_tr_update`: per-residue frame translation update.
- `res_rot_update`: per-residue frame rotation update.
- `res_frame_gate`: neutral compatibility field; state-conditioned amplitude is
  represented directly by signed basis coefficients.

This branch gives the model receptor flexibility beyond side-chain chi. It can
represent bounded local/global residue-frame response, but it should not be
overstated as unrestricted backbone dynamics.

Paper-safe wording:

```text
The receptor frame head predicts bounded per-residue frame translations and
rotations, providing a coarse receptor-response field coupled to ligand motion.
```

### 3.5 Low-Rank / Domain-Like Receptor Motion

Representative outputs:

```text
lowrank_res_tr_update
lowrank_res_rot_update
lowrank_res_gate
```

The low-rank branch captures correlated receptor motion with a small number of
global/domain-like modes. In the current design, the intended mode count is
`K = 4`.

`lowrank_res_gate` is retained only as a neutral compatibility field. The
strict decoder uses signed mode and response coefficients without a
multiplicative low-rank gate.

Safe claim:

```text
low-rank/domain-like receptor motion
```

Avoid claiming:

```text
explicit physical domain decomposition
validated normal-mode dynamics
complete hinge-motion simulation
```

---

## 4. Why Auxiliary Outputs Are Needed

Pure endpoint-directed regression can learn conservative or averaged updates
when the same apparent geometry admits different local mechanisms. In docking,
this can appear as:

```text
small ligand torsion amplitudes
unstable torsion signs
conservative side-chain chi updates
under-amplified residue-frame motion
weak distinction between true contact and false contact
```

The auxiliary outputs are designed to help the shared representation resolve
local interface semantics:

```text
which contacts should be recovered,
which close pairs are false contacts,
which contacts are steric clashes,
which residues should respond,
which stage is search-like versus refine-like.
```

They should be described as representation-shaping and diagnostic heads, not as
replacements for the structural multi-DOF update heads.

---

## 5. B Outputs: Local Interaction And Geometry

The local flexible branch constructs ligand atom - protein residue candidate
pairs around the current pose and predicts local interface signals.

### 5.1 Pair-Level Interaction Logits

Representative output:

```text
inter_pair_logits[p, k]
```

Meaning:

```text
For candidate pair p, predict a logit for interaction type k.
```

These logits may be trained against interaction sidecar labels, but they are
not forward-time ground-truth labels and they are not final confidence scores.
When labels come from holo interaction sidecars, the safe interpretation is
target-contact recovery or native-compatible contact guidance. A factual
current-interaction head would require labels computed from the current
geometry.

Paper-safe wording:

```text
The interaction head predicts candidate ligand-atom/residue interaction logits
that encourage the representation to distinguish native-compatible contacts
from noisy or false contacts.
```

### 5.2 Pair Distance Prediction

Representative output:

```text
inter_pair_dist_pred
```

This predicts a reasonable local distance for a candidate interaction pair. It
is useful because different interaction classes have different distance scales
and because "close" does not necessarily mean "correct".

### 5.3 Local Geometry Prediction

Representative outputs:

```text
inter_pair_geom_dist_pred
inter_pair_geom_angle_pred
inter_pair_geom_angle2_pred
inter_pair_geom_offset_pred
```

These heads model local geometry beyond scalar distance. They are useful for
directional or spatially constrained contacts such as hydrogen-bond-like,
aromatic, halogen-like, or offset-sensitive interactions.

All fields in Sections 5.1-5.3 are slices of one shared candidate-pair
interaction/geometry projection. The 14 interaction classes are channels of a
single logits tensor, not 14 independent neural heads.

### 5.4 Instance-Level Geometry

Representative outputs:

```text
inter_inst_index
inter_inst_dist_pred
inter_inst_angle_pred
inter_inst_angle2_pred
inter_inst_offset_pred
```

The public output contract reserves instance-level fields, but the current
strict decoder uses candidate-pair geometry mode: direct `inter_inst_*`
predictions are empty, while loss-side matching maps interaction-instance
labels onto matched candidate-pair geometry predictions. They should therefore
be phrased carefully:

```text
The model supervises candidate-pair geometry with matched interaction-instance
labels when available; it does not currently claim a separate direct
protein-atom interaction-instance prediction head.
```

### 5.5 Terminal / Near-Bound NCI Scorer

The terminal NCI scorer is a separate candidate-analysis module, not a
same-step velocity-field output. Its output taxonomy is richer than the
generator's weak candidate-pair auxiliary:

```text
pair outputs:
  interaction existence
  14-way interaction type logits
  distance / angle / offset-style geometry auxiliaries

site outputs:
  ligand atom site/type logits
  protein residue site/type logits
```

The site outputs intentionally cover both sides of the interface at the chosen
granularity: ligand atoms and protein residues. Protein atoms can still
contribute local geometry / direction evidence inside the scorer, but they are
not a formal supervised site output by default. These terminal scorer outputs
can be used for candidate interpretation, candidate filtering, and later
reward/confidence design, but they should not be described as a direct force or
coordinate controller.

### 5.6 No-Leak Boundary

The no-leak rule is central:

```text
Ground-truth interaction labels may be loaded for losses.
They should not be fed into the model forward representation by default.
```

Implementation-aligned flags:

```text
strip_interaction_from_forward = 1
allow_label_interaction_forward = 0
```

Therefore the paper should not imply that PLIP or holo interaction labels are
available to the model at inference time.

### 5.7 Training-Time Guidance Is Not A Direct Coordinate Controller

The interaction/geometry outputs have two distinct roles:

```text
training:
  matched sidecar losses backpropagate through the shared pair, ligand, and
  residue representations, encouraging native-compatible contact awareness

same forward inference:
  inter_pair_* values are reported as local candidate signals; they are not
  converted directly into a force or coordinate update
```

The local atom/e3nn context and force-like geometric bases can directly enter
the multi-DOF heads. This distinction prevents overclaiming that the current
interaction logits themselves steer coordinates at each integration step.

---

## 6. C Outputs: State Routing, Modulation, And Mechanism Scores

State-routing outputs modulate model behavior and expose interpretable
diagnostics. They usually do not directly update coordinates.

Representative signals:

```text
p_anchor
p_res
global-to-local residual statistics
current-pose local-context statistics
mechanism-region scores
```

### 6.1 Pocket / Residue Belief

`p_anchor` and `p_res` summarize pocket-anchor and residue-level belief. They
help organize global-to-local context, message weights, and bounded broad
pocket hypotheses. They should be distinguished from the current-pose local
candidate interface, which can be wrong during search and is rebuilt at every
state transition.

Claim boundary:

```text
They are belief/context signals, not a guaranteed independent pocket oracle.
```

### 6.2 Learned Routing And Interaction Gates

Routing/interaction gates may modulate context selection or auxiliary branch
usage. They do not multiply the strict protein frame, chi, or low-rank DOF
outputs. Those amplitudes are predicted directly through signed coefficients
or bounded velocities.

Current design principle:

```text
context gates may route information, while DOF outputs remain directly
supervised and diagnostics verify target/pred amplitude and gradients.
```

Future controllers should first use routing/exploration, context budgets, and
accept/stop decisions. They should not restore `gate * raw_DOF_update` merely
to obtain dynamic behavior.

This is especially important for protein full-DOF learning.

### 6.3 Mechanism / Anchor Scores

Representative outputs:

```text
anchor_entry_score
pocket_open_score
entry_accessibility_score
tunnel_required_score
bottleneck_score
key_residue_score
mutation_sensitive_score
```

These are lightweight mechanism-region descriptors. They are useful for
conditioning, diagnostics, confidence/reward design, and future controller
policies.

Claim boundary:

```text
They should not be presented as experimentally validated causal mechanism
discoveries unless separate validation is provided.
```

---

## 7. Energy / Clash / Physicochemical Design

The energy/clash path is best described as a **local physical-consistency hook**
that can provide:

```text
local physicochemical context,
local force-like context,
clash/repulsion diagnostics,
optional weak gradient-alignment losses,
future confidence/reward features.
```

It is not a complete molecular mechanics model and not a binding free-energy
predictor.

### 7.1 Forward-Time Local Context

The local flexible branch produces:

```text
local_physchem_ctx
local_force_vec
pair_response_gate
```

These signals can enter the pose/torsion/local-flex representation. In the
current architecture, local force-like context can contribute to translation,
rotation/torque, and torsion feature construction.

Paper-safe wording:

```text
The local refinement branch exposes physicochemical and force-like context that
can condition ligand pose, torsion, and local receptor-flexibility predictions.
```

### 7.2 Why Not Directly Minimize A Scalar Energy?

For a velocity-field docking model, directly minimizing a pseudo-energy can be
unsafe because:

1. It may push the ligand out of the pocket as the easiest way to reduce clash.
2. It can conflict with holo-directed flow targets.
3. It does not clearly assign credit across translation, rotation, torsion, chi,
   residue-frame motion, and low-rank receptor motion.
4. Attraction/electrostatic terms can be noisy in wrong pockets or high-noise
   states.

Therefore the safer design is:

```text
main objective:
  current state -> holo-like multi-DOF update

energy/clash auxiliary:
  weak local directional signal against severe steric penetration
```

### 7.3 Negative Energy-Gradient Alignment

The intended physical-consistency signal is not:

```text
make E(x_{t+1}) as low as possible
```

but rather:

```text
make the predicted update direction not strongly disagree with local
clash-relief / energy-reducing directions.
```

Conceptually:

```text
current state x_t
  -> pseudo-energy E(x_t)
  -> negative gradient -grad E
  -> force / torque / torsion torque / chi torque
  -> weak directional teacher for the predicted update
```

This is more compatible with a multi-DOF velocity field than a strong scalar
energy loss, but it is not escape-proof: a repulsive negative gradient may
still point away from the pocket. It must remain weak, stage-conditioned, and
validated together with pocket retention and holo-directed flow metrics.

### 7.4 Energy Components

The project can expose simplified components such as:

```text
E_rep
E_elec
E_attr
E_dir
E_total
E_clash
```

Paper-safe interpretation:

- severe atom overlap is the most reliable physical-consistency event because
  it is clearly unphysical; generic soft near-contact repulsion should not be
  equated with an overlap-only clash measure.
- electrostatic, attraction, and directional terms are useful but should be
  weak, gated, and interpreted cautiously.
- these are proxy signals, not true binding free energies.

Recommended priority:

```text
1. clash / vdW repulsion
2. directional or hydrogen-bond-like weak cues
3. electrostatic / attraction proxies under cautious gates
```

### 7.5 Chi Torque

Side-chain chi can also receive a weak local torque teacher. For example:

```text
ligand atom clashes with side-chain atom
  -> local force on side-chain atom
  -> torque around chi axis
  -> weak hint for chi_dot direction
```

This is useful for induced-fit behavior, but it must remain weak relative to
main chi supervision because side-chain targets can be noisy and rotamer
ambiguity is common.

### 7.6 Gating And Runtime Safety

Energy/clash signals should be gated by state trust:

```text
high-noise / global search:
  weaken attraction and detailed physicochemical cues

low-noise / local refinement:
  allow stronger clash-relief and local geometry cues

obvious severe overlap:
  allow stronger repulsion guidance
```

The implementation must also preserve memory safety because pairwise
energy/clash calculations can be expensive. Chunking parameters such as
`energy_clash_site_chunk` and related OOM-shrink logic are engineering controls,
not paper contributions by themselves.

For claim safety, interaction candidate coverage, direct instance outputs, and
ligand-protein atom micro-edge activity must be described as different objects.
Likewise, passive physicochemical context, soft repulsion diagnostics, and an
active energy-alignment loss are different levels of the system.

---

## 8. Relationship Between Output Groups And Energy/Clash

Energy/clash signals interact with the three output groups in different ways:

| Output group | Relationship to energy/clash |
|---|---|
| A. Multi-DOF update heads | Receive weak directional cues for clash relief through force/torque-like context or optional losses |
| B. Interaction/geometry heads | Learn local contact and false-contact semantics that help separate native-compatible interaction from noisy proximity |
| C. Routing/gate/diagnostic outputs | Decide when local physics is trustworthy and expose whether flexible/refinement branches are active |

This supports the central method claim:

```text
CoFlowDock is not just endpoint geometry regression. It exposes local interface,
clash, and physicochemical signals that can guide state-aware multi-DOF
recognition updates.
```

But the claim must remain bounded:

```text
These signals are physical-consistency hooks and auxiliary heads, not a complete
force field or experimentally validated affinity model.
```

---

## 9. Training-Loss Boundary

This paper-facing taxonomy should not imply that every output is strongly
supervised in every formal run.

The current training system supports losses such as:

```text
loss_inter_pair
loss_inter_dist
loss_inter_geom_dist
loss_inter_geom_angle
loss_inter_geom_angle2
loss_inter_geom_offset
loss_energy_clash / E_clash
energy-gradient alignment terms
chi-torque terms
```

However, their contribution depends on configuration weights:

```text
w_inter_pair
w_inter_dist
w_inter_geom_*
w_energy_clash
w_energy_chi_torque
```

Paper-safe phrasing:

```text
The architecture exposes interaction and energy/clash supervision hooks. In
practice these terms can be scheduled or kept weak so that they regularize local
physical consistency without dominating the main supervised multi-DOF flow.
```

Avoid:

```text
CoFlowDock is primarily trained by physical energy minimization.
```

---

## 10. Recommended Methods Text

English version:

```text
CoFlowDock produces three groups of outputs. First, generative multi-DOF update
heads directly parameterize ligand translation, ligand rotation, ligand
rotatable-bond torsion, receptor side-chain chi updates, per-residue frame
translation/rotation, and low-rank correlated receptor motion. These outputs
define the state-dependent recognition velocity field that advances the current
complex state.

Second, local interaction and geometry auxiliary heads predict candidate
ligand-atom/residue interaction logits and local distance/angle/offset
geometry. These heads do not directly update coordinates; instead, they shape
the shared representation to distinguish native-compatible contacts from noisy
false contacts and to model local ligand-receptor interface geometry.

Third, state-routing and modulation outputs, including pocket-anchor and
residue belief, flexible-region gates, physicochemical gates, state-conditioner
statistics, and mechanism-region scores, guide pocket focusing, search/refine
transitions, and receptor-flexibility modulation.

CoFlowDock further exposes clash- and physicochemistry-aware signals through
pose-dependent local features and optional weak pseudo-energy gradient
alignment. Rather than directly minimizing a pseudo-energy score, which can
conflict with holo-directed supervision, the model uses negative pseudo-energy
gradients as local directional teachers. The resulting force- and torque-like
cues can be projected onto ligand translation, rotation, torsion, and receptor
side-chain degrees of freedom, discouraging severe steric penetration while
preserving the primary multi-DOF flow objective.
```

Chinese version:

```text
CoFlowDock 的输出可以分为三组。第一组是多自由度生成更新头，直接参数化配体平移、配体旋转、配体可旋转键扭转、受体侧链 chi 更新、逐残基 frame 平移/旋转以及低秩协同受体运动。这些输出共同定义了依赖当前复合物状态的分子识别速度场。

第二组是局部相互作用与几何辅助头，用于预测候选配体原子-蛋白残基 pair 的相互作用 logits 以及局部距离、角度和 offset 几何。这些输出不直接更新坐标，而是塑造共享表征，使模型能够区分真实结合模式中应被恢复的 native-compatible contacts 与噪声状态下产生的 false contacts，并学习局部配体-受体界面几何。

第三组是状态路由与调制输出，包括 pocket-anchor / residue belief、柔性区域 gate、物化上下文 gate、state-conditioner 统计量以及机制区域分数。这些信号用于辅助 pocket focusing、search/refine 转换和受体柔性响应调制。

此外，CoFlowDock 通过依赖当前位姿的局部物化特征和可选的弱 pseudo-energy 梯度对齐，引入碰撞和物理合理性信号。模型不把代理能量分数作为主要优化目标直接最小化，因为这可能与指向 holo 构象的监督更新冲突；相反，模型将代理能量的负梯度作为局部方向教师，并将 force / torque-like cues 投影到配体平移、旋转、扭转以及受体侧链自由度上，从而在保持主多自由度流目标的同时抑制严重位阻穿透。
```

---

## 11. Claim Boundary Checklist

Use:

```text
state-aware multi-DOF update outputs
contact-aware auxiliary heads
local interaction geometry prediction
physicochemical context
weak energy/clash directional guidance
mechanism-region belief scores
search/refine modulation
```

Avoid:

```text
interaction logits are final pose confidence
energy module predicts binding affinity
energy/clash loss is the main training objective
mechanism scores are experimentally validated causal explanations
all auxiliary heads are strongly supervised and converged in every run
the model is a full molecular mechanics or MD simulator
```

One-sentence paper boundary:

```text
The auxiliary outputs shape and diagnose the recognition representation, while
the primary structural generation is performed by the multi-DOF update heads.
```
