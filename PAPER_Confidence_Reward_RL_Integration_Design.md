# CoFlowDock Confidence, Scoring, And RL Integration Design

Last updated: 2026-06-19

Document family: paper / method design.

This document is the integration design for **confidence estimation, candidate
ranking, reward construction, and the bridge into RL post-training**.

It is intentionally not a replacement for:

- forward architecture design: `PAPER_Forward_Network_Architecture_Methods.md`
- supervised training guidance: `coflowdock_training_guidance.md`
- loss/command details: `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md`
- affinity/interaction state semantics:
  `CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`
- RL mainline algorithm: `PAPER_RL_Posttraining_Mainline.md`

The purpose here is narrower and practical: after the supervised full-DOF
generator can produce trajectories, how should CoFlowDock decide which generated
states are trustworthy, how should physical/interaction signals be organized,
and how should those signals later become a reward interface for RL?

Do not use this file as a run-progress log. Current checkpoints, active run
directories, OOM state, and unfinished engineering tasks belong in the project
docs.

---

## 1. Method Baseline To Integrate With

The active project line is **CoFlowDock v05 full-DOF / ColdBridge-CoFlow
recognition**. The current supervised generator is expected to model:

- ligand translation, rotation, and rotatable-bond torsion;
- protein side-chain chi motion;
- protein residue-frame translation and rotation;
- K=4 low-rank/domain-like receptor motion;
- CoFlow current-state correction with `current_geom` targets;
- ColdBridge apo-to-holo path prior fused into CoFlow online protein decoys.

For concrete handoff checkpoints, active cache roots, and formal training
commands, read the project/engineering docs. This paper/method design only
records the architectural and algorithmic assumptions needed by the confidence
and RL layers.

Important constraints that this design must preserve:

- keep `coflow_lig_tor_target_mode=current_geom`;
- keep `coflow_res_tr_target_mode=current_geom`;
- treat FM and CoFlow as different current-state teachers, not as identical
  labels;
- do not feed holo labels, PLIP labels, or endpoint-derived success labels into
  generation-time forward inputs;
- keep clean and recovered cache roots separate for diagnosis and calibration;
- do not call reranking, heuristic filtering, or supervised confidence training
  "RL".

---

## 2. Layered System View

The correct high-level integration is:

```text
supervised full-DOF generator
  -> rollout / candidate trajectory bank
  -> confidence and ranking model
  -> reward / preference model
-> RL recognition controller
```

This is a nested, not collapsed, closed loop:

```text
inner loop:
  x_t -> belief-guided routing + current candidate interface
      -> multi-DOF generator -> x_(t+1) -> recompute context

outer loop:
  frozen/versioned rollout candidates -> confidence/CoLDDT -> terminal
  affinity/rank -> candidate selection
```

The inner loop may use current-state geometry at every step; the outer loop may
use generated candidate quality only after a versioned trajectory bank exists.

Each layer has a different role.

**Supervised generator**

Learns the multi-DOF velocity field from FM, full-DOF protein targets,
ColdBridge path fields, and CoFlow current-state correction. This is the core
model that moves the complex.

**Candidate / trajectory bank**

Stores multiple generated trajectories and final poses from a frozen supervised
checkpoint. It is the data source for confidence, ranking, reward modeling, and
offline RL.

**Confidence / ranking model**

Predicts whether a generated state or trajectory is likely to be correct,
physically acceptable, and mechanistically plausible. It does not change the
generator by default.

**Reward / preference model**

Combines confidence, clash, interaction, geometry, and path-quality signals into
a scalar or vector reward interface for RL.

**RL recognition controller**

Learns a policy over recognition decisions such as step acceptance, step size,
routing/exploration strength, global/local context budget, local refinement
emphasis, and stop/continue decisions. It should be treated as post-training
unless the code later proves an active RL implementation. The first controller
must not use a learned multiplicative gate to suppress raw ligand or protein DOF
updates.

---

## 3. Confidence Is Not Affinity

The first confidence module should estimate **pose and trajectory reliability**,
not binding affinity.

Recommended confidence targets:

- ligand pose confidence: final ligand RMSD / success probability;
- ligand torsion confidence: torsion residual quality and nonzero torsion
  recovery;
- receptor response confidence: whether residue-frame / chi motion is plausible
  and not over-deforming stable regions;
- interaction confidence: contact recovery, hydrogen-bond/contact consistency,
  and false-contact risk;
- clash risk: steric clash probability or clash severity;
- path confidence: smoothness, monotonic clash relief, and stable-core
  preservation along the trajectory;
- convergence confidence: whether additional steps are likely to improve or
  degrade the current state.

Affinity prediction can be added later, but it should be explicitly labeled as
an optional downstream task. It should not be mixed into early confidence labels
unless there is reliable affinity supervision. Experimental affinity should be
treated as a terminal / near-bound candidate property, not as a dense label for
all flow-matching intermediate states.

---

## 4. Confidence Module Design

### 4.1 Inputs

Use inputs available at inference time or generated by the model itself:

- final ligand pose and torsion state;
- final protein residue-frame state and chi state;
- trajectory summaries: step count, update magnitudes, clash trend, contact
  trend, path smoothness;
- local interaction/physicochemical outputs already produced by the forward
  network, such as interaction-pair logits, predicted pair distances, local
  force-like vectors, and pair response gates;
- pocket-anchor / mechanism scores from the anchor branch;
- routing entropy/top-k belief mass, local candidate density, and atom-context
  activity when available;
- dataset/source metadata, including clean vs recovered root, as calibration
  metadata.

Do not use holo-only labels, true RMSD, or PLIP ground-truth labels as forward
inputs at inference time. They may be used only as training labels for the
confidence module.

### 4.2 Outputs

Use a multi-head confidence model rather than a single opaque score:

```text
pose_confidence          probability final ligand pose is acceptable
torsion_confidence       probability ligand torsion state is acceptable
receptor_confidence      probability protein response is plausible
interaction_confidence   probability local interactions are consistent
clash_risk               probability/severity of steric clash
path_confidence          probability trajectory is smooth and stable
stop_or_continue_score   whether more refinement is likely to help
rank_score               calibrated scalar for candidate ranking
```

`rank_score` should be derived from the calibrated heads, not treated as a
mysterious single label. This keeps the model interpretable and useful for
debugging.

### 4.3 Losses

Recommended first-version losses:

- BCE / focal BCE for binary success labels;
- Huber or L1 for continuous RMSD-like / clash-like labels;
- pairwise ranking loss within candidates from the same complex;
- calibration loss or post-hoc temperature scaling for confidence calibration;
- source-stratified metrics for clean vs recovered roots.

Early confidence training should not backpropagate into the generator. Keep it as
a separate head/checkpoint until the confidence model is validated.

---

## 5. Candidate And Trajectory Bank

The trajectory bank is the required bridge between supervised generation,
confidence learning, terminal affinity scoring, and RL.

For each complex, store multiple rollouts:

```text
sample_id
source_root
clean_or_recovered_flag
initial_apo_state_summary
seed
sampling_config
final_ligand_pose
final_ligand_torsion
final_protein_frame_state
final_chi_state
per_step_update_norms
per_step_clash_scores
per_step_contact_scores
per_step_anchor_scores
per_step_branch_gates
final_geometry_metrics
final_interaction_metrics
success_labels_when_available
```

The bank should be balanced across:

- Apo2Mol clean;
- APObind clean;
- Apo2Mol recovered;
- APObind recovered;
- easy / medium / hard complexes;
- low-torsion and high-torsion ligands;
- small local receptor changes and large receptor changes;
- known OOM/hard samples, when they can be safely capped.

This bank should be generated from frozen checkpoints first. Do not create a
moving-label setup where the generator changes while confidence labels are being
created, unless the training loop explicitly versions the generator and bank.

The same bank is required before serious affinity training. Without multiple
candidate structures per protein-ligand input, an affinity head can collapse to
a protein/ligand identity prior and fail to distinguish different generated
poses for the same pair.

---

## 6. Clash, Energy, And Interaction Signals

The project already contains local interaction and physicochemical machinery in
the forward architecture, but these signals must be used with clear semantics.

Recommended hierarchy:

```text
valid molecular geometry
  > low steric clash
  > correct pocket/contact formation
  > plausible protein response
  > smooth recognition path
  > optional energy proxy
```

Do not treat a simple energy proxy as true binding free energy. In this project,
energy-like and interaction-like terms are best used as:

- auxiliary confidence features;
- clash and contact diagnostics;
- reward components for RL;
- candidate reranking signals;
- regularizers for obviously unphysical states.

They should not dominate early supervised full-DOF training unless validation
shows they improve both pose quality and protein-response quality.

Interaction labels must also preserve state semantics. Labels computed from the
current geometry can support factual current-contact prediction. Holo/PLIP
sidecar labels should be described as target-contact recovery or
native-compatible contact guidance, not as current-contact truth at arbitrary
intermediate states.

Recommended reward/scoring components:

```text
R_pose          ligand pose / torsion quality proxy
R_clash         clash reduction and final clash penalty
R_contact       contact recovery and false-contact penalty
R_receptor      plausible residue-frame / chi response
R_path          smoothness and stable-core preservation
R_anchor        pocket-anchor / recognition-mechanism consistency
R_energy_proxy  weak optional energy-like term
```

The total score should be auditable:

```text
R_total = weighted_sum(
    R_pose,
    R_clash,
    R_contact,
    R_receptor,
    R_path,
    R_anchor,
    R_energy_proxy
)
```

All component weights should be logged. A reward that cannot be decomposed should
not be used for debugging or paper claims.

---

## 7. Confidence To RL Bridge

Confidence and RL should be connected in stages.

### Stage 1: Confidence-ranked inference

Generate multiple candidates, score them with the confidence model, and select
top-ranked poses. This is not RL. It is supervised reranking.

### Stage 2: Reward model / preference model

Use the trajectory bank to train a reward or preference model. Candidate A should
score higher than candidate B when A has better ligand pose, fewer clashes,
better contact recovery, more plausible protein motion, and smoother path
behavior.

### Stage 3: Offline RL recognition controller

Train a controller on the frozen trajectory bank. The controller should not be
allowed to freely invent arbitrary coordinates. Its actions should be bounded and
interpretable, such as:

- accept / reject / damp a generated update;
- choose step size;
- choose exploration strength;
- choose global/local context and local-refinement budgets;
- trigger local refinement;
- choose stop/continue or accept/reject decisions.

The first controller should leave raw multi-DOF outputs untouched. Any later
branch scaling must be bounded, centered on a no-op scale of one, protected by
amplitude diagnostics, and compared against a routing-only controller.

### Stage 4: Optional online fine-tuning

Only after offline RL is stable, consider limited online fine-tuning with strict
guards:

- clash guard;
- stable-core drift guard;
- receptor-motion magnitude guard;
- ligand geometry guard;
- OOM/hard-sample guard;
- no-leak label separation.

The detailed RL algorithm, phase ordering, and safety checks belong in
`PAPER_RL_Posttraining_Mainline.md`.

---

## 8. Conflict Handling

This design must preserve the lesson from earlier diagnostics: FM and CoFlow can
both be self-consistent while pointing in different directions, because they
condition on different current states.

For confidence/RL integration:

- do not force FM and CoFlow labels to be identical;
- do not use CoFlow sidecar torsion targets that are detached from current
  geometry;
- keep CoFlow ligand torsion under controlled weight when it competes with FM;
- use confidence/reward to judge generated trajectory quality, not to overwrite
  the supervised current-state semantics;
- log target alignment, conflict fraction, branch gates, and update magnitudes.

For RL:

- reward should evaluate the resulting state and path, not blindly reward large
  updates;
- controller actions should manage routing, context budget, branch usage, and
  step acceptance without collapsing raw DOF amplitudes;
- RL should learn when to trust global pose, torsion, receptor-frame, chi, and
  local refinement signals.

---

## 9. Validation Metrics

Confidence validation should include:

- top-1 / top-k ligand RMSD success rate;
- clash-filtered success rate;
- Spearman / Kendall correlation between confidence and final quality;
- AUROC / AUPRC for success prediction;
- expected calibration error;
- root-wise calibration for clean vs recovered roots;
- per-dataset calibration for Apo2Mol vs APObind;
- failure stratification by ligand torsion count, receptor motion size, and
  sample source.

RL/reward validation should include:

- win rate over the frozen supervised generator;
- win rate over confidence reranking alone;
- clash-filtered success improvement;
- interaction/contact recovery improvement;
- stable-core drift distribution;
- receptor-frame and chi update reasonableness;
- trajectory smoothness;
- OOM and skipped-sample counts;
- degradation rate on easy cases.

Training stability should not be judged only by total loss. Use per-DOF metrics,
conflict diagnostics, branch gates, update magnitudes, and root-stratified
performance.

---

## 10. Recommended Implementation Order

1. Keep improving the supervised full-DOF generator until ligand torsion,
   residue-frame motion, low-rank protein motion, and local chi diagnostics are
   stable enough.
2. Add a trajectory-bank export script for frozen checkpoints.
3. Add confidence labels and bank audit tools.
4. Train confidence/ranking as a separate module without generator gradients.
5. Use confidence-ranked inference to confirm practical gain.
6. Build reward/preference labels from the bank.
7. Train offline RL recognition controller.
8. Consider guarded online RL or adapter tuning only after offline RL passes
   safety gates.

Before a learned controller, test a deterministic no-parameter
Route-Interface baseline driven only by inference-safe belief entropy, current
geometry, and graph-budget summaries. It establishes whether dynamic routing is
useful before new controller parameters are introduced.

Do not start RL before candidate-bank quality and confidence calibration are
measured. RL on an unstable generator or noisy reward will amplify the wrong
behaviors.

---

## 11. Paper-Safe Wording

Recommended wording:

```text
CoFlowDock first learns a state-aware multi-DOF generative velocity field for
ligand-receptor recognition. A subsequent confidence and reward layer evaluates
generated recognition trajectories using geometry, clash, interaction, receptor
response, and path-smoothness signals. This layer provides the basis for
post-training reinforcement learning, where a recognition controller learns to
guide update acceptance, branch emphasis, and refinement decisions rather than
directly replacing the learned molecular generator.
```

Chinese version:

```text
CoFlowDock 首先通过监督流匹配学习蛋白质-配体复合物的状态感知多自由度速度场。
随后，置信度与奖励层从几何质量、碰撞缓解、相互作用形成、受体柔性响应以及路径平滑性
等维度评估生成的识别轨迹。该层为后训练强化学习提供奖励接口，使识别控制器学习更新
接受、分支侧重和精修决策，而不是直接替代已经学到的分子生成器。
```

Avoid overclaims:

- do not claim current supervised training is already RL;
- do not claim energy proxy equals binding free energy;
- do not claim confidence equals affinity;
- do not claim reranking is a recognition policy;
- do not claim global protein dynamics are solved without validation.

---

## 12. Engineering Checklist

Before implementing confidence/RL code, explicitly decide:

```text
Does it change model state_dict shape?
Can old checkpoints load without resume_shape_safe?
Is it a separate checkpoint/module?
Does it require PT/cache rebuild?
Does it use labels that would leak holo information into inference?
Are clean and recovered roots logged separately?
Are all reward/confidence components decomposed in logs?
Can it run as confidence-only before RL is enabled?
```

Preferred compatibility policy:

- confidence module: separate checkpoint first;
- reward model: separate checkpoint first;
- RL controller: separate checkpoint first;
- generator fine-tuning: optional later, guarded, and explicitly versioned.

This keeps the current full-DOF generator usable while adding recognition-level
selection and control on top of it.
