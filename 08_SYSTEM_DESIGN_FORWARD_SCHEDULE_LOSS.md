# 08 System Design: Forward Framework, Interpolation Schedule, Targets, And Losses

## 2026-08-09 protein-DOF retirement correction

The compatibility-named lowrank/domain-like coarse response branch is deleted
from the active model/config/loss/runtime contract and is not planned for
reintroduction. Historical text below has been reconciled to the retained
protein DOFs: full-residue frame translation/rotation, all-residue chi, local
chi/frame response and Dynamic anchor routing. Target/head/loss existence still
does not prove closed-loop coordinate use.

## 2026-07-27 Implemented/Trained/Integrated System Boundary

The active run trains only Static Trunk V5. The complete architecture remains
the target system, but module existence, historical loss evidence, and
closed-loop coordinate use are independent facts:

| Module / degree of freedom | Implemented | Trained evidence | Closed-loop used | Current interpretation |
|---|---:|---:|---:|---|
| Static V5 global distogram, route, broad Pairformer, sparse canonical state | yes | yes, stopped graph-seed baseline; clean distribution not trained | conditioning after promotion | next Static run waits for clean PT audit |
| Dynamic Backbone `p_anchor` / `p_res` | yes | historical | recomputed by iterative audit | learned routing, not chi action |
| ligand translation / rotation / torsion V3 | yes | historical | yes | generator DOF |
| local protein chi | yes | historical | yes | current-distance/topology-selected |
| residue-frame translation / rotation | yes | historical | yes, scope-limited | proposal for all residues, applied subset |
| all-residue chi | yes | historical loss | no | full-DOF promotion blocker |
| RL/MART-AWFM controller | no | no | no | planned only |

Retired lowrank checkpoint/config keys are recognized only by explicit migration
audit code. They do not recreate an output head or runtime action.

### Learned routing versus rule-based action selection

```mermaid
flowchart LR
  ST["Static distogram"] --> SR["deterministic residue/anchor route"]
  SR --> DB["Dynamic Backbone + x_t,t"]
  DB --> P["learned p_anchor/p_res"]
  P --> CTX["bounded context selection"]
  XP["current ligand-protein atom distances"] --> RULE["distance shells/topK/caps"]
  TOPO["legal chi topology"] --> RULE
  RULE --> CHI["chi_enable_mask/local_chi_index"]
  CTX --> LIB["Local Interface Builder"]
  CHI --> LIB
  LIB --> DEC["Decoder proposals"]
  SCOPE["protein_frame_apply_scope"] --> APPLY["coordinate action set"]
  DEC --> APPLY
```

Broad shell/topK/max-res/atom caps bound expensive high-resolution context.
`max_chi` bounds the topology-valid local chi action list. `local_res` is
context; `local_chi_index` is the chi action index. Residue-frame outputs exist
per residue, while the configured apply scope limits actual coordinate
writeback. A residue can therefore be modeled, receive an output, be supervised,
or move in inference—four different sets.

### Planned protein integration hierarchy

The preferred research design is not implemented:

```text
apo-derived shared low-frequency/coarse modes
-> cooperative whole-protein response
fullres residue-frame residual
-> local deviations after removing coarse common motion
all-residue chi proposal
-> weak broad side-chain response
local chi residual
-> de-duplicated pocket adaptation
geometry projection/repair
-> peptide continuity and valid bonds
```

Compare that residual hierarchy with partitioned scopes and a joint constrained
solve before implementation. Every design must define overlap removal,
frame/chi ordering, peptide continuity, Euler/Heun consistency, apo-only stable
core, and cumulative caps.

Last updated: 2026-07-13

This is an engineering system note for the CoFlowDock v05 line, including
historical Stage2/Stage A decisions where explicitly labeled.
It records how forward state construction, interpolation schedules, target
construction, and losses are organized in the project.

Paper-facing method wording belongs in:

```text
PAPER_Core_Ideas_Claim_Boundaries.md
PAPER_Forward_Network_Architecture_Methods.md
PAPER_Confidence_Reward_RL_Integration_Design.md
PAPER_RL_Posttraining_Mainline.md
```

Do not use this file as the final manuscript text. It may contain engineering
constraints, active config fields, and training-policy details.

## 1. System Objective

CoFlowDock learns flexible blind docking from apo input:

```text
input:
  ligand identity / SMILES-derived graph
  apo protein structure

training endpoint:
  holo ligand pose
  holo-like hierarchical protein response

model output:
  state-dependent velocities over ligand and protein degrees of freedom
```

The model is not only learning "where is the ligand". It is learning how a
current protein-ligand state should move toward a holo-like state.

## 1.1 Paper-Level Mathematical View

Let:

```text
P_apo  = apo receptor structure
G_L    = ligand graph derived from SMILES/SDF
x_t    = current docking state
x_1    = holo/reference endpoint
t      = training time or noise level
```

The model predicts a coupled velocity:

```text
v_theta(x_t, t, P_apo, G_L)
  = (v_tr, v_rot, v_tor,
     v_fullres_tr, v_fullres_rot,
     v_allres_chi, v_local_chi, v_aux)
```

The training target is:

```text
u(x_t, x_1, t)
```

and the key requirement is:

```text
u must be computed from the same x_t that was passed into the model.
```

This is the state-consistency principle.

The same principle also defines what should not be a dense current-state target.
Experimental affinity is not a current-state velocity or recovery target; it is
a terminal / near-bound candidate property. See
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`.

## 2. High-Level Pipeline

```mermaid
flowchart TD
  A["Raw apo/holo/ligand data"] --> B["Preflight audit"]
  B --> C["v05 PT/cache production"]
  C --> D["Training dataset"]
  D --> E["Sample current state x_t"]
  E --> F["Model forward"]
  F --> G["Velocity predictions"]
  E --> H["State-consistent target construction"]
  H --> I["Multi-task losses"]
  G --> I
  I --> J["Optimization"]
  F --> K["Closed-loop inference / trace audit"]
```

Training repeatedly samples a current state `x_t`, computes the velocity target
from that actual state to the endpoint, and trains the model to predict that
velocity.

## 2.1 End-To-End System Table

| Stage | Input | Output | Main risk |
|---|---|---|---|
| Raw data audit | apo/holo PDB, ligand SDF | preflight CSV/JSON, ok IDs | bad ligand/protein mismatch |
| Base graph cache | raw sample | `graph.pt`, `meta.json`, `qc.json` | wrong atom/order/schema |
| Sidecar build | graph + raw/meta | ESM/RDKit/energy/interaction/CoFlow sidecars | missing/noisy labels |
| Current-state sampling | graph + sidecars | FM and CoFlow current states | distribution too easy/hard |
| Forward | apo-safe features + current state | multi-DOF velocities | label leakage or inactive heads |
| Target construction | current state + endpoint labels | current->holo velocity targets | target-state mismatch |
| Loss | predictions + targets + masks | weighted objective | sparse-mask illusion |
| Monitoring | logs/metrics | active-window dashboards | misleading total loss |
| Closed-loop audit | checkpoint + input | integrated trajectory | teacher-forced/inference mismatch |
| Candidate scoring | frozen rollout candidates | confidence / affinity / reward labels | using terminal labels on arbitrary x_t |

## 3. State Variables And Degrees Of Freedom

The state contains ligand and protein components.

### 3.1 Ligand state

| Variable | Meaning | Output |
|---|---|---|
| ligand atom coordinates | current ligand geometry | indirectly updated by rigid + torsion |
| ligand center | translation state | `lig_tr_dot` |
| ligand orientation | rotation state | `lig_rot_dot` |
| rotatable bond angles | internal conformation | `theta_dot` |

### 3.2 Protein state

| Variable | Meaning | Output |
|---|---|---|
| full-residue frames | residue-level receptor coordinate frames | full-residue translation/rotation velocity |
| all-residue chi angles | K=4 side-chain torsion slots per residue | broad chi velocity |
| local active chi/frame | pocket-focused flexible topology | local induced-fit residuals and loss support |
| current-pose flexible topology | possible flexible action space | masks/gates/diagnostics |

### 3.3 Auxiliary state

| Signal | Role |
|---|---|
| interaction sidecar | loss labels / diagnostics, not forward input |
| energy sidecar | weak physical regularization / diagnostics |
| CoFlow path sidecars | endpoint/path/region supervision |
| mechanism anchor | weak region/recognition signal |

## 4. Forward Framework

### 4.1 Forward input boundary

The forward pass may use:

```text
apo protein coordinates/features
ligand graph and current coordinates
current time/noise level
current-state-derived masks
precomputed apo-safe sidecars
```

The forward pass must not use:

```text
holo endpoint coordinates as input
holo-derived flexible masks as input
interaction labels as input
current->holo target velocities as input
```

Labels are only for loss and diagnostics.

### 4.2 Conceptual forward equation

The model approximates:

```text
v_hat = f_theta(x_t, t, apo_features, ligand_features)
```

where `v_hat` includes:

```text
ligand translation velocity
ligand rotation velocity
ligand torsion velocity theta_dot
protein full-residue frame velocity
protein K=4 low-rank/domain-like velocity
protein all-residue and local chi velocity
auxiliary endpoint/mechanism outputs
```

### 4.3 Engineering forward components

The implementation is distributed across:

```text
scripts/train_se3torsion_fm.py
multiflowdock/train/trainer_se3torsion_fm.py
multiflowdock/models/se3torsion_field.py
configs/train_coflowdock_apo2mol.yaml
```

The upgraded active forward path is:

```text
HeteroConditionedField:
  ligand / residue / anchor scalar and vector representations
  p_anchor / p_res belief-guided cross messages and late ligand feedback

InterfacePreservingStrictSE3Decoder:
  global-to-local scalar residual
  current-pose local protein-atom e3nn TP-lite context
  invariant coefficients over equivariant vector bases
  ligand and gate-free protein multi-DOF updates
  candidate-pair interaction/geometry outputs
```

Several YAML/CLI compatibility fields still name historical torsionflow,
state-conditioner, unified-velocity, or CoFlow components. Their presence alone
does not prove an active strict-forward branch. In the historical Stage A3 command,
the strict decoder is the output path, CoFlow online decoy/losses and the CB
bridge are explicitly off, and the old `CoFlowStateConditioner` is not the
active fusion module. The active cross-scale fusion is the strict decoder's
global-to-local scalar residual, which does not generate raw xyz vectors.

### 4.4 Dynamic Routing And Current Candidate Interface

At every forward step, the model uses two nested spatial scopes:

```text
global scope:
  p_anchor / p_res belief -> anchor/residue routing, message weights, and
  belief-weighted pooled context

local scope:
  current ligand pose in x_t -> bounded local residues, protein atoms, chi
  entries, and candidate ligand-atom/residue pairs
```

The local scope is a current candidate interface, not a ground-truth binding
interface. It may be wrong during blind search and is rebuilt after each state
transition. Candidate-pair interaction outputs do not directly control the
same-forward coordinate update. Instead, their weak target-recovery losses
shape the shared representation during training; local atom/e3nn force-like
context is the local geometry signal that directly enters DOF heads.

## 5. Training State Construction

Training requires constructing current states `x_t`. The current system has two
main state families.

### 5.1 Main FM current state

Main FM creates a ligand/protein state according to the curriculum and trains the
main velocity heads. With the full-DOF path enabled, FM is not ligand-only: the
forward state includes an apo-to-holo interpolated receptor full-residue frame
state when valid v05 targets exist.

Conceptually:

```text
x_t^FM = interpolate_or_corrupt(seed/current, endpoint, t)
target^FM = velocity(x_t^FM -> holo)
```

This is where main ligand translation, rotation, torsion, full-residue receptor
frame, low-rank/domain-like receptor motion, and all-residue chi supervision can
come from.

### 5.2 CoFlow online current state

CoFlow online decoy constructs another current state:

```text
x_t^CF = online CoFlow decoy
target^CF = velocity(x_t^CF -> holo)
```

Critical rule:

```text
CoFlow ligand torsion target must be computed from x_t^CF itself.
```

This is why the default is:

```yaml
coflow_lig_tor_target_mode: current_geom
```

For protein frame targets the matching rule is:

```yaml
coflow_res_tr_target_mode: current_geom
```

The residue-frame velocity must be computed after all online noise and optional
ColdBridge-CoFlow fusion have created the actual protein state passed to the
model.

### 5.2.1 ColdBridge-CoFlow fusion

ColdBridge is an offline apo-to-holo path prior stored in v05 CoFlow sidecars.
It is constructed from aligned apo/holo protein geometry and includes B0-B5
protein residue-frame path states, path-valid masks, case type, and supporting
protein-ligand path/probe signals.

CoFlow online decoy is the training-time current-state constructor. It is not a
model-generated rollout. When CB-CoFlow fusion is enabled, the trainer blends or
replaces the online protein decoy state with the ColdBridge path state near the
regions that matter most for docking:

```text
online protein decoy/noisy state
  -> select ColdBridge progress p / B0-B5 path state
  -> apply near pocket/gate/moving residues by default
  -> recompute current_geom protein targets from the fused state
```

The reason to apply this mostly near pocket/gate/moving residues is cost and
signal quality. The model still has full-residue outputs, but local pocket
geometry carries the strongest ligand-coupled atom-level supervision, while
farther regions are better handled through residue-frame and low-rank/domain
signals.

Important boundary:

```text
ColdBridge constrains training current-state construction.
It does not feed holo endpoints as forward labels.
It does not replace state-consistent target construction.
It does not mean the training decoy was generated by the model.
```

## 5.3 FM State Versus CoFlow State

This distinction is central:

| Teacher | Current state | Torsion target should mean |
|---|---|---|
| Main FM | `fm_b.lig_pos_t` | rotate this FM conformer toward holo |
| CoFlow online | `coflow_decoy.lig_pos_t` | rotate this CoFlow online conformer toward holo |

The two targets may differ in sign. That is not automatically an error. The
error is when a teacher's target is not computed from its own current state.

## 6. Interpolation And Corruption Schedule

The project uses a curriculum over current-state difficulty. The schedule is not
just a scalar noise schedule; it changes what kind of docking problem the model
sees.

## 6.0 Schedule As A Training Distribution

The training distribution is better described as:

```text
x_t ~ q_stage(x_t | x_1, P_apo, G_L)
```

where `q_stage` changes across training stages and within a batch:

```text
q_stage =
  mixture(search states, refine states, hard-refine states, CoFlow online decoys)
```

This matters because a flow model only learns the regions of state space it sees.
If the schedule only samples near-holo states, the model may not learn blind
search. If the schedule only samples coarse states, torsion and side-chain
refinement may remain weak.

Search and refine are not separate neural networks. The same field and strict
decoder receive different `x_t` and time/noise conditions, then dynamically
recompute routing and local context. In Stage A3, inspect the actual run command
before claiming an epoch-level DOF ramp: `dof_schedule_enable` is a runtime
override, and the current baseline continuation deliberately uses it off while
keeping all main FM/full-DOF heads active.

### 6.1 Time variable

The training time/noise variable `t` controls how far the current state is from
the endpoint. Exact implementation details are in the trainer, but the useful
concept is:

```text
small/noisy-search side:
  harder, more global correction

near-refine side:
  closer to endpoint, local correction and torsion refinement
```

Paper wording:

```text
We sample current states from a mixture of coarse search and local refinement
distributions. The time/noise variable controls the distance to the holo
endpoint, while additional hard-refine perturbations expose larger orientation
and torsion errors near the binding pocket.
```

### 6.2 Search versus refine mixture

Current config exposes:

```yaml
p_refine: 0.75
t_search_lo: 0.02
t_search_hi: 0.60
t_refine_lo: 0.25
t_refine_hi: 0.85
```

Meaning:

- search samples teach coarse global correction
- refine samples teach local pose and torsion repair
- both must stay present because blind docking requires both pocket discovery
  and fine conformational correction

### 6.3 Hard refine schedule

Current config exposes:

```yaml
hard_refine_enable: 1
hard_refine_prob: 0.25
hard_refine_t_lo: 0.28
hard_refine_t_hi: 0.68
hard_refine_rot_sigma: 1.25
hard_refine_torsion_local_deg: 120.0
```

Role:

- prevent the model from learning only tiny near-holo corrections
- expose larger local orientation/torsion errors
- keep torsion alive

Risk:

- if hard states dominate too early, optimization becomes noisy
- if too weak, torsion stays under-amplified

### 6.4 Torsion local schedule

Current config exposes:

```yaml
p_torsion_local_search: 0.95
torsion_local_deg_search: 35.0
p_torsion_local_refine: 0.90
torsion_local_deg_refine: 105.0
torsion_output_clip_deg: 180.0
```

Interpretation:

- search: frequent but smaller torsion perturbations
- refine: large enough torsion perturbations to train correction
- output clipping prevents pathological huge updates

### 6.5 CoFlow online decoy schedule

Current config exposes:

```yaml
coflow_decoy_t_lo: 0.45
coflow_decoy_t_hi: 0.90
coflow_decoy_trans_std: 1.5
coflow_decoy_atom_noise_std: 0.15
coflow_decoy_res_noise_std: 0.05
```

Role:

- create current online decoys for CoFlow auxiliary supervision
- expose local protein-ligand adaptation signals
- provide a second state teacher for endpoint-directed velocity

Risk:

- CoFlow current state may disagree with FM current state
- ligand torsion target must be current-geom to avoid mismatch
- CoFlow ligand torsion should be low-weight initially

### 6.6 Inference schedule alignment

Closed-loop validation must use an inference schedule that is compatible with
the training distribution. Otherwise, a model trained with active torsion/refine
corruption can look artificially weak if inference only samples tiny internal
conformation changes.

For current v05 formal checkpoints, the aligned audit profile is:

```bash
--upperbound-profile formal_v05
```

This profile keeps blind pocket-first inference, but aligns important runtime
knobs with the current training/data production policy:

```text
RDKit pool:              32 conformers, keep top 8
current-pose flex cap:   16 active chi residues
search torsion noise:    35 deg local max
refine torsion noise:    105 deg local max with time scaling
t_start_refine:          0.65
effective refine torsion: about 36.75 deg
```

### 6.7 Spectral bias and multi-stage training rationale

The current curriculum also addresses a frequency-principle problem common in
generative models. Global, smooth, frequently repeated structure is easier to
learn than local, sparse, sharp binding geometry.

In docking terms:

| Component | Frequency view | Expected learning order |
|---|---|---|
| ligand center / pocket localization | low frequency | early |
| global ligand orientation | mid-low frequency | early to mid |
| ligand torsion | high frequency | mid to late |
| side-chain chi | high frequency | late / needs focused supervision |
| residue-frame pocket response | mid-high frequency | late / label-audit dependent |
| contact, clash removal, H-bond geometry | high frequency | requires closed-loop and local validation |

This explains why the project uses staged supervision:

```text
1. establish global pose and stable velocity learning;
2. keep ligand torsion alive with amplitude/sign auxiliaries and hard-refine states;
3. add CoFlow as a state-consistent low-weight auxiliary rather than a second dominant teacher;
4. use closed-loop validation and replay to target high-frequency rollout failures;
5. consider protein-flex-focused training only after target/data/gate audits.
```

For paper writing, the key point is that flexible blind docking is not only a
coarse pose generation problem. A successful model must move from low-frequency
global pose correctness to high-frequency local binding geometry correctness.

## 7. Target Construction

The most important target rule:

```text
target velocity must be computed from the same current state that the model sees.
```

### 7.1 Ligand translation target

Conceptually:

```text
target_tr = holo_ligand_center - current_ligand_center
```

Depending on time scaling and trainer implementation, this may be scaled by the
flow schedule. The semantic endpoint is always current -> holo.

### 7.2 Ligand rotation target

Conceptually:

```text
target_rot = relative rotation from current ligand frame to holo ligand frame
```

This supervises orientation velocity, not final coordinates directly.

### 7.3 Ligand torsion target

Conceptually:

```text
current_theta = dihedral(current ligand coordinates)
holo_theta    = dihedral(holo ligand coordinates)
target_theta  = wrap_to_pi(holo_theta - current_theta)
```

For CoFlow:

```text
current_theta must come from coflow_decoy.lig_pos_t
```

not from a precomputed sidecar delta.

This is the central state-consistency fix.

### 7.4 Protein frame target

Conceptually:

```text
target_res_tr  = holo/local frame position - current/local frame position
target_res_rot = relative local frame rotation
```

This is weaker/noisier than ligand pose supervision and should usually remain an
auxiliary target.

### 7.5 Protein chi target

Conceptually:

```text
current_chi = chi angles in current/decoy protein state
holo_chi    = chi angles from holo side-chain state
target_chi  = wrapped angular residual
```

Risks:

- chi masks can be sparse
- side-chain labels may be noisy under apo/holo mismatch
- do not infer protein flexibility quality from loss alone

### 7.6 Target Construction Summary

| Target | Current source | Endpoint source | Validity check |
|---|---|---|---|
| FM translation | FM ligand current | holo ligand | finite coordinates |
| FM rotation | FM ligand frame | holo ligand frame | frame/alignment valid |
| FM torsion | FM ligand current torsions | holo ligand torsions | torsion mask valid |
| CoFlow translation | CoFlow online decoy | holo ligand | online decoy valid |
| CoFlow rotation | CoFlow online decoy | holo ligand | online decoy valid |
| CoFlow torsion | CoFlow online decoy torsions | holo ligand torsions | `current_geom`, mask valid |
| residue frame | current/decoy residue frame | holo/local endpoint | local frame valid |
| chi | current/decoy chi | holo chi | chi mask valid |

If any current source and target source are mismatched, the model is no longer
learning a valid flow field.

## 8. Loss Construction

Total loss is a weighted composition:

```text
L_total =
  L_main_FM_ligand_pose
  + L_main_torsion_aux
  + L_CoFlow_ligand
  + L_CoFlow_protein
  + L_mechanism_anchor
  + optional physical/interaction auxiliaries
```

Paper-level objective:

```text
L = lambda_tr       L_tr
  + lambda_rot      L_rot
  + lambda_tor      L_tor
  + lambda_amp      L_tor_amp
  + lambda_sign     L_tor_sign
  + lambda_cf_lig   L_cf_lig
  + lambda_cf_prot  L_cf_prot
  + lambda_mech     L_mech
  + lambda_phys     L_phys
```

where each term is masked by its valid target mask. In analysis and monitoring,
active windows are used because many masks are sparse.

## 8.0 Loss Summary Table

| Group | Terms | Purpose | Main risk |
|---|---|---|---|
| Main FM ligand | `L_tr`, `L_rot`, `L_tor` | primary docking field | torsion under-amplification |
| Torsion auxiliary | `L_tor_amp`, `L_tor_sign` | keep torsion alive and directional | too high can overfit noisy torsions |
| CoFlow ligand | `L_cf_lig_tr/rot/tor` | online decoy auxiliary | conflicts with FM if too strong |
| FM full protein | `L_fullres_res_tr/rot`, `L_fullres_chi` | all-residue receptor response | cold-start heads can stay tiny |
| CoFlow protein | `L_cf_res_tr/rot`, `L_cf_chi`, `L_cf_allres_chi` | current-state protein response | sparse/noisy labels |
| ColdBridge-CoFlow | current-state fusion diagnostics / schedule | path-guided online protein decoy | bad fusion would make targets inconsistent |
| Mechanism | `L_mech` | region/recognition support | should not dominate pose |
| Interaction/energy | optional physical/contact losses | physical plausibility | no-leak/noise risk |

### 8.1 Main FM ligand pose loss

Components:

```text
L_trans
L_rot
L_torsion
```

Weights:

```yaml
w_trans: 0.25
w_rot: 2.1
w_torsion: 1.0
```

Role:

- primary ligand docking velocity learning
- should remain the main teacher for ligand pose

Possible mathematical form:

```text
L_tr  = || v_tr_hat - u_tr ||_rho
L_rot = || v_rot_hat - u_rot ||_rho
L_tor = mask_tor * || v_tor_hat - u_tor ||_rho
```

where `||.||_rho` can be L1/L2/Huber depending on implementation/config.

### 8.2 Main torsion auxiliary losses

Components:

```text
L_torsion_amp
L_torsion_sign
```

Weights:

```yaml
w_torsion_amp: 0.50
w_torsion_sign: 0.20
```

Purpose:

- prevent small-but-low-loss torsion outputs
- push directionality
- address the old "torsion too small / torsion not moving" failure mode

Monitoring:

```text
torsion_target_abs
torsion_pred_abs
torsion_amp_ratio
torsion_sign_acc
cos_th
torsion_valid_n
```

Purpose in method language:

```text
Because angular velocity regression can be minimized by overly conservative
small predictions on sparse or conflicting torsion targets, we include amplitude
and sign auxiliaries that explicitly penalize under-rotation and wrong angular
direction on valid torsions.
```

### 8.3 CoFlow ligand losses

Components:

```text
L_coflow_lig_tr
L_coflow_lig_rot
L_coflow_lig_tor
L_coflow_lig_tor_amp
L_coflow_lig_tor_sign
L_coflow_lig_tor_underamp
```

Formal-training recommended override:

```bash
--w_coflow_lig_tr 0.05
--w_coflow_lig_rot 0.10
--w_coflow_lig_tor 0.20
--w_coflow_lig_tor_amp 0.20
--w_coflow_lig_tor_sign 0.05
--w_coflow_lig_tor_underamp 0.15
```

Reason:

- CoFlow target is now self-consistent under `current_geom`
- but it is still a different current-state teacher from FM
- low weight reduces destructive competition on shared `theta_dot`

State-consistent CoFlow torsion objective:

```text
u_tor^CF = wrap(phi_holo - phi_current(x_t^CF))
L_tor^CF = mask_tor^CF * || v_tor_hat(x_t^CF) - u_tor^CF ||_rho
```

The rejected legacy form was effectively:

```text
u_tor^legacy = sidecar_delta(seed, holo)
```

which did not necessarily correspond to `x_t^CF`.

### 8.4 CoFlow protein losses

Components:

```text
L_coflow_res_tr
L_coflow_res_rot
L_coflow_chi
```

Recommended formal weights:

```bash
--w_coflow_res_tr 0.05
--w_coflow_res_rot 0.05
--w_coflow_chi 0.05
```

Role:

- expose protein response signals
- encourage current-state protein adaptation
- should not dominate ligand docking early

### 8.4.1 Full-protein FM losses

Components:

```text
L_fullres_res_tr
L_fullres_res_rot
L_fullres_chi
```

Recommended cold-start weights:

```bash
--w_fullres_res_tr 0.01
--w_fullres_res_rot 0.01
--w_fullres_chi 0.01
```

Role:

- make protein flexibility available even without relying on CoFlow online decoy;
- provide whole-receptor frame/chi supervision from apo-to-holo paths.

Monitoring:

```text
fm_protein_path_active
fullres_res_tr_target_abs / fullres_res_tr_pred_abs
fullres_res_rot_target_abs / fullres_res_rot_pred_abs
fullres_chi_target_abs / fullres_chi_pred_abs
grad_norm_allres_chi_head
```

The expected early behavior is small predictions with nonzero gradients. Treat
"nonzero but under-amplified" as a training-progress issue; treat "targets
nonzero, weights/gradients permanently zero" as a wiring bug.

### 8.5 Mechanism anchor loss

Component:

```text
L_mechanism_anchor
```

Recommended:

```bash
--mechanism_anchor_loss_weight 0.02
```

Role:

- weak region/mechanism signal
- useful for recognition diagnostics
- not a substitute for pose loss

### 8.6 Interaction and energy auxiliaries

These can help but carry no-leak and noise risks.

Current formal route keeps them weak or off unless explicitly tested:

```yaml
w_inter_pair: 0.0
w_inter_dist: 0.0
w_energy_clash: 0.0
w_energy_chi_torque: 0.0
```

They should be introduced only when the main pose/torsion field is stable.

## 9. Full Training Stage Logic

```mermaid
flowchart TD
  S0["Stage 0 smoke"] --> S1["Stage 1 controlled subset FM + torsion alive"]
  S1 --> S1B["Stage 1b torsion-focused overfit"]
  S1B --> S2["Stage 2 CoFlow all-on lowweight"]
  S2 --> S3["Stage 3 full-DOF path + CB-CoFlow smoke"]
  S3 --> S4["Stage 4 full data formal"]
  S4 --> S5["Stage 5 ablations and long training"]
```

Why this order:

- first prove the chain runs
- then prove the model can overfit and move torsions
- then add CoFlow without breaking torsion
- then verify FM protein path, full-res/low-rank/all-res heads, and CB-CoFlow
  fusion in a short function smoke
- then scale to full data
- then perform ablations/long runs

## 10. Training Stability Interpretation

### Stable training is not just decreasing loss

Stable means:

```text
runtime healthy
full data consumed
main FM pose learns
torsion remains alive
CoFlow does not dominate
closed-loop trace improves or at least does not freeze
```

### Many zeros are not automatically abnormal

Sparse auxiliary masks create many zeros. Always check active-only metrics:

```text
torsion_active_timeseries.csv
coflow_active_timeseries.csv
rdkit_active_timeseries.csv
```

### Continual learning criterion

After continuing from a controlled subset to full data:

```text
full-data metrics should adapt/improve
controlled-subset anchor metrics should not catastrophically regress
torsion amplitude learned in Stage 1b should remain alive
```

## 11. Major Risks In This System

### Target-state mismatch

If target velocity is not computed from the same current state, the model learns
the wrong vector field. This already happened with old CoFlow sidecar torsion.

### Multi-teacher conflict

Even when targets are correct, FM and CoFlow may disagree because they are
different current states. This is not automatically a bug.

### Torsion collapse

The model can prefer small torsion velocities if losses/masks make that easy.
This is why amplitude/sign losses and active-window dashboards are required.

### Sparse auxiliary illusion

Zeros in logs can mean inactive masks rather than success or failure. Active
windows are necessary.

### Data repair noise

Recovered ligand samples increase data size but may introduce chemistry noise.
Use as explicit roots and compare against clean-only.

### Closed-loop mismatch

Teacher-forced velocity loss can improve while iterative inference remains poor.
Trace audits are required.

### Loss-weight coupling

All losses interact through shared representation and some shared heads. A stable
loss table does not mean each task is learning. In particular, the shared ligand
torsion output can be pulled by both main FM and CoFlow. Treat CoFlow ligand
torsion weight as a curriculum parameter, not a fixed truth.

### Schedule bias

The sampled state distribution defines what the flow learns. Too much refine
makes the model local-only; too much hard search can prevent fine torsion/chi
learning. This is why controlled-subset overfit, Stage 1b torsion focus, and full-data
formal training should be separated.

## 12. Link To Paper Method Docs

For final manuscript wording, use:

```text
PAPER_Core_Ideas_Claim_Boundaries.md
PAPER_Forward_Network_Architecture_Methods.md
```

This engineering file can inform the Methods section, but it should not duplicate
or override the final paper-facing text.
