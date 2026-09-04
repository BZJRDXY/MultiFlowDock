# CoFlowDock Forward Network Architecture and Methods

## Experimental Torsion StateFlow V3 Branch

The checkpoint-compatible V3 branch represents each ligand rotatable bond by
its current signed dihedral phase, an oriented four-atom frame, moving and
fixed bond-side fragment representations, local force/torque summaries, and
messages from a same-ligand torsion graph. It predicts a terminal circular
phase and converts the remaining wrapped displacement into a bounded angular
velocity with a small direct residual. The generated structure retains the
common `theta_dot` DOF interface.

This is method-target wording for the V3 experiment. Component probes do not by
themselves establish docking quality; performance claims require matched
closed-loop rollout evidence.

Document family: paper / method.

This document is the canonical paper-facing architecture note. Use it as the
single source for forward-network method wording.

It is written for one primary purpose:

1. Provide a paper-ready Methods-level description of the CoFlowDock forward architecture.

It may mention implementation-aligned module names when that prevents
overclaiming, but it should not track current checkpoints, commands, OOM state,
or unfinished training progress.

Document boundary:

```text
This file is a forward architecture / model-design document.
It should describe modules, information flow, output heads, and no-leak
boundaries.

It should not be the place where current formal-run loss weights, active
training schedules, OOM policy, or "currently enabled/disabled" training
choices are maintained. Those belong in:

03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md
coflowdock_training_guidance.md
05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md
08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md
```

The intended main-line system is:

```text
CoFlowDock v05 full-DOF / ColdBridge-CoFlow recognition

ligand translation / rotation / torsion
protein side-chain chi
protein residue-frame motion
K=4 low-rank/domain-like receptor motion
CoFlow current-state correction
ColdBridge apo-to-holo path prior
```

Important boundary:

```text
This document describes the neural forward architecture.
ColdBridge-CoFlow and reinforcement learning should be described as training /
recognition-path construction unless code explicitly places them inside the
inference-time forward module.
```

---

## 1. Corrected Claim Boundaries

The current model should be described as a state-aware, multi-DOF flexible docking network. It should not be described as an unrestricted molecular dynamics engine or a fully general all-atom protein conformational generator.

Recommended wording:

```text
CoFlowDock represents receptor flexibility through bounded residue-frame motion,
side-chain chi updates, and a low-rank/domain-like global receptor motion branch,
coupled with ligand rigid-body and torsional velocity fields.
```

Avoid these overclaims:

```text
full all-atom protein dynamics
unrestricted global backbone sampling
complete loop reconstruction from arbitrary apo structures
MD-level recognition dynamics
RL is already active in the forward pass
interaction labels are used as direct supervised ground truth by default
```

Use this more precise claim:

```text
The model supports global-to-local receptor flexibility: a coarse all-residue
residue-frame/low-rank branch captures global or domain-like motion, while
local atom/chi refinement concentrates high-resolution capacity near the
current ligand pose and pocket region.
```

---

## 2. Paper-Ready Method Overview

CoFlowDock formulates flexible blind docking as state-conditioned generation of a coupled ligand-receptor velocity field. At each recognition step, the model receives a current complex state

```text
x_t = { ligand pose and conformation, receptor residue-frame state,
        local flexible side-chain state, pocket/anchor context, time/noise t }
```

and predicts multi-degree-of-freedom updates

```text
Delta x_t = {
  ligand translation,
  ligand rotation,
  ligand rotatable-bond torsion,
  receptor residue-frame translation,
  receptor residue-frame rotation,
  receptor side-chain chi motion,
  low-rank/domain-like receptor motion
}
```

The same forward network is therefore not a single final-structure regressor. It is a state-aware velocity-field model: the predicted update depends on where the current ligand and receptor states are along the recognition process.

This framing matters for training. Flow-matching supervision teaches endpoint-directed motion from sampled states, while CoFlow current-state correction teaches the model to repair online complex states. To avoid the historical FM/CoFlow target mismatch, CoFlow ligand torsion and receptor residue-frame targets should remain current-state consistent:

```text
coflow_lig_tor_target_mode = current_geom
coflow_res_tr_target_mode  = current_geom
```

FM and CoFlow should still be treated as two different current-state teachers. They may disagree because they supervise different current states, not necessarily because either target is wrong. The training schedule and loss weights must manage this difference instead of forcing them to be identical.

---

## 3. Forward Architecture

### 3.1 State Inputs

The forward pass receives a packed complex graph containing ligand, receptor, optional atom-level receptor information, torsion topology, flexible residue/chi topology, pocket anchors, and time/noise embeddings.

The core conceptual inputs are:

| Input group | Meaning | Main use |
|---|---|---|
| Ligand atom graph | Current ligand atom coordinates, atom features, bonds | Ligand SE(3), torsion, ligand-receptor message passing |
| Rotatable-bond topology | Rotatable bond index/schema and torsion masks | Ligand torsion decoder |
| Receptor residue graph | Residue coordinates, residue features, residue graph/pseudo atoms | Receptor context and residue-frame motion |
| Receptor atom/local context | Local protein atom information near ligand/pocket | Fine local refinement and physicochemical context |
| Side-chain chi topology | Flexible chi definitions and masks | Protein side-chain chi head |
| Pocket anchors | Pocket/anchor nodes and anchor-residue relations | Pocket localization and belief context |
| Current state metadata | Time/noise, current pose, residual and routing context | State-conditioned update prediction |

This input design lets the model keep a broad receptor view while spending high-resolution capacity on the ligand-proximal flexible region.

### 3.1a Apo/Seed Static Interface Prior

Before current-state message passing, a route-free Static Trunk processes only
the apo receptor and seed-ligand internal graph. Shared-weight intra recycling
produces ligand/residue singles, followed by a full ligand-atom x residue
distogram. Distogram proximity yields coarse residue/anchor pocket belief and a
label-free sparse interface; sparse Cross recycling then refines `Z_lr` inside
that interface. Holo coordinates are used only to supervise the distogram and
anchor route, never to construct forward edges.

A lightweight zero-last adapter maps static singles, full-distogram features,
and optional sparse `Z_lr` into the dynamic channel widths. These scalar
conditions are injected repeatedly into the state-aware field, and the Strict
Decoder consumes the same pair semantics when predicting velocities. The
static path does not produce force/torque bases or direct DOF updates; all
current-state geometry and vector-valued action prediction remain dynamic.

### 3.2 Ligand Graph Encoder

The ligand branch encodes atoms and bonds under the current ligand coordinates. It provides:

```text
atom embeddings
bond/torsion context
rotatable-bond local context
ligand-side inputs to cross-complex message passing
```

This branch supports both rigid-body ligand motion and internal torsion motion. The ligand is therefore not treated as a rigid object.

### 3.3 Receptor Residue Encoder

The receptor branch encodes residue-level structure, usually through CA/pseudo-atom geometry and residue features. It provides:

```text
global receptor context
residue-frame features
pocket-proximal residue features
inputs for low-rank/domain-like receptor motion
```

This branch is the main carrier of global receptor information. High-resolution atom-level modeling is not applied uniformly to every atom in the protein; instead, it is concentrated in local flexible regions selected around the current pose/pocket.

### 3.4 Pocket Anchor Encoder

The anchor branch represents pocket-level hypotheses and anchor-residue context. It should be understood as an architectural mechanism for organizing pocket belief and receptor context, not as a separate external pocket finder that replaces the docking model.

It provides:

```text
pocket anchor embeddings
anchor-residue message passing
pocket/opening/gate/key-residue belief signals
pooled pocket context for downstream motion heads
```

Claim boundary:

```text
The anchor branch provides belief-guided pocket context. It should not be
overstated as a fully independent ground-truth pocket oracle.
```

### 3.5 Heterogeneous SE(3) Ligand-Receptor-Anchor Field

The central field performs heterogeneous message passing over ligand atoms, receptor residues, and pocket anchors. It combines same-type and cross-type interactions:

```text
ligand-ligand
residue-residue
anchor-anchor
ligand-residue
anchor-residue
anchor-ligand or anchor-guided ligand context
```

This is the main integration point for current ligand pose, receptor structure, and pocket belief. In paper text, this can be described as a heterogeneous equivariant or SE(3)-aware field, but avoid implying exact mathematical equivariance unless the corresponding implementation proves it for every branch.

Safer wording:

```text
an SE(3)-aware heterogeneous ligand-receptor-anchor field
```

Use stricter wording only if verified:

```text
an SE(3)-equivariant field
```

### 3.6 Global-to-Local Residual And State-Conditioned Routing

The strict decoder writes invariant pooled global context back into ligand,
residue, and anchor scalar tokens through a global-to-local residual. Together
with `p_anchor` / `p_res` belief-weighted routing, this makes the shared complex
representation conditional on current geometry, time/noise, and broad pocket
context without using a learned multiplicative gate on raw protein DOF outputs.

The same ligand-receptor pair can require different updates depending on the
current state:

```text
far from pocket       -> larger search / global correction
near pocket           -> local refinement and clash/contact repair
wrong torsion state   -> torsion correction
wrong receptor state  -> frame/chi/domain-like receptor correction
```

The routing mechanism has two levels:

```text
global belief-guided routing:
  anchor/residue belief controls context pooling, message weights, and bounded
  broad pocket hypotheses

current candidate interface:
  the current ligand pose selects a bounded local protein neighborhood for
  atom-level refinement
```

This is dynamic state conditioning, not a claim that the present model has a
learned high-level search/refine planner or an RL controller.

### 3.7 Current-Pose Local Flexible Refinement

The local refinement path selects ligand-proximal residues, protein atoms,
flexible chi tokens, and candidate interaction pairs around the current ligand
pose. It is therefore a **current candidate interface**, not a ground-truth
binding interface. During blind search it can be wrong and is recomputed after
each state transition.

It is responsible for high-resolution local modeling:

```text
side-chain chi context
local protein atom context
candidate ligand-protein pair context
clash/contact-sensitive refinement
local physicochemical features
```

This resolves an important architectural balance:

```text
Global receptor motion is represented coarsely at residue/low-rank level.
Local pocket response is represented more richly at atom/chi/inter-pair level.
```

This is a good paper claim because it matches the training-cost constraint: the model does not attempt dense all-atom global receptor dynamics at every step.

### 3.8 Local Interaction, Physicochemical, and Clash-Aware Path

The forward design also contains a local interaction/physicochemical path that should be described explicitly. This path is not a full molecular mechanics engine, but it exposes local contact, clash, and interaction-geometry context to the state-aware representation and to downstream supervision/reward hooks.

In the local flexible branch, candidate ligand-protein pairs are built around the current pose. The branch predicts:

```text
interaction pair type logits
candidate pair distance
candidate pair geometry: distance / angle / second angle / offset
interaction-instance geometry when matched in the loss
local physicochemical context
local force-like vector
pair response gate
```

The important no-leak boundary is:

```text
Forward predicts geometry for online candidate pairs.
Ground-truth PLIP/interaction sidecar labels are matched only inside the loss.
They are not passed into the forward representation by default.
```

The candidate-pair outputs are a shared multi-task interaction/geometry
projection. Their sidecar-supervised losses act as training-time
target-contact-recovery guidance by shaping the shared representation. The
predicted `inter_pair_*` fields are not a direct same-forward force or
coordinate-update controller; local atom/e3nn context is the interface signal
that directly enters the DOF heads.

The local physicochemical context and local force-like vector are fused back into the pose/torsion pathway. In the current implementation, they can contribute to:

```text
local pose context
translation basis
rotation / torque basis
torsion features
local flexible chi response
```

The training system can attach an energy/clash alignment objective to this forward design. Architecturally, this is a physical-consistency hook rather than a separate inference-time energy minimizer. It uses energy sidecar fields and current ligand coordinates to compute simplified repulsion, electrostatic, attraction, directional, and clash-related quantities. The negative energy gradient can be converted into translation, rotation, and torsion alignment directions:

```text
E_rep / E_elec / E_attr / E_dir / E_total
energy force on ligand atoms
translation alignment direction
rotation torque alignment direction
torsion pseudo-torque alignment direction
optional chi torque loss
```

This path is still important for the paper because it supports the central recognition-process argument: the model is designed not only to reduce endpoint coordinate error, but also to expose contact formation, clash relief, and local physicochemical consistency signals that can be strengthened in refinement or RL post-training stages.

### 3.9 Shared State-Aware Complex Representation

The shared representation fuses:

```text
global receptor context
ligand graph context
pocket anchor context
current-pose local refinement context
local interaction / physicochemical context
local force-like context
time/noise/state conditioning
```

All output heads read from this shared representation. This is the core of the model's multi-task coupling: ligand motion, receptor motion, and local flexibility are predicted from a common recognition-state representation rather than from isolated heads.

---

## 4. Multi-DOF Output Heads

### 4.1 Ligand Rigid-Body Head

Outputs:

```text
v_trans : ligand translation velocity
omega   : ligand rotational velocity
```

Meaning:

```text
where the ligand should move and how it should rotate from the current state
```

### 4.2 Ligand Torsion Head

Outputs:

```text
theta_dot : per-rotatable-bond torsion velocity
```

This branch is central to fixing the earlier “torsion too weak / torsion does not move” problem. Training and diagnostics should track:

```text
torsion_target_abs
torsion_pred_abs
torsion_amp_ratio
torsion_sign_acc
cos_th
rel_th_err
valid torsion count
RDKit/canonical schema matching
```

### 4.3 Protein Side-Chain Chi Head

Outputs:

```text
chi_dot or chi residual/update for flexible side-chain chi tokens
```

This branch models side-chain flexibility, especially in ligand-proximal and pocket/gate residues. It should be monitored with:

```text
n_active_chi
chi target nonzero fraction
chi prediction magnitude
chi loss
chi gradients
chi gate values
```

If chi targets are structurally present but valid masks are zero, that is a data/sidecar/schema issue rather than evidence that the model cannot learn chi.

### 4.4 Receptor Residue-Frame Motion Head

Outputs:

```text
per-residue translation update
per-residue rotation update
```

Meaning:

```text
bounded local/global receptor frame correction from the current receptor state
```

This branch should not be described as arbitrary all-atom backbone dynamics. It is a residue-frame motion field. It can support broad receptor deformation when trained with meaningful all-residue targets, but the output parameterization remains residue-frame based.

### 4.5 Low-Rank / Domain-Like Receptor Motion Head

Outputs:

```text
K low-rank/domain-like receptor motion modes
mode coefficients or composed residue-frame update
```

Current design target:

```text
K = 4
```

Purpose:

```text
Capture coarse, correlated, global receptor motion without paying the cost of
dense all-atom global modeling.
```

Safe claim:

```text
domain-like or low-rank receptor motion
```

Avoid claiming:

```text
explicit physical domain decomposition
true normal-mode dynamics
complete hinge-motion simulator
```

unless those are implemented and validated directly.

### 4.6 Interaction and Local Physicochemical Outputs

The local flexible branch exposes interaction and physicochemical outputs:

```text
inter_pair_logits
inter_pair_dist_pred
inter_pair_geom_dist_pred
inter_pair_geom_angle_pred
inter_pair_geom_angle2_pred
inter_pair_geom_offset_pred
local_physchem_ctx
local_force_vec
pair_response_gate
```

These outputs support contact-aware local refinement and optional interaction supervision. The interaction labels come from sidecars such as PLIP-derived interaction pairs, but the default no-leak policy keeps label interaction fields out of the forward pass:

```text
strip_interaction_from_forward = 1
allow_label_interaction_forward = 0
```

Thus, this forward-design document may safely claim:

```text
The model contains contact-aware auxiliary heads and local physicochemical
context pathways.
```

Do not overstate this as:

```text
The forward network is itself a full learned physical energy function.
```

### 4.7 Mechanism / Anchor Scores

The mechanism-anchor head predicts residue-level mechanism scores:

```text
anchor_entry_score
pocket_open_score
entry_accessibility_score
tunnel_required_score
bottleneck_score
key_residue_score
mutation_sensitive_score
```

These scores are lightweight descriptors for pocket opening, entrance/gate behavior, key residues, and mutation-sensitive regions. They are useful for conditioning, diagnostics, and future recognition-control policies, but they should not be overstated as ground-truth causal mechanism discovery.

### 4.8 Auxiliary Outputs and Monitors

Auxiliary outputs may include:

```text
candidate interaction pair scores
anchor/mechanism belief scores
geometry monitors
state gates
branch diagnostics
energy/clash monitors
```

These outputs are useful for monitoring, regularization hooks, refinement, or later RL/post-training design. They are part of the forward architecture as auxiliary heads/context streams, but the training policy for their losses is maintained in the training/loss documents.

---

## 5. Training-Side Concepts That Should Not Be Confused With Forward Modules

### 5.1 Flow Matching

Flow matching provides the base endpoint-directed velocity supervision. It teaches the network how to move from sampled states toward holo-like target states across ligand and protein DOFs.

In the current full-DOF line, FM should cover:

```text
ligand translation
ligand rotation
ligand torsion
protein residue-frame motion
protein chi / local flexible motion when valid targets exist
low-rank/domain-like receptor motion when enabled
```

### 5.2 CoFlow Current-State Correction

CoFlow provides online current-state correction. Its role is not merely to add another loss; it teaches the model to repair states that resemble those generated during the recognition process.

Historical issue:

```text
Old CoFlow sidecar ligand torsion target was not self-consistent with the
actual online coflow_decoy.lig_pos_t.
```

Required fix:

```text
coflow_lig_tor_target_mode = current_geom
coflow_res_tr_target_mode  = current_geom
```

Even after this fix, FM and CoFlow may disagree because they supervise different current states. This is a training-schedule and loss-balancing issue, not automatically a sign bug.

### 5.3 ColdBridge-CoFlow Recognition

ColdBridge provides an apo-to-holo structural path prior. CoFlow provides online current-state correction. The fused idea is:

```text
Use ColdBridge to structure protein/complex path states, then use CoFlow to
teach the model how to correct the current protein-ligand state along that path.
```

For paper clarity:

```text
ColdBridge-CoFlow is best described in the training/path construction section,
not as a pure forward encoder block, unless the current implementation directly
feeds ColdBridge states into inference-time forward execution.
```

### 5.4 RL Post-Training

Current positioning:

```text
RL is a planned post-training recognition-controller direction.
```

It may later optimize:

```text
interaction formation
clash relief
path smoothness
recognition progress
pose plausibility
```

But unless active code exists, do not say the current forward model already uses RL.

### 5.5 Interaction and Energy/Clash Training Hooks

The forward architecture exposes hooks that training can use for physical-consistency objectives:

```text
candidate-pair interaction logits and geometry
hard-negative candidate pairs near the current pose
local physicochemical context
local force-like vector
energy/clash gradient alignment directions
optional chi torque signal
```

This forward document should only describe those hooks and their intended semantics. Whether their losses are active, weak, staged, or disabled in a particular run is a training-policy detail maintained in `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md` and `coflowdock_training_guidance.md`.

Paper-safe phrasing:

```text
CoFlowDock includes contact-aware auxiliary heads and optional energy/clash
alignment losses, which expose interaction formation and collision-relief
signals for refinement and post-training.
```

Do not phrase the forward architecture as:

```text
CoFlowDock is primarily trained by a full physical energy function.
```

---

## 6. Loss and Diagnostic Alignment

A stable training interpretation must separate:

```text
base FM learning
CoFlow current-state correction
ColdBridge path prior
full-res receptor DOF learning
local chi refinement
interaction/contact auxiliary learning
energy/clash auxiliary regularization
ligand torsion vitality
runtime/OOM/sample exclusion
```

Do not judge training by total loss alone. Track each branch:

| Branch | Important diagnostics |
|---|---|
| Ligand translation | `loss_t`, `cos_t`, `rel_t_err` |
| Ligand rotation | `loss_r`, `cos_r`, `rel_r_err` |
| Ligand torsion | `loss_th`, `cos_th`, `rel_th_err`, `torsion_amp_ratio`, `torsion_sign_acc`, `torsion_pred_abs` |
| RDKit/canonical torsion | `rdkit_valid_frac`, `schema_matched_torsion_n`, fallback/unmatched counts |
| CoFlow torsion | current-geom target/pred abs, sidecar/current mismatch diagnostics |
| Receptor residue-frame | res tr/rot target abs, pred abs, under-amplitude fraction, signed response coefficients, gradients |
| Chi | active chi count, target nonzero, pred nonzero, loss, gradients |
| Low-rank receptor motion | mode magnitudes, reconstruction target/pred, gradients |
| Local refinement | local atom/residue counts, candidate pairs, interaction pair coverage |
| Interaction auxiliary | `inter_pair`, `inter_dist`, geometry losses, `n_inter_pairs`, `n_candidate_pairs`, hard negatives, interaction coverage |
| Energy/clash auxiliary | `E_clash`, `E_rep`, `E_elec`, `E_attr`, `E_total`, `le`, `le_align`, `le_chi_torque`, energy gates, chi torque stats |
| Stability | OOM skips, bad sample IDs, memory peaks, checkpoint continuity |

Expected full-DOF training risk:

```text
Ligand torsion and protein flexibility are higher-frequency signals than
global pose. They often learn more slowly and need explicit monitoring,
nonzero targets, stable masks, and staged or smoothly scheduled weights.
```

---

## 7. Recommended Figure D Caption

Suggested caption for the supplied architecture figure:

```text
Figure D. State-aware multi-DOF forward architecture of CoFlowDock.
At each recognition step, the model receives the current ligand-receptor
complex state, including ligand coordinates and torsion topology, receptor
residue-frame state, local flexible side-chain context, pocket-anchor belief,
and time/noise embeddings. Ligand, receptor, and pocket-anchor encoders are
integrated by an SE(3)-aware heterogeneous ligand-receptor-anchor field. A
belief-guided global-to-local scalar residual and current-pose local refinement
module fuse broad receptor context with pocket-proximal atom/chi/interaction
context. The shared
state-aware representation drives multi-DOF output heads for ligand rigid-body
motion, ligand torsion, side-chain chi motion, residue-frame receptor motion,
and low-rank/domain-like receptor motion. The predicted update advances the
complex from x_t to x_{t+1}, enabling iterative recognition-state refinement.
```

Optional caption addendum for training-side figure or supplementary note:

```text
During training, ColdBridge-CoFlow constructs structured current states along
apo-to-holo recognition paths, and current-geometry targets are used for CoFlow
ligand torsion and receptor-frame correction to avoid target-state mismatch.
```

Do not put the addendum inside a pure forward-only caption unless the figure explicitly includes the training-side path constructor.

---

## 8. Assessment of the Supplied Figure

Overall, the figure is strong and close to usable as a main architecture figure. It successfully communicates the most important modules:

```text
current complex state x_t
ligand graph encoder
receptor residue encoder
pocket anchor encoder
heterogeneous ligand-receptor-anchor field
belief-guided pocket context
gated current-state conditioning
current-pose local flexible refinement
shared state-aware representation
multi-DOF output heads
iterative update x_t -> x_{t+1}
```

It also reflects the core innovation well:

```text
CoFlowDock is not just a final pose regressor. It predicts state-conditioned
multi-DOF updates for ligand and receptor degrees of freedom during an
iterative recognition process.
```

### What the figure does well

- The color coding is clear: ligand blue, receptor green, anchors purple, state/update orange.
- The top-to-bottom flow from current state to update is easy to follow.
- The ligand, receptor, and anchor branches are visually separated before fusion.
- The central heterogeneous field makes the ligand-receptor-anchor coupling explicit.
- The local flexible refinement block correctly emphasizes current-pose local context.
- The output heads clearly show ligand translation/rotation, ligand torsion, chi, residue-frame, and low-rank receptor motion.
- The feedback arrow to the next state correctly communicates iterative use.

### Main issues to fix before paper use

1. **ColdBridge-CoFlow is not shown.**  
   This is acceptable for a forward-only figure, but the paper’s innovation story also includes ColdBridge-CoFlow recognition. Add a small training-side inset or prepare a second training/path figure. Do not force RL/ColdBridge into this forward diagram unless clearly labeled as training-side state construction.

2. **The anchor branch may look like an external pocket oracle.**  
   Rename or annotate it as:

   ```text
   Pocket-anchor / belief context branch
   ```

   rather than implying it independently solves pocket finding.

3. **“Belief-guided pocket context” should be phrased carefully.**  
   It should mean pooled anchor/residue belief context, not a guaranteed physical pocket surface.

4. **The receptor motion head should clarify global coarse vs local fine.**  
   Add wording like:

   ```text
   coarse all-residue frame + low-rank motion
   local atom/chi refinement near current pose
   ```

   This avoids overclaiming full all-atom global receptor dynamics.

5. **The figure should not imply RL is active in the forward pass.**  
   If RL is discussed in the paper, use a separate post-training/controller figure.

6. **Some labels are dense for a main-text figure.**  
   For the final manuscript, reduce small text inside boxes and move details to the caption or supplementary figure.

### Recommended figure edits

Minimal edits:

```text
2c Pocket anchor encoder
  -> Pocket-anchor belief encoder

3b Belief-guided pocket context
  -> Anchor-pooled pocket context

7a Ligand SE(3) motion head
  -> Ligand rigid-body SE(3) head

7d Receptor motion heads
  add: coarse all-residue + low-rank; local refinement handled in module 5
```

Optional training-side inset:

```text
Training state construction:
ColdBridge apo->holo path prior + CoFlow online decoy
-> current-state-consistent targets
```

Place this inset outside the forward loop with a dashed arrow into `Current complex state x_t`. Label it explicitly as training-side or path-construction-side.

---

## 9. Cleaned Main-Text Methods Draft

### State-Aware Multi-DOF Velocity Field

CoFlowDock models flexible blind docking as a state-conditioned multi-degree-of-freedom velocity-field prediction problem. Given a current protein-ligand complex state \(x_t\), the network predicts an update \(\Delta x_t\) that jointly advances ligand rigid-body pose, ligand internal torsions, receptor side-chain conformations, and receptor residue-frame motion. This formulation allows the model to condition its prediction on the current recognition state rather than only regressing a final holo complex.

### Ligand-Receptor-Anchor Representation

The model represents the complex as a heterogeneous graph containing ligand atoms, receptor residues, and pocket-anchor nodes. Ligand atoms encode current coordinates, chemical features, and rotatable-bond topology. Receptor residues encode residue identity, geometry, and residue-frame context, while local protein atom and side-chain chi tokens provide high-resolution pocket-proximal information. Pocket anchors summarize candidate binding-region context and provide belief-guided receptor-ligand coupling.

### Heterogeneous State-Aware Field

Ligand, receptor, and anchor embeddings are integrated by an SE(3)-aware heterogeneous field with same-type and cross-type message passing. This field propagates ligand-ligand, residue-residue, anchor-anchor, ligand-receptor, and anchor-receptor context. Belief-guided routing and a global-to-local scalar residual condition the representation on time/noise and current geometry, enabling different update behavior for search, approach, and local refinement states without multiplying raw DOF outputs by learned gates.

### Global-to-Local Receptor Flexibility

Receptor flexibility is represented at complementary resolutions. A residue-frame branch predicts bounded all-residue receptor-frame translations and rotations, and a low-rank/domain-like branch captures correlated global receptor motion using a small number of motion modes. In parallel, a current-pose local refinement branch selects ligand-proximal residues, protein atoms, side-chain chi tokens, and candidate ligand-protein pairs to model high-resolution local induced-fit responses. This design balances global receptor adaptability with tractable training and memory cost.

### Multi-DOF Output Heads

The shared state-aware complex representation drives several output heads: ligand rigid-body translation and rotation, ligand rotatable-bond torsion velocity, receptor side-chain chi velocity, receptor residue-frame motion, and low-rank/domain-like receptor motion. These outputs are combined into a multi-DOF update that advances the complex from \(x_t\) to \(x_{t+1}\).

### Training Consistency

The training system combines flow-matching supervision with CoFlow current-state correction. Flow matching supplies endpoint-directed velocity targets, while CoFlow exposes the model to online recognition states and teaches current-state repair. To avoid target-state mismatch, CoFlow ligand torsion and receptor-frame targets are computed from the actual current geometry rather than reused from stale sidecar deltas. ColdBridge-CoFlow training further uses apo-to-holo path priors to structure recognition states while maintaining current-state-consistent supervision.

---

## 10. Suggested Short Abstract-Compatible Method Statement

```text
CoFlowDock is a state-aware flexible blind docking network that predicts a
coupled multi-DOF velocity field over ligand and receptor degrees of freedom.
The model integrates ligand atoms, receptor residues, and pocket-anchor belief
nodes in a heterogeneous SE(3)-aware field, then decodes ligand rigid-body
motion, ligand torsions, receptor side-chain chi motion, residue-frame receptor
updates, and low-rank/domain-like receptor motion from a shared current-state
representation. A global-to-local design allocates coarse capacity to all-
residue receptor motion and high-resolution atom/chi capacity to the current
ligand-proximal pocket region. During training, flow matching provides base
endpoint-directed supervision, while ColdBridge-CoFlow constructs structured
current states and current-geometry correction targets to improve recognition-
path consistency.
```

Interaction and physical-consistency addendum:

```text
The local refinement branch further predicts candidate ligand-protein
interaction scores and geometry, and exposes local physicochemical and
force-like context to the pose and torsion heads. Optional energy/clash
regularizers convert simplified local physical energies into translation,
rotation, torsion, and chi-torque alignment signals, allowing contact formation
and collision relief to be strengthened during refinement or post-training
without leaking interaction labels into the forward pass.
```

---

## 11. Final Recommended Organization for the Paper

Use this ordering in the paper:

1. Problem formulation: state-aware flexible blind docking.
2. Complex representation: ligand, receptor, pocket anchors, current state.
3. Heterogeneous ligand-receptor-anchor field.
4. Global-to-local receptor flexibility.
5. Multi-DOF output heads.
6. Training objectives: FM, CoFlow current-state correction, ColdBridge path prior.
7. Diagnostics/stability: torsion vitality, protein flexibility, current_geom consistency.
8. RL post-training: separate section only if/when implemented or clearly proposed.

This ordering is better than starting with code modules because it maps directly to a Methods section and avoids mixing forward architecture, training targets, diagnostics, and future RL into one undifferentiated description.
