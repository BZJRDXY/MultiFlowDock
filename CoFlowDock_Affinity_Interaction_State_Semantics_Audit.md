# CoFlowDock Affinity / Interaction State-Semantics Audit

Last updated: 2026-06-22

Document family: project / engineering-state design note.

This document records the current project decision about state-conditioned
updates, interaction supervision, confidence scoring, affinity prediction, and
later reward/RL use. It is intentionally code-facing and training-facing. Paper
documents may reuse the method boundary, but active checkpoints, commands, and
unfinished status should stay in project docs.

## 0. Core Principle

CoFlowDock must separate two different questions:

```text
intermediate state x_t:
  how should the complex move or recover?

final / near-bound candidate complex:
  how good is this generated structure, and how strong is the likely binding?
```

The short rule is:

```text
intermediate states learn how to become better;
terminal candidates are scored for how good and how strong they are.
```

Therefore, experimental affinity should not be used as a strong label for every
sampled flow-matching or CoFlow intermediate state. It should be treated as a
terminal or near-bound, structure-conditioned property.

## 1. Current Code-Grounded Status

### 1.1 Current Stage

The active training phase remains:

```text
Stage A3 gate-free protein-amplitude stabilization
FM/full-DOF generator training + weak interaction geometry losses
CoFlow online decoy / CoFlow losses / ColdBridge bridge intentionally off
CoLDDT, affinity training, and RL not active unless logs prove otherwise
```

Do not change this baseline from the affinity/interaction semantics audit
alone. This document is a future-stage guardrail.

### 1.2 Affinity Implementation Status

The old in-flow optional affinity module has been removed from the generator:

```text
deleted: multiflowdock/models/affinity_head.py
removed: SE3TorsionField AffinityInterfaceHead instantiation/readout
removed: affinity_score / affinity_type trainer losses
removed: affinity_head optimizer group and grad-norm metrics
preserved: multiflowdock/data/cache_dataset.py online label parsing
preserved: multiflowdock/data/collate.py affinity label fields
removed: obsolete generator CLI/YAML affinity fields
```

Current facts:

```text
enable_affinity_labels default: 0
labels are online PDB-ID matches, not sidecars
labels are not passed into model.forward
```

Replacement code surface as of 2026-06-28:

```text
terminal value scorer: multiflowdock/models/terminal_affinity_scorer.py
training script: scripts/train_terminal_affinity_scorer.py
config: configs/train_terminal_affinity_value_pdbbind_v1.yaml
parameter target: under 30M trainable scorer parameters
context: frozen Static Trunk output + terminal / near-bound candidate geometry
structure chemistry: interface-local ligand-residue edges, protein atom/site
                     top-K attention, local equivariant atom-site direction
                     evidence converted to invariant embeddings, ligand
                     chemistry, ligand conformational deformation proxy,
                     spatial-chemical pair fusion
Static Trunk use: z_lr pair priors, route-weighted residue single readout,
                  contact/distance/NCI/uncertainty pair semantics, and
                  chi/resframe relevance priors
outputs: p_affinity, affinity_sigma, affinity_type_logits
type classes: Kd/Ki-like vs IC50-like
inactive: Binding Likelihood / bind-vs-nonbind future ~10M module
```

Implementation safeguards: the terminal scorer defaults to `dedup_pdb=1`,
initializes the raw pAffinity value-head bias from matched labels when
cold-started, warms up NLL/sigma off for the first epoch, and uses
repaired/new ColdBridge sidecars that carry same-order `cold_protein_atom_feat`
plus cold side-chain/backbone flags for holo-aligned cold atom coordinates.
`trust_cold_prot_atom_feature_order=1` is now only a legacy fallback for
reusing `protein_atom_static.pt` by index when cold self features are absent.
Training metrics include feature coverage and coordinate sanity keys such as
`protein_atom_feat_used`, `protein_atom_feat_valid_frac`,
`protein_atom_feat_source_cold_frac`, `sidechain_flag_used`,
`backbone_flag_used`, `ligand_chem_used`, `ligand_deformation_used`,
`torsion_quad_used`, `atom_site_valid_frac`, `atom_min_dist_*`, and
`res_edge_*`. A train/validation split was intentionally not added in this
branch.

This scorer is intentionally outside the generator. It does not add an
`affinity_head` back to `SE3TorsionField`, does not change generator
checkpoint loadability, and should not be enabled in full-DOF locator/refiner
commands.

The removed module was useful as a design probe, but its dense current-state
loss path had no terminal
or near-bound gate. If enabled with nonzero loss during ordinary one-step
training, the same experimental label can supervise arbitrary current states
for the same protein-ligand pair.

### 1.3 Interaction Implementation

The strict decoder exposes candidate-pair interaction outputs:

```text
inter_pair_logits
inter_pair_dist_pred
inter_pair_geom_dist_pred
inter_pair_geom_angle_pred
inter_pair_geom_angle2_pred
inter_pair_geom_offset_pred
```

The direct `inter_inst_*` public fields are compatibility outputs in the strict
decoder. Instance labels from sidecars can still supervise matched candidate
pairs in the trainer. Current no-leak settings are:

```text
strip_interaction_from_forward = 1
allow_label_interaction_forward = 0
```

This is acceptable only if the sidecar-driven interaction losses are described
as target-contact recovery / local-interface guidance, not as factual current
interaction labels for every noisy state.

### 1.4 Energy / Clash Implementation

Energy and clash sidecars are available, but active loss weights are currently
zero in the main Stage A policy:

```text
w_energy_clash = 0.0
w_energy_chi_torque = 0.0
```

Current `E_rep` / `E_clash` should be treated as soft near-contact repulsion or
diagnostics, not as binding free energy and not as proof that a generated
candidate is good.

## 2. What The Related Papers Support

### DynamicBind

DynamicBind combines current-conformation updates with scalar confidence and
affinity outputs. The important lesson for CoFlowDock is not to copy its head
placement blindly, but to preserve the distinction between:

```text
current conformation -> update readouts
multiple predicted outputs -> cLDDT-based selection / weighting
```

Its cLDDT module is used to select high-quality complex structures among
multiple generated outputs, and affinity estimates are interpreted through this
confidence/ranking layer.

### Boltz-2

Boltz-2 makes the separation even clearer:

```text
structure training
confidence training
affinity training
```

Its affinity module operates on structural predictions and interface
representations, and affinity training occurs after structure/confidence
training with trunk gradients detached. This strongly supports treating
CoFlowDock affinity as a final-candidate scorer rather than a dense
intermediate-state flow loss.

## 3. Output Semantics Table

| Output / label family | Valid on arbitrary x_t? | Proper target source | Correct role |
|---|---:|---|---|
| Multi-DOF velocity/update | Yes | current-state to holo/endpoint velocity | Move current state toward target |
| CoFlow correction | Yes, if target uses its own current state | current_geom target from CoFlow state | Auxiliary state-consistent correction |
| State quality / CoLDDT | Yes | current/final state quality versus reference | Judge reliability of generated state |
| Current interaction | Yes | online geometry from current state | What contact/clash exists now |
| Target interaction recovery | Yes, weakly | holo interaction sidecar matched to candidates | Which native-compatible contacts to restore |
| Energy/clash diagnostics | Yes, cautiously | current geometry proxy | Detect or weakly discourage bad states |
| Experimental affinity | No, not for all x_t | assay label for bound complex | Terminal/near-bound candidate score |

The dangerous pattern is:

```text
for every sampled x_t:
  old/unsafe affinity_head(x_t) = experimental pAffinity
  interaction_head(x_t) = holo interaction map, interpreted as current truth
```

This encourages identity memorization and label confusion.

## 4. Major Risks If The Boundary Is Ignored

### 4.1 Affinity Collapse To Identity Prior

If the same assay label supervises all intermediate states for the same pair,
the easiest solution is:

```text
protein identity + ligand chemistry -> fixed affinity
```

Then multiple generated poses for the same input may receive nearly identical
affinity values, even when one pose is clashing and another is plausible.

### 4.2 Wrong Pose Receives Correct Affinity

Experimental affinity corresponds to a bound-state ensemble or at least a
reasonable final complex. It does not mean a random current `x_t`, an
early-search pose, or a clashing pose has that affinity.

### 4.3 Interaction Label Confusion

Holo PLIP/contact labels can be useful, but only as recovery targets. They do
not mean that a current, noisy pose already contains those contacts.

### 4.4 Energy Escape Failure

If a repulsion/clash proxy is too strong, the model may reduce clash by moving
the ligand out of the pocket rather than improving the binding geometry.

### 4.5 Rollout Distribution Shift

Teacher-forced `x_t` samples and model-generated final candidates are not the
same distribution. Confidence, affinity, and reward heads must eventually see
frozen-generator rollout candidates.

## 5. Engineering Decisions

### Decision A: Do Not Enable Affinity Loss In Stage A

Stage A and A3 remain generator-stabilization phases. Keep affinity labels out
of generator forward/training:

```text
enable_affinity_labels = 0 unless coverage audit only
```

The old affinity loss knobs no longer exist. The terminal value scorer is
trained by its own script/config and should not be
mixed into Stage A or locator/refiner generator commands.

### Decision B: Affinity Requires Terminal / Near-Bound Gating

Before any affinity loss becomes active, introduce an explicit supervision mode:

```text
affinity_supervision_mode:
  off
  terminal_only
  near_bound
  generated_final
```

The gate must be tied to the project's actual time convention. Do not hard-code
that high or low `t` is near-bound without checking the current sampler.

### Decision C: Affinity Should Stop Gradients First

First affinity stages should use a frozen or stop-gradient generator context:

```text
new scorer reads frozen or stop-gradient generator/candidate context
```

Only after confidence/ranking and terminal affinity are validated should joint
generator fine-tuning be considered.

### Decision D: Affinity Value Is A Terminal Scorer, Not A Generator Loss

The first replacement scorer may be trained separately on terminal / near-bound
candidate geometry with a frozen Static Trunk context. Generated-candidate
confidence / CoLDDT remains a later validation target before making strong
ranking or virtual-screening claims.

### Decision E: Interaction Must Be Named By Semantics

Current code can continue using sidecar-matched candidate-pair losses, but
project and paper wording must call this:

```text
target interaction recovery
native-compatible contact restoration
local interaction guidance
```

It must not be described as a factual current-state interaction map unless the
label is computed from current geometry.

### Decision F: Energy/Clash Remains A Diagnostic Or Weak Refinement Signal

Energy/clash should first enter as:

```text
detached diagnostics
candidate confidence feature
low-noise local-refinement smoke
reward component
```

Do not use it as the main broad supervised objective.

### Decision G: Keep Dynamic Recognition Loops Layered

The implemented generator already contains an inner state loop:

```text
x_t -> p_anchor/p_res routing + current candidate interface
    -> multi-DOF update -> x_(t+1) -> recompute context
```

This is dynamic state-conditioned generation, not yet a learned high-level
search/refine controller. A future Route-Interface Coordinator should first
operate on inference-safe observables such as belief entropy, top-k mass,
candidate density, local atom activity, update norms, time/noise, and geometry
proxies. Its preferred actions are bounded anchor exploration, global/local
context mixture, candidate/refinement budget, and stop/continue eligibility.

It should not use holo labels as forward inputs, experimental affinity as an
intermediate-state control target, or a learned multiplicative gate on raw DOF
updates. Existing gate-free strict protein outputs remain direct velocities or
signed-basis coefficients.

## 6. Recommended Future Architecture

### 6.1 Update Mode

Input:

```text
current complex state x_t
```

Outputs:

```text
multi-DOF velocity/update:
  ligand translation / rotation / torsion
  protein chi
  residue-frame motion
  low-rank receptor motion

state-quality diagnostics:
  CoLDDT / pose confidence
  clash risk
  contact recovery potential

interaction guidance:
  current-geometry contact/clash, if computed online
  target-contact recovery from holo sidecar, if weakly supervised
```

### 6.2 Terminal Scoring Mode

Input:

```text
final or near-bound generated candidate complex
```

Outputs:

```text
pose confidence / CoLDDT
binding likelihood
structure-conditioned affinity
final interaction score
final clash risk
rank score
```

Terminal scoring should not train the velocity field by default.

### 6.3 Nested Generator-Scoring-Control Loop

The intended closed loop has separate semantic layers:

```text
inner loop:
  current-state routing -> generator update -> next state

outer scoring loop:
  frozen/versions generator rollouts -> candidate/trajectory bank
  -> CoLDDT/confidence -> terminal affinity/rank -> candidate selection

post-training control loop:
  offline controller learns bounded routing/refinement/accept-stop decisions
  from trajectory rewards; it does not replace molecular coordinate generation
```

The confidence model may evaluate generated states and provide a calibrated
stop/continue signal only after candidate-bank validation. Affinity remains a
terminal or near-bound property. This separation prevents an incorrect early
state from receiving a bound-state affinity label or an unearned factual contact
map.

## 7. Recommended Training Roadmap

### Stage A: Current Generator Stabilization

Historical Stage A3 intent was:

```text
FM/full-DOF generator active
weak interaction recovery losses active if explicitly commanded
CoFlow/CB off
affinity off
CoLDDT off
RL off
```

### Stage B: Candidate / Trajectory Bank

Freeze a representative generator checkpoint and export multiple rollouts per
complex:

```text
sample id, source root, seed
initial state summary
final ligand pose and torsion
final protein frame/chi state
per-step update norms
per-step clash/contact summaries
final RMSD / clash / contact recovery when references exist
```

This bank is the bridge to confidence, affinity, and RL.

### Stage C: Confidence / CoLDDT

Train a scorer that estimates generated-state reliability:

```text
pose confidence
torsion confidence
receptor response confidence
interaction confidence
clash risk
path confidence
rank score
```

Initial training should be separate or stop-gradient with respect to the
generator.

### Stage D: Terminal Affinity Redesign

Separate terminal value scorer implemented; generator integration remains off:

```text
new terminal/candidate-bank affinity scorer = implemented separately
enable_affinity_labels = 1
affinity_supervision_mode = terminal_only or generated_final
score target = pAffinity
type target = binary Kd/Ki-like vs IC50-like reporting/classification
generator context = frozen or stop-gradient first
Binding Likelihood = not implemented; future separate ~10M module
```

The claim boundary is "structure-conditioned affinity prototype", not
Boltz-2-level affinity prediction.

### Stage E: Reward / RL Controller

Use decomposed final and path rewards:

```text
pose quality
clash reduction without pocket escape
contact recovery
protein response plausibility
path smoothness
optional terminal affinity prior
```

The first RL implementation should control branch scales / step decisions over
a frozen generator, not output coordinates directly.

## 8. Required Diagnostics

### 8.1 Affinity Structure Sensitivity

For each protein-ligand pair, generate multiple final candidates and record:

```text
same_pair_affinity_variance
affinity_vs_pose_rmsd_correlation
affinity_vs_clash_correlation
affinity_vs_contact_recovery_correlation
identity_only_baseline_gap
```

If same-pair candidate variance is near zero while structural quality varies,
the affinity scorer is mostly an identity prior.

### 8.2 Confidence Validation

Track:

```text
AUROC for ligand RMSD < 2 A
top-1 selected pose success
oracle top-k success versus confidence-selected success
Spearman/Kendall between confidence and final quality
expected calibration error
root-stratified calibration
```

### 8.3 Interaction Semantics

Track separately:

```text
current-geometry contact accuracy, if implemented
target-contact recovery coverage
inter_pos_pair_coverage
inter_inst_coverage
ligand-protein atom micro-edge activity
final contact recovery F1
```

Do not equate pair coverage with interaction accuracy or DOF quality.

### 8.4 Energy / Clash Safety

Before active energy weights:

```text
separate soft repulsion from overlap-only clash
compare energy teacher direction with FM targets
measure pocket retention
measure contact recovery
measure ligand RMSD and escape rate
measure stable-core drift
```

## 9. Immediate No-Code Policy

For the current project state:

```text
continue Stage A3 generator training as planned
do not enable affinity loss in the current run
do not describe current training as affinity, CoLDDT, or RL
keep interaction wording as weak target-contact recovery guidance
keep energy/clash wording as diagnostic or future weak refinement/reward
build candidate/trajectory bank before serious confidence or affinity training
```

## 10. Future Code-Change Checklist

Before implementing or enabling any scorer:

```text
Does it supervise intermediate x_t or terminal candidates?
Does it backpropagate into the generator?
Does it require old checkpoints to load shape-safe?
Does it require new cache fields or replay-bank files?
Does it use holo/PLIP/affinity labels only as loss labels, never forward inputs?
Does it log active counts and source/root stratification?
Does it have an identity-only baseline?
Does it have same-pair multi-candidate sensitivity diagnostics?
```

For checkpoint compatibility, prefer:

```text
new confidence / affinity / reward modules as separate scorer/checkpoint
surfaces first; generator fine-tuning later and explicitly versioned.
```

## 11. Paper-Safe Method Boundary

Recommended wording:

```text
CoFlowDock distinguishes state-conditioned update prediction from terminal
complex scoring. Intermediate states are supervised to predict multi-DOF ligand
and receptor updates, local structural reliability, clash/contact consistency,
and target-contact recovery. Experimental binding affinity is treated as a
terminal or near-bound structure-conditioned property and is used only for
candidate-level scoring/ranking stages, preventing the model from assigning the
same assay label to arbitrary intermediate or physically invalid conformations.
```

Avoid:

```text
affinity is trained on every flow state
interaction logits are final docking confidence
energy proxy is binding free energy
reranking is RL
claiming historical Stage A training was affinity / CoLDDT / RL training
```

## 12. Priority Summary

| Priority | Action | Reason |
|---:|---|---|
| P0 | Keep affinity loss off in Stage A/A3 | Protect the generator from wrong dense labels |
| P0 | Keep interaction sidecar labels no-leak | Avoid holo label leakage |
| P1 | Build trajectory / candidate bank | Required for final-state confidence and affinity |
| P1 | Add/validate CoLDDT or pose confidence first | Multi-candidate ranking needs structure quality |
| P1 | Add terminal gating before affinity loss | Prevent arbitrary-state affinity supervision |
| P2 | Split current interaction from target recovery semantics | Avoid label confusion |
| P2 | Make affinity stop-gradient/frozen first | Avoid polluting the velocity field |
| P3 | Add same-pair candidate sensitivity diagnostics | Detect identity-prior collapse |
| P4 | Expand affinity data beyond PDB-ID-only PDBbind | Needed for strong virtual-screening claims |
