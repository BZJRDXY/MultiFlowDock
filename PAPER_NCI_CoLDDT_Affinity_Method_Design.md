# CoFlowDock NCI, CoLDDT, And Affinity Method Design

Last updated: 2026-06-19

Document family: paper / method design.

This document defines the paper-facing design for three confidence and scoring
capabilities built around the CoFlowDock full-DOF generator:

```text
NCI      = local non-covalent interaction prediction and geometry consistency
CoLDDT   = complex local distance-difference confidence for generated states
Affinity = candidate-level ligand binding/ranking score
```

Do not use this file as a run log, checkpoint tracker, command reference, or
engineering status page. Current training phase, active checkpoints, and
unfinished implementation status belong in the project / engineering docs.

## 1. Relationship To The Base Generator

The base CoFlowDock generator predicts a state-aware multi-DOF update field over
the current ligand-receptor state:

```text
ligand translation / rotation / torsion
protein residue-frame translation / rotation
K=4 low-rank/domain-like protein motion
side-chain chi motion
local pocket refinement
CoFlow current-state correction
ColdBridge path-guided protein current-state fusion
```

NCI, CoLDDT, and Affinity should not replace this generator. They are
confidence, interaction, and ranking layers that reuse the same current-state
representation and local interface context.

The local interface must be named carefully: at an intermediate step it is a
current candidate protein-ligand interface selected from `x_t`, not a known
binding interface. It can be wrong during blind search and is recomputed after
each generator transition.

## 2. NCI: Local Interaction Prediction

NCI is the most direct extension of the existing architecture because CoFlowDock
already exposes local interaction and geometry hooks:

```text
candidate ligand-residue / ligand-atom pairs
local physicochemical context
local pair geometry
interaction pair logits
interaction distance / angle / offset predictions
clash and local pseudo-force diagnostics
```

Paper-safe claim:

```text
CoFlowDock augments the multi-DOF velocity field with local non-covalent
interaction outputs for candidate ligand-receptor pairs. With labels computed
from current geometry they can estimate factual current contact plausibility;
with holo/PLIP sidecars they instead provide target-contact recovery guidance.
```

State-semantics boundary:

```text
current-interaction labels:
  should come from the current geometry if the claim is factual current contact

target-interaction recovery labels:
  may come from holo/PLIP sidecars, but should be described as contact
  restoration or native-compatible interaction guidance
```

Avoid claiming that NCI is a complete binding free-energy model. It is a local
interface prediction layer and an auxiliary training/reward signal. Also avoid
claiming that holo sidecar labels are factual current-state contacts for every
intermediate `x_t`.

The current candidate-pair outputs are representation-shaping auxiliaries, not
a direct coordinate controller. A future recognition controller should first
modulate routing, exploration, context budget, accept/stop, and refinement
allocation; it should not multiply raw ligand or protein DOF updates by a
learned gate.

Terminal / near-bound NCI scoring can be described as a separate candidate
interaction scorer rather than part of the velocity field. Its method boundary
is:

```text
inputs:
  frozen Static Interface Prior S/Z
  terminal or near-bound candidate ligand/protein geometry
  local ligand atom to protein residue/atom-site context

outputs:
  pair existence
  interaction type logits
  interaction geometry auxiliaries
  ligand atom site/type logits
  protein residue site/type logits
```

This satisfies the current two-sided site requirement at the intended
granularity: the method identifies which ligand atoms and which protein
residues are responsible for a predicted interaction, while also predicting
interaction type. Protein atoms can still be used as local geometric and
directional context, but they are not a formal site prediction target in the
default method. If labels are PLIP/holo sidecars, they should be framed as
terminal target-contact recovery supervision.

## 3. CoLDDT: Complex Local Confidence

CoLDDT is a confidence head for generated protein-ligand states. It should
measure local structural reliability around the complex, not only ligand RMSD.

Inputs should include:

```text
shared complex representation
ligand pose/torsion state
receptor frame/chi/low-rank state
NCI local interaction summary
clash/physchem summary
state-progress and branch-gate features
```

Targets can be constructed from local distance-difference errors after aligning
the generated/current state to the holo reference:

```text
ligand intra-distance consistency
ligand-receptor local contact distance consistency
pocket residue-frame local distance consistency
side-chain/contact-shell consistency
```

Paper-safe claim:

```text
CoLDDT estimates local confidence of the generated complex state and provides a
state-aware reliability signal for candidate selection and later RL rewards.
```

Do not describe CoLDDT as an experimental binding-affinity label.

## 4. Affinity: Terminal Candidate-Level Ranking

Affinity is a candidate-level scoring/ranking head. It should operate on the
terminal or near-bound complex representation produced by the generator and
should be interpreted as a potency/ranking prior, not as a first-principles
binding free energy calculation. Experimental affinity should not be used as a
strong label for arbitrary intermediate flow states.

Inputs should include:

```text
ligand atom token summary
protein residue token summary
pocket anchor token summary
local ligand-receptor pair/interface context
protein atom/site contact and side-chain/backbone evidence
ligand seed-to-candidate conformational deformation proxy
backbone pocket probabilities
final-state or near-bound DOF/output statistics
local atom/e3nn/interface activity summaries
optional future CoLDDT or trajectory confidence summaries
```

Initial supervised targets come from curated affinity labels when available.
The engineering mainline uses online PDB-ID-only matching against a
PDBbind-style index and does not generate affinity sidecars:

```text
label value  = pAffinity scalar
label type   = Kd/Ki-like or IC50-like
priority     = Kd/Ki first, IC50 fallback
target design outputs = terminal p_affinity + optional sigma + binary affinity_type_logits
target design loss    = SmoothL1(pAffinity) + small NLL + binary CE(Kd/Ki-like, IC50-like)
```

The affinity type should be a target and reporting field, not a forward input.
Kd and Ki are grouped into a Kd/Ki-like binding-constant class and compared
against the IC50-like assay-dependent potency class. Binding Likelihood or
bind-vs-nonbind scoring is a separate future module, not part of the terminal
value scorer claim.

The current value-scorer design should be described as a terminal
structure-chemistry scorer: Static Trunk priors supply apo/seed interface
semantics, while terminal candidate geometry supplies ligand-protein atom/site
contacts, side-chain/backbone atom-site evidence, ligand chemistry flags, and
a ligand seed-to-candidate conformational deformation proxy. These are fused as
residual pair representations before candidate-level pAffinity prediction.

Training boundary:

```text
first train / stabilize the multi-DOF generator
then train confidence / CoLDDT on generated states
then train terminal or near-bound affinity scoring with stop-gradient generator
context or a frozen candidate bank
```

This follows the state-semantics audit in
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`: intermediate states
learn how to improve; terminal candidates are scored for quality and potency.

## 5. Relationship To RL

NCI, CoLDDT, and Affinity are natural reward components for later RL
post-training:

```text
interaction formation reward      <- NCI
local structural reliability       <- CoLDDT
candidate ranking / potency prior  <- Affinity
clash and smoothness penalties      <- energy/clash/path terms
```

RL should control recognition behavior over a pretrained generator:

```text
belief-guided routing and exploration
global/local context and refinement budgets
refine/stop decisions
search-vs-refine mode
confidence thresholds
path-smoothness tradeoffs
```

RL should not directly output all coordinates or bypass the state-aware
multi-DOF generator. Direct branch scaling, if ever used, must be bounded,
centered on the no-op baseline, and shown not to suppress DOF amplitudes.

## 6. Claim Boundaries

Use:

```text
local non-covalent interaction prediction
state-aware complex confidence
candidate ranking signal
reward interface for recognition-path post-training
```

Avoid:

```text
complete binding free-energy prediction
MD-level force-field simulation
experimentally validated mechanism explanation before evidence
RL already active in supervised training
```

## 7. Engineering Status Boundary

The paper method can describe the intended NCI/CoLDDT/Affinity design. The
project docs must separately record which parts are currently implemented and
which are only planned.

As of the current project state, weak NCI auxiliary supervision is active in
the full-DOF supervised continuation stage. The earlier online-matched in-flow
affinity prototype has been removed from the generator, while affinity label
parsing and the terminal/candidate-bank method design are preserved. CoLDDT,
affinity scoring, and RL should be treated as future engineering stages unless
current code and logs prove otherwise.
