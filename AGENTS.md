# MultiFlowDock / CoFlowDock Agent Guide

This file is the repository-level constitution for agents working on
MultiFlowDock / CoFlowDock. It intentionally contains stable rules and document
routing only. It is **not** a run diary, checkpoint registry, experiment
history, or source of the current training phase.

## Project Scope

This repository is the MultiFlowDock / CoFlowDock v05 flexible blind-docking
project. Do not reduce it to generic rigid docking, generic molecular modeling,
generic reinforcement learning, or generic paper writing.

For project-specific work, use the repository skill:

```text
$coflowdock-project
```

The skill lives at `.agents/skills/coflowdock-project/SKILL.md`.

## Evidence Priority

When sources disagree, use this order:

1. Current executable code and data/schema contracts.
2. Checkpoint metadata and the exact `run_config_detailed.json` or launch
   command associated with the artifact under review.
3. Current `run.log`, `metrics.jsonl`, audit output, and other primary runtime
   artifacts.
4. `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`.
5. `README.md`, `coflowdock_training_guidance.md`, and the relevant canonical
   task document.
6. Historical documents, old commands, archived logs, and handoff notes.
7. Inference or speculation.

Code establishes what can execute. Checkpoints, configs, gradients, losses, and
rollouts establish what was trained or used. Never infer the latter from code
existence alone.

If the local workspace cannot inspect a server artifact, state that limitation
and do not silently promote transcript evidence to locally verified fact.

## Required Entry Reading

For a substantial task, read:

1. `README.md`
2. `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`
3. `coflowdock_training_guidance.md`
4. the task-specific canonical document selected below

Read the repository skill completely when it applies. Inspect the real code,
config, checkpoint, log, or data artifact relevant to the request before
claiming current behavior.

## Documentation Ownership

### Project / engineering state

| Owner | Content |
|---|---|
| `README.md` | Entry point and concise current handoff |
| `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` | Canonical current state, active boundary, status table, and next action |
| `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md` | Architecture, dataflow, module ownership, and no-leak contract |
| `02_TRAINING_MODES_CORRUPTION_REPAIR.md` | Training stages, corruption, curriculum, and repair modes |
| `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md` | Loss semantics, parameter groups, configs, commands, and resume rules |
| `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` | Historical experiments, superseded paths, and durable decisions |
| `05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md` | Metrics, optimization audits, OOM, monitoring, and recovery |
| `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` | PT/cache construction, provenance, validation, migration, and repair |
| `08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md` | Detailed forward, schedule, target, and loss design |
| `coflowdock_training_guidance.md` | Current training policy and promotion gates |
| `CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md` | Static Trunk design and migration contract |
| `CoFlowDock_pocket_guided_inference_and_refinement_training.md` | Pocket-guided locator/refinement alignment |
| `CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md` | Full-DOF and local-physics evidence gates |
| `CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` | Affinity, NCI, confidence, interaction, and reward semantics |
| `tools/README_LIVE_DASHBOARD_GENREPAIR.md` | Dashboard operation |
| `scripts/MultiFlowDock_PT_Pipeline_README.md` | PT pipeline operation |

Current checkpoints, cache roots, output paths, metrics, failed samples, and
unfinished actions belong in project/engineering documents, not here.

### Paper / method

| Owner | Content |
|---|---|
| `PAPER_Core_Ideas_Claim_Boundaries.md` | Contributions and claim boundaries |
| `PAPER_Forward_Network_Architecture_Methods.md` | Paper-facing architecture and Methods |
| `PAPER_Output_Taxonomy_NCI_Energy_Clash.md` | Output taxonomy and interaction/energy wording |
| `PAPER_NCI_CoLDDT_Affinity_Method_Design.md` | NCI, CoLDDT, and affinity method design |
| `PAPER_Confidence_Reward_RL_Integration_Design.md` | Confidence, reward, and RL bridge |
| `PAPER_RL_Posttraining_Mainline.md` | RL post-training research plan |

Paper documents must not contain live checkpoint paths, run failures, OOM
blacklists, or unvalidated experimental results. Mark unvalidated material as a
method target or claim boundary; keep its engineering status in project docs.

## State And Severity Semantics

Track implementation state independently:

```text
IMPLEMENTED
TRAINED
CLOSED_LOOP_USED
PLANNED_ONLY
```

- A module or output head proves only `IMPLEMENTED`.
- A nonzero configured loss does not prove gradients reached the intended
  parameters.
- A trained output does not prove inference integrates it into coordinates.
- A design document does not prove implementation.

Classify findings by operational scope:

```text
CURRENT_STATIC_TRAIN_BLOCKER
CLOSED_LOOP_EVAL_BLOCKER
FULL_DOF_PROMOTION_BLOCKER
CONTRACT_HARDENING
HYPOTHESIS_REQUIRING_EXPERIMENT
```

Do not manufacture a blocker. A blocker requires direct evidence and must name
the affected execution path. If evidence is insufficient, use
`HYPOTHESIS_REQUIRING_EXPERIMENT` and specify the missing measurement.

## Stable Architecture Contracts

### Static Trunk

Static forward may read:

```text
apo protein
ligand graph / chemistry
seed-ligand internal geometric invariants
```

Static forward must not read:

```text
holo coordinates
true-pocket labels
current x_t
time t
seed-ligand position or orientation relative to the apo protein
```

Holo/crystal information may be used only for target construction, training
state construction, loss, or evaluation where explicitly documented. It must
not select forward edges, pockets, masks, or routes in a blind path.

Only the final canonical Static recycle output may be consumed downstream.
Do not restore label-forced forward edges or selected-edge-only global distance
supervision. Static seed-source changes are data-distribution migrations even
when tensor shapes and checkpoints remain loadable.

### Dynamic routing and rule-based action selection

Keep these concepts separate:

```text
Static distogram
  -> deterministic Static residue / anchor route

Dynamic Backbone(x_t, t, Static context)
  -> learned p_anchor / p_res

current-pose atom distances + topology
  -> rule-built local context, chi_enable_mask, local_chi_index

protein_frame_apply_scope
  -> actual residue-frame coordinate action set
```

`local_res` is a context set, not automatically an action set. Do not describe
the current candidate interface as the known binding interface. Do not invent a
learned protein move/not-move gate when the path is rule-selected and
gate-free.

Call the compatibility-named lowrank path a **domain-like coarse response
head** unless code proves shared cross-residue modes, domain assignment, or an
explicit low-rank factorization.

### Generator, inference, and terminal scorers

Use precise state terminology:

```text
task input:
  apo receptor + ligand identity/graph -> seed conformer

per-step input:
  current joint state x_t + time/noise + apo-safe context

terminal output:
  predicted holo-like protein-ligand complex
```

Do not call `tools/infer_usfmdock_upperbound_trace_audit.py` canonical
production inference unless current evidence establishes that role. True-RMSD
selection is oracle-only.

Do not claim full-DOF closed-loop generation until every claimed degree of
freedom is actually integrated and its geometry/continuity contract is
validated. Do not "simply wire" unintegrated protein heads without resolving
coarse/fullres double counting, local/all-residue chi de-duplication,
frame/chi order, peptide continuity, Euler/Heun consistency, apo-only
stable-core selection, and cumulative caps.

Terminal Affinity and Terminal NCI are separate terminal/near-bound scorer
routes. Experimental affinity and holo interaction labels are not dense labels
for arbitrary intermediate `x_t`. Pair/interaction supervision shapes shared
representations but is not automatically a same-forward coordinate controller.

If CoFlow supervision is reintroduced, keep
`coflow_lig_tor_target_mode=current_geom` and
`coflow_res_tr_target_mode=current_geom`. FM and CoFlow are different
current-state teachers; do not silently restore legacy sidecar torsion as the
formal current-state target or diagnose their residual disagreement as a
global sign bug.

RL is `PLANNED_ONLY` unless current code and runtime artifacts prove a real
policy, rollout, reward, and update loop. Do not relabel ranking, filtering,
heuristic refinement, or supervised training as RL.

## Training And Command Contract

Use the Skill's `Workflow: Training Command Or Resume`. Every long command must
make the phase, checkpoint/data provenance, output directory, cache/seed
source, GPU/effective batch, active and inactive objectives, optimizer/scaler
semantics, exact-resume validity, OOM state, and save/stop behavior explicit.

Unless the user explicitly says `smoke`, `probe`, a fixed step budget, or a
subset run, **"train N epochs" means N complete passes over the entire
post-selection training dataset**. Formal epoch training must use the natural
DataLoader length (`--steps_per_epoch 0`) and must not relabel an arbitrary
fixed number of steps (for example 1000 steps) as an epoch. When DDP world size
changes, recompute the natural per-rank DataLoader length and preserve the
effective global batch with gradient accumulation; the full-dataset epoch
meaning must remain unchanged.

A missing phase-critical loss, wrong overlay order, or invalid exact-resume
assumption is a command bug. Do not diagnose training from total loss or
gradient-clipping frequency alone.

## Editing And Data Safety

Use `.agents/skills/coflowdock-project/references/code_editing_protocol.md`.
Classify the change and report checkpoint/state-dict compatibility,
optimizer/scaler handling, schema/cache migration, verification, and rollback.
Preserve compatibility by default.

Never silently overwrite formal checkpoints, clean caches, historical
sidecars, run directories, or audit evidence. Resolve exact targets before any
destructive operation.

All server-side artifacts created by project commands must remain under:

```text
/home/dataset-local/data_local/wuzheyu/
```

Use task-specific timestamped directories under
`/home/dataset-local/data_local/wuzheyu/outputs/` only for bounded tests,
smokes, diagnostics, training runs, and temporary audit evidence. The user
periodically cleans this tree; the protected exception is the component
checkpoint hierarchy under `outputs/ckpt/`.

Formal full-dataset artifacts must never depend on `outputs/`. In particular,
production sample manifests, exclusion ledgers, root/protocol provenance,
full PT payloads, published root manifests, and full-data scientific-audit
evidence belong inside the corresponding immutable dataset root under
`/home/dataset-local/data_local/wuzheyu/datasets/cache/`. Create and consume
the production manifest from that durable dataset workspace; do not first
publish it under `outputs/` and leave the formal cache dependent on that path.

Do not send project logs, temporary manifests, invalid-ID lists, or audit
artifacts to `/tmp` or a system/global home directory.

Run verification proportional to risk.

## Project-State Updates

When work changes long-term project state:

1. Update the existing canonical owner document.
2. Put current state in `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`.
3. Put historical outcomes and superseded decisions in
   `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md`.
4. Update commands/losses, monitoring, PT/cache, architecture, or paper docs
   only when their owned contract changed.
5. Do not copy detailed state back into this file or the Skill.

Do not create parallel `CURRENT_PROGRESS.md`, `DECISIONS.md`,
`KNOWN_ISSUES.md`, or similar memory files unless the user explicitly requests
one.
