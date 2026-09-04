---
name: coflowdock-project
description: Use only inside the MultiFlowDock / CoFlowDock repository for project-specific architecture, no-leak, PT/cache, training, checkpoint, inference, full-DOF, terminal scorer, paper-method, and RL-posttraining work. This skill is a workflow router; current checkpoints, active runs, metrics, and experiment history must be read from repository artifacts and canonical project documents.
---

# CoFlowDock Project Workflow

## Purpose And Scope

Use this skill only for MultiFlowDock / CoFlowDock. It supplies project-specific
workflows, evidence standards, and document routing. It intentionally does not
store the current checkpoint, active run, cache counts, latest metrics, or a
chronological experiment history.

Repository facts belong to code and canonical project documents. If this skill
and a current artifact disagree, follow the evidence priority in `AGENTS.md`.

## Start Every Substantial Task

1. Read `AGENTS.md`.
2. Read `README.md`, `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`, and
   `coflowdock_training_guidance.md`.
3. Read `references/project_memory_map.md`.
4. Select and read the task-specific documents and references below.
5. Inspect the actual code/config/checkpoint/log/PT artifacts in scope.
6. State any server artifacts that are unavailable locally.

Do not infer the current training phase from this skill, an old chat, or a
historical command. Establish it from the exact run configuration, checkpoint
metadata, and current logs.

## Task Router

| Task | Required sources |
|---|---|
| Architecture, module ownership, no-leak | `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md`, `08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md`, relevant source files |
| Static Trunk design or migration | `CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md`, `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md`, Static source/config/checkpoint |
| Training stages or curriculum | `02_TRAINING_MODES_CORRUPTION_REPAIR.md`, `coflowdock_training_guidance.md` |
| Losses, parameter groups, configs, commands, resume | `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md`, exact run config/checkpoint |
| Training-effect diagnosis | `references/training_diagnosis_protocol.md`, `05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md`, logs/metrics |
| Code or schema edits | `references/code_editing_protocol.md`, relevant source/tests |
| PT/cache construction or migration | `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`, `scripts/MultiFlowDock_PT_Pipeline_README.md`, builder/loader/audit code |
| Pocket locator or refinement | `CoFlowDock_pocket_guided_inference_and_refinement_training.md`, locator/refinement configs and source |
| Full-DOF/local physics/conservative bias | `CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md`, decoder/trainer/integrator code |
| Affinity, NCI, confidence, interaction, rewards | `CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`, terminal scorer code/config |
| Monitoring, dashboard, OOM, Ctrl+C | `05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md`, `tools/README_LIVE_DASHBOARD_GENREPAIR.md`, wrapper code/state |
| Experiment history or superseded decisions | `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` |
| Paper/method writing | `references/paper_positioning_protocol.md` and the relevant `PAPER_*.md` files |
| RL post-training | `references/rl_posttraining_protocol.md`, `PAPER_RL_Posttraining_Mainline.md` |

Read only the references needed for the task after completing the required
entry reading. Do not load historical sections merely because they exist.

## Evidence Discipline

Separate these evidence classes in analysis:

```text
code-grounded capability
checkpoint/config-grounded training state
log/metric-grounded observation
closed-loop rollout evidence
documented plan
hypothesis requiring experiment
```

Use these independent state tags:

```text
IMPLEMENTED
TRAINED
CLOSED_LOOP_USED
PLANNED_ONLY
```

Use these issue scopes:

```text
CURRENT_STATIC_TRAIN_BLOCKER
CLOSED_LOOP_EVAL_BLOCKER
FULL_DOF_PROMOTION_BLOCKER
CONTRACT_HARDENING
HYPOTHESIS_REQUIRING_EXPERIMENT
```

A serious blocker requires a concrete file/path, affected execution route, and
observable consequence. If any link is missing, report the evidence gap instead
of upgrading severity.

## Stable Semantic Boundaries

### Static, Dynamic, local context, and action

Audit these as distinct stages:

```text
apo protein + ligand graph/chemistry + seed internal invariants
  -> Static Trunk
  -> full global distogram
  -> deterministic Static residue/anchor route
  -> predicted broad pocket and final canonical Static tensors

current x_t + time/noise + Static context
  -> Dynamic Backbone
  -> learned p_anchor / p_res

current-pose geometry + topology + configured budgets
  -> Local Interface Builder
  -> context indices and rule-built action masks

dynamic/local representations
  -> Strict Decoder
  -> DOF velocities

integrator
  -> coordinate changes actually used in closed loop
```

Static must be apo/seed-only and independently rigid-transform invariant for
the protein and seed ligand. Holo coordinates, true-pocket labels, current
cross geometry, `x_t`, and time are forbidden Static-forward inputs.

`local_res` is context, not automatically action. `chi_enable_mask` and
`local_chi_index` are rule/topology products, not Dynamic belief outputs.
`protein_frame_apply_scope` determines actual frame writeback.

Use **domain-like coarse response head** for the compatibility-named lowrank
path unless the current implementation proves a shared mode basis, domain
assignment, or explicit low-rank decomposition.

### Labels and terminal semantics

True pockets, holo/crystal coordinates, interaction sidecars, and experimental
affinity may be used only in the documented state-construction, loss, or
evaluation role. Verify they do not select blind forward inputs, routes, edges,
masks, stable cores, or candidate ranking.

Terminal Affinity and Terminal NCI are separate terminal/near-bound products,
not arbitrary-`x_t` generator labels. Candidate-pair interaction supervision is
not automatically a direct coordinate update.

### Closed-loop and RL claims

For each DOF, separately verify:

```text
head implemented
nonzero effective loss
nonzero gradient/update
integrator consumes output
coordinates change in rollout
geometry remains valid
```

An upper-bound/trace tool, one-step capacity probe, teacher-forced evaluation,
or oracle true-RMSD selection does not establish canonical blind production
inference.

Do not claim RL without implemented policy state, actions, rollout, reward,
credit assignment/update, and evaluation. Ranking or heuristic control alone
is not RL.

## Workflow: Read-Only Architecture Or No-Leak Audit

1. Trace inputs from loader/collate through model forward and loss.
2. Record every source of apo, holo, seed, current-state, time, and label data.
3. Distinguish forward conditioning from state construction, loss-only targets,
   diagnostics, and oracle evaluation.
4. Map Static route, Dynamic belief, local context, action masks, decoder
   outputs, and integration separately.
5. Build an `IMPLEMENTED/TRAINED/CLOSED_LOOP_USED/PLANNED_ONLY` table.
6. Search every inference/sampling entry before calling any one entry
   canonical.
7. Report exact file and line evidence. Write “无法确认” when evidence is
   insufficient.

Do not modify files during a read-only audit.

## Workflow: Training Diagnosis

First establish:

```text
phase
architecture id
data roots and seed/conformer source
resume provenance
trainable parameter groups and LR
active/effective loss weights
world size, batch, grad accumulation
optimizer/scaler state
checkpoint and metric cadence
```

Then diagnose only the active capability:

- Static: Global/Pairformer/Sparse distance metrics, route/rank/center,
  pocket Top-K/Top-1, DCC, support/coverage, recycle rescue/harm, fixed
  manifest, parameter-group updates.
- Locator: Static versus Dynamic beliefs, Top-K/Top-1, `bb_*` context
  coverage, rescue/harm, wrong/far state behavior.
- Generator/full-DOF: ligand and protein DOFs independently, target
  availability, prediction/target amplitude, direction, gradients, selected
  and effective coverage, and rollout behavior.
- Terminal scorers: candidate coverage, positive preservation, rank gaps,
  calibration, finite checks, and generated near-terminal validation.

Do not conclude “训不动” from slow Top-1, total loss, or clipping fraction
alone. Require matched trends plus per-loss/per-group gradients and
AdamW update/weight evidence before assigning an optimization failure.

Do not change sparse matching, clipping, center/rank objectives, or other
checkpoint-sensitive behavior from an untested hypothesis. Specify the
controlled measurement or ablation required.

## Workflow: Training Command Or Resume

Before returning a command, run a preflight against the exact source run:

1. Resolve the checkpoint that will be loaded; inspect architecture, data,
   counters, optimizer, scaler, and world-size metadata.
2. Use a new output directory for data-distribution, architecture, objective,
   or phase migrations.
3. Decide explicitly between exact continuation, same-architecture
   continuation with changed hyperparameters, weights-only warm start, and
   shape-safe migration.
4. Verify cache roots, exclusions, seed/conformer source, overlay order, and
   protocol IDs.
5. Make trainable modules and every phase-defining loss explicit.
6. State GPU count, per-rank batch, gradient accumulation, and effective batch.
7. State optimizer/scaler handling, LR policy, OOM blacklist inheritance,
   checkpoint cadence, and Ctrl+C behavior.
8. Compile/check contracts before a long run and use a short smoke when the
   execution contract changed.

For Dynamic/full-DOF commands, explicitly report:

```text
conformer sampling mode
torsion curriculum and angle range
t range
translation/rotation noise
pocket-start mode
active protein DOFs
w_trans / w_rot / w_torsion / w_torsion_amp / w_torsion_sign
```

Change one major difficulty axis at a time. The default promotion idea for
restored denoising is fixed/lowest-energy conformer and local small torsion,
then bounded conformer/torsion diversity, then stronger pose and predicted
pocket difficulty, then protein DOFs in separately monitored layers. Confirm
the current canonical curriculum before using this sequence.

For `train_auto_oom_resume.py`:

- keep graceful signal handling for interactive long jobs;
- prefer a regular checkpoint with optimizer continuity over a newer
  model-only emergency checkpoint;
- treat `--save_latest_every_steps` as boolean-like when the current parser
  does so, and use `--save_every_steps` for retained step cadence;
- do not let restart logic silently extend the intended final epoch;
- do not exact-resume across a world-size or semantic-data transition without
  validating within-epoch offset semantics.

Return the command together with a concise active-objective table. Never rely
on implicit defaults for the phase-defining contract.

## Workflow: Code, Config, Or Data Changes

Read `references/code_editing_protocol.md`, then:

1. Trace the real path before editing.
2. Classify the change as loss, target, mask, schema/collate, model/state_dict,
   monitoring, command/resume, or documentation.
3. Preserve no-op behavior and checkpoint compatibility by default.
4. For schema changes, define producer, atomic publication, loader, collate,
   validation, provenance, fallback/fail-fast, rebuild, and rollback behavior.
5. Keep paired PT artifacts synchronized by one deterministic identity and
   protocol. Never let two files independently choose a supposedly identical
   canonical conformer.
6. Do not silently overwrite clean caches, formal runs, or historical
   sidecars.
7. Verify at the smallest sufficient level, then run the relevant contract
   smoke.

Report:

```text
old checkpoint loadable
shape_safe requirement
optimizer/scaler reset
PT rebuild/migration
behavioral compatibility
rollback path
```

## Workflow: Full-DOF Promotion

Before integrating a new protein output, compare at least:

```text
coarse-first residual hierarchy
partitioned non-overlapping action scopes
joint constrained solve
```

Each candidate must resolve:

```text
coarse/fullres double counting
local/all-residue chi de-duplication
frame/chi order
peptide and chain continuity
Euler/Heun consistency
apo-only stable core
per-step and cumulative displacement caps
```

Do not promote a head by merely connecting it to the coordinate tensor.

## Workflow: Paper And RL

For paper work, separate:

```text
implemented method
trained capability
validated result
paper target
future work
```

Do not put run diaries or live checkpoint state in paper documents. Do not
write planned RL, confidence, affinity, NCI, or full-DOF behavior as completed
results.

For RL design, read `references/rl_posttraining_protocol.md` and verify that a
stable generator, model-ranked candidates, calibrated confidence/terminal
scorers, non-leaking reward, and rollout bank exist before recommending
post-training.

## Documentation Update Workflow

When a task changes project state:

1. Update the canonical owner listed in `references/project_memory_map.md`.
2. Keep a concise current summary in
   `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`.
3. Move superseded state and experiment outcomes to
   `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md`.
4. Update `README.md` only as the entry summary.
5. Do not copy the detailed state into `AGENTS.md`, this Skill, or a new
   parallel memory file.

## Response Discipline

Lead with the outcome. When relevant, distinguish:

```text
confirmed code fact
confirmed runtime evidence
interpretation
hypothesis
recommended action
verification still required
```

Use exact file/line references for audits and code review. For commands, include
the active-objective and resume summary. For changes, state compatibility,
tests, and rollback. If the available evidence cannot support a conclusion,
say so directly.
