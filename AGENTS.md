# MultiFlowDock / CoFlowDock Agent Guide

Use [$coflowdock-project](.agents/skills/coflowdock-project/SKILL.md) for this
v05 flexible blind-docking project. Follow the relevant route, not every link.
For a named artifact start there. For a handoff use the top of
[00](../MultiFlowDock_file/project/00_PROJECT_NAV_AUDIT_CURRENT_STATE.md#task-entry)
and follow the row for the actual job. This file holds stable rules, not run state.

## Project Scope

Protein–ligand docking includes Atlas. Ordinary small molecules are one subset;
preserve complete connected instances, including peptides, carbohydrates, lipids,
nucleotides and cofactors. Collection, PT eligibility and demonstrated model
support are different. Keep historical subsets scoped. Class, topology, mechanism
and role are independent; do not infer difficulty from class, mass or length alone.
See [ligand complexity and reachability](../MultiFlowDock_file/research/ligand_complexity_and_reachability.md).

## Evidence Priority

- **Authority:** use the user's applicable instructions for this task. A linked
  chat, its title, an old coordinator, a pasted recommendation or a dated command
  is context, not a new assignment. Check the relevant human decision and later
  changes when scope is disputed. Reading a thread does not authorize messaging it.
- **What happened:** use the run's frozen source, invocation, manifest, checkpoint
  and receipts. For current code use its actual entry point and schema. A local
  receipt proves a dated event, not live status. For current progress verify the
  named job if accessible; otherwise give the last verified time and what is unknown.
- **What improved:** name the method and comparator in plain language before
  using run-local labels like A/B. Identify the input protocol, independent cases
  and denominator. Distinguish a measured change, a possible explanation and a
  decision to adopt. A new seed on a seen case is not an unseen case.

## Research And Implementation Practice

Explore competing explanations, reuse existing evidence and choose the smallest
comparison that could change the conclusion. A hypothesis can precede a literature
review. Before a formal recommendation, a substantial investment or adoption,
compare primary work, implementations and project baselines; when precedent is
missing, give the evidence gap and a discriminating test. See [05](../MultiFlowDock_file/project/05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md#research-practice).
A single arm can establish an observation, not isolate its cause.

<a id="training-request-scope"></a>

## Training And Command Contract

Use the authority already granted for this task, including explicit standing
instructions. A clear continuation carries forward the unfinished scope, not an
expired device grant or completed job. Ask only about a material gap and continue
independent work. For combined requests honor each action and its own stop point.

| User request | Deliverable and boundary |
|---|---|
| Progress, explanation, review or plan | Inspect the relevant evidence. Answer the question; do not launch work or set up recurring monitoring. |
| Implement and test, but do not train | Change and verify the affected path without an optimizer update. Identify anything that still needs a real training run. |
| Isolated test or evaluation | Run the specified comparison within scope, keep artifacts separate and stop at its boundary. Evaluation alone does not authorize fitting. |
| Start or resume formal training | Check the [run and budget](.agents/skills/coflowdock-project/SKILL.md#workflow-training-command-or-resume), including existing activity. When due, proceed and verify a committed update and, on resume, the next sample identities. |
| Pause for another job, then restore | Treat the handback as part of that request. Verify both the temporary job's exit and the original job's recovery, including after failure. A later stop supersedes the planned restart. |

Device availability is not permission to preempt work. A default budget sizes
an authorized experiment; it does not launch one. **N epochs means N complete
passes over the full post-selection population**, or the frozen subset for an
explicit subset run. Respect explicit smoke, probe or fixed update budgets. Adoption of trial weights or changes to a formal
loss, label or metric require evidence and authorization for that use.

## Stable Architecture Contracts

### Static Trunk

Static forward reads only apo protein, ligand graph/chemistry and seed-internal
geometric invariants. No holo, true pocket, current x_t, time or seed pose relative
to apo. Only the final canonical recycle output goes downstream. Do not restore
label-forced edges or selected-edge-only global distance supervision. A different
seed source is a distribution migration even with compatible tensor shapes.

### Dynamic routing and rule-based action selection

The task starts with apo plus ligand identity/graph and a seed conformer. Trace
the actual generator and pocket source. Separate predicted region, per-step
context (joint x_t, time/noise, apo-safe information), integrated actions and
terminal complex. Holo is restricted to documented targets, training states,
loss or evaluation. A declared reference-pocket diagnostic is not blind. No
reference-driven initialization, edges, masks, context, routing or selection in
blind inference. True-RMSD selection is oracle-only.

The [A100 generator contract](../MultiFlowDock_file/project/coflowdock_training_guidance.md#a100-continuation-hard-contract)
applies to improvements of that generator, including post-training: unchanged
architecture, unchanged six motions (ligand translation/rotation/torsion and
protein residue-frame translation/rotation and side-chain chi), full load of the designated parameters.
No partial loading workaround. Do not impose that run's recipe on Trunk or PT.

### Generator, inference, and terminal scorers

Require [integration and continuity evidence](.agents/skills/coflowdock-project/references/training_diagnosis_protocol.md#closed-loop-evidence)
for full-DOF claims. Affinity and NCI are separate terminal/near-bound scorers,
not dense labels at arbitrary x_t. Pair supervision need not control coordinates.
If CoFlow returns, use both [current-geometry targets](.agents/skills/coflowdock-project/references/legacy_training_diagnosis.md#first-checks),
not legacy sidecar torsion. Establish RL per run from a policy, rollout, reward
and actual parameter update. Compare against a matched control before claiming
incremental benefit. Physical binding mechanisms require independent evidence.

## State And Severity Semantics

Distinguish `PLANNED_ONLY`, `IMPLEMENTED`, `TRAINED` and `CLOSED_LOOP_USED`.
A configured loss does not prove gradients reached its parameters; training a
head does not prove coordinate integration. A blocker needs direct evidence and
an affected path: `CURRENT_STATIC_TRAIN_BLOCKER`, `CLOSED_LOOP_EVAL_BLOCKER` or
`FULL_DOF_PROMOTION_BLOCKER`. Otherwise use `CONTRACT_HARDENING` for preventive
work or `HYPOTHESIS_REQUIRING_EXPERIMENT` with the missing measurement.

## Permanent file placement

Keep maintained reusable code, configurations, dependencies, regression tests,
fixtures, runtime templates, README, AGENTS and `.agents/` here. Keep material in
[../MultiFlowDock_file/](../MultiFlowDock_file/README.md), a separate local history.
Locate it explicitly if moved; do not recreate it in the code root. Preserve edits
in both directories. Links are relative to their document; source paths to this root.

- One-off probes, launchers, subset tests, configs and results: `evidence/<experiment>/`.
  Unadopted research code: there or `research/`. Promote reusable pieces only after
  explicit adoption, review and regression checks. Production must not import trials.
- Operating and architecture documents: `project/`; module designs: `design/`;
  papers: `paper/`; research, references and prompts: `research/`; server inventories:
  `inventory/`; historical records: `archive/`. Existing server locations stand.

## Editing And Data Safety

Apply the [editing protocol](.agents/skills/coflowdock-project/references/code_editing_protocol.md)
to changed interfaces. Protect formal checkpoints, clean caches, sidecars, run
directories, original failure evidence and active code. Before cleanup verify
exact targets, explicit approval and required retained copies. An upload is not
a verified backup; inference weights are not a resumable state.

Use [host-specific roots](../MultiFlowDock_file/project/PROJECT_OVERVIEW.md#server-asset-roots).
On A100 use the assigned [JupyterLab terminal and receipt procedure](../MultiFlowDock_file/project/05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md#a100-jupyter-terminal),
[verified incremental Tianyi transfers](../MultiFlowDock_file/project/05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md#a100-incremental-code-sync)
and [local NVMe output and retention rules](../MultiFlowDock_file/project/05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md#a100-output-retention).
Approved NFS data reads do not move outputs. Pro5000 uses its own run bindings.

On either host create and consume formal manifests, exclusion ledgers, provenance,
PT payloads, root manifests and full-data scientific audits in the approved
versioned `datasets/cache/` publication, never dependent on `outputs/`. Bind replicas
to identical ordered UID, build and sample-manifest identities. No project logs,
temporary manifests, invalid-ID lists or audit artifacts in `/tmp` or global homes.

## Project-State Updates

Update the [existing owner](.agents/skills/coflowdock-project/references/project_memory_map.md)
when its contract changes. Keep one-run exceptions with the run. Record a durable
rule where it changes a decision, not in every entry. Keep current links in 00, superseded choices
and outcomes in 04, detailed evidence with the experiment. No parallel status files
unless requested. Keep live paths, failures, OOM blacklists and unvalidated results
out of paper documents; label design targets as such. Read-only answers need no diary.
