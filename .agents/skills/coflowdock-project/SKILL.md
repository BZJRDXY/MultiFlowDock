---
name: coflowdock-project
description: Use for MultiFlowDock or CoFlowDock project handoffs, Atlas and PT, Trunk, denoising, docking evaluation, run operations, and evidence-backed paper claims.
---

# CoFlowDock Project Workflow

Apply the [requested scope](../../../AGENTS.md#training-request-scope). Choose the
entry that answers this question. A named result starts at its own report, table
or receipt. Search [04](../../../../MultiFlowDock_file/project/04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md)
before repeating costly work. Use the [document map](references/project_memory_map.md)
for other owners. A read-only answer need not change project records.

## Choose the execution path

| Question | Start here |
|---|---|
| Handoff or progress | [00, top table](../../../../MultiFlowDock_file/project/00_PROJECT_NAV_AUDIT_CURRENT_STATE.md#task-entry). Follow the job, not the chat title. A temporary job may own the most recent return receipt. Distinguish the last saved state, last verified update and target. |
| Atlas, new PT or current training population | [Atlas](../../../../MultiFlowDock_file/design/Experimental_Apo_Holo_Ligand_Atlas_数据集建设方案.md) for source relationships; [PT pipeline](../../../../MultiFlowDock_file/project/MultiFlowDock_PT_Pipeline_README.md) for construction; [06](../../../../MultiFlowDock_file/project/06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md#training-population) for the actual version, purpose and loader. Counts of relationships, independent structures and eligible UIDs differ. A loading check is not a label audit. |
| Static Trunk | [Model](../../../multiflowdock/models/static_retained_instance.py), [training objectives](../../../multiflowdock/train/static_retained_instance.py) and the run recipe. Separate Global, Broad and final P in [diagnosis](references/training_diagnosis_protocol.md#trunk). |
| Dynamic FM or blind inference | Identify the supplied pocket and [actual rollout](references/training_diagnosis_protocol.md#base-dynamic-fm). The [raw entry](../../../scripts/infer_raw_complex.py) can use a supplied center or Broad with learned center; confirm which outputs actually drove initialization, local context and selection. |
| Did a change help? | [Compare matched results](references/training_diagnosis_protocol.md#comparing-results) under the experiment's original definition. For joint endpoints check the [evaluation spec](../../../../MultiFlowDock_file/design/MultiFlowDock_joint_evaluation_spec.md). Keep a pilot decision separate from formal adoption. |
| RL, terminal scores or historical branches | Use the run's frozen source and [RL evidence](references/rl_posttraining_protocol.md), [scoring semantics](../../../../MultiFlowDock_file/design/CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md) or [branch-specific checks](references/training_diagnosis_protocol.md#legacy-reproduction) as applicable. |
| Code, figures or text | [Editing and verification](references/code_editing_protocol.md) for changes; [paper positioning](references/paper_positioning_protocol.md) for claims and illustrations. |

## Workflow: Training Command Or Resume

For an authorized training launch or resume, use its [training contract](../../../../MultiFlowDock_file/project/coflowdock_training_guidance.md)
and actual launcher, including parser and overlay order. The [small-sample denoising defaults](../../../../MultiFlowDock_file/project/coflowdock_training_guidance.md#denoiser-convergence-defaults)
apply only to that task when no specific budget was given. K counts starts, not
integration steps. Check [persistent training exclusions](../../../../MultiFlowDock_file/project/coflowdock_training_guidance.md#retired-pt190-training-exclusion)
when selecting any training population, including subsets and new stages.

- **Launch:** check the intended host and physical devices, current activity,
  reservations and any pending restart. Bind the frozen population and loader
  order (UID, build, manifest digest), checkpoint, phase, source, cache/seed,
  active and inactive objectives, effective batch, optimizer/scaler, LR, OOM
  policy, output and save/stop behavior. A verified config or receipt can carry
  these details once. A missing phase objective or wrong overlay is a command bug.
- **Continuation:** reconcile model, optimizer, RNG and cursor with the saved
  state. Count [natural passes and remaining exposure](../../../../MultiFlowDock_file/project/03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md#natural-epoch-budget),
  including tail groups, padding, skips and replay. A remaining update budget can
  end mid-pass. On device-count changes preserve effective batch unless authorized
  otherwise and recompute groups and cursor. For a new population, phase,
  objective or batch, record what carries over and what changed. Keep migrations
  in a separate run; claim exact resume only where verified.
- **Borrowed devices:** only interrupt a specifically authorized job. Record its
  recoverable stop, outstanding budget and intended return devices. On completion
  or interruption check for a newer instruction or an existing recovery process.
  When restoration is due and safe, verify the temporary workers exited, the
  original job resumed at the expected identities and committed an update. If
  blocked, report the saved boundary and what remains stopped. Link the receipt
  from the original job's row in 00, even when another experiment produced it.

Use [maintenance procedures](../../../../MultiFlowDock_file/project/05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md)
for the affected host, locks and failures. A low utilization reading or an
invisible process does not establish ownership or permission to clear a device.
