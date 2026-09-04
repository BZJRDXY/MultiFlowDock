# Project Memory And Document Ownership Map

## Purpose

This file routes MultiFlowDock / CoFlowDock work to the document that owns each
kind of knowledge. It intentionally contains no current checkpoint, run status,
cache count, metric, or experiment result.

## Evidence Priority

Use the repository-wide priority defined in `AGENTS.md`:

```text
code and schema contracts
> checkpoint metadata and exact run config/command
> current runtime artifacts
> 00_PROJECT_NAV_AUDIT_CURRENT_STATE.md
> README / training guidance / task-specific canonical docs
> history
> inference
```

Use code to establish executable capability and runtime artifacts to establish
training or closed-loop use.

## Required Entry Documents

For a substantial project task:

1. `README.md`
2. `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`
3. `coflowdock_training_guidance.md`
4. the task-specific owner below

`.agents/skills/coflowdock-project/SKILL.md` defines the workflow; this map
defines document ownership.

## Engineering Document Owners

| Knowledge | Canonical owner |
|---|---|
| Current state, active boundary, status, blockers, next action | `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` |
| Concise repository entry and handoff | `README.md` |
| Architecture, dataflow, forward/no-leak, module boundaries | `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md` |
| Training modes, corruption, state construction, curriculum | `02_TRAINING_MODES_CORRUPTION_REPAIR.md` |
| Losses, parameters, configs, commands, resume semantics | `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md` |
| Experiment history, superseded routes, durable decisions | `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` |
| Metrics, diagnostics, dashboards, OOM, monitoring, recovery | `05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md` |
| PT/cache build, provenance, schema, validation, migration | `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` |
| Cross-workstream V2 prebuild findings and readiness gate | `CoFlowDock_V2_Prebuild_Audit_Ledger.md` |
| Detailed forward, schedules, targets, and loss system design | `08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md` |
| Current training policy and promotion gates | `coflowdock_training_guidance.md` |
| Static Trunk implementation and migration design | `CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md` |
| Pocket-guided locator/refinement alignment | `CoFlowDock_pocket_guided_inference_and_refinement_training.md` |
| Full-DOF/local-physics/conservative-bias evidence gates | `CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md` |
| Affinity/NCI/confidence/interaction/reward state semantics | `CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` |
| Dashboard operation | `tools/README_LIVE_DASHBOARD_GENREPAIR.md` |
| PT pipeline operation | `scripts/MultiFlowDock_PT_Pipeline_README.md` |

## Paper Document Owners

| Knowledge | Canonical owner |
|---|---|
| Contribution framing and claim boundaries | `PAPER_Core_Ideas_Claim_Boundaries.md` |
| Paper-facing architecture and Methods | `PAPER_Forward_Network_Architecture_Methods.md` |
| Output taxonomy, NCI, energy, and clash wording | `PAPER_Output_Taxonomy_NCI_Energy_Clash.md` |
| NCI, CoLDDT, and affinity method design | `PAPER_NCI_CoLDDT_Affinity_Method_Design.md` |
| Confidence, reward, and RL bridge | `PAPER_Confidence_Reward_RL_Integration_Design.md` |
| RL post-training research plan | `PAPER_RL_Posttraining_Mainline.md` |

Paper documents do not own live engineering status.

## Skill Reference Owners

| Workflow | Reference |
|---|---|
| Code/config/schema edit and verification | `.agents/skills/coflowdock-project/references/code_editing_protocol.md` |
| Training-effect diagnosis | `.agents/skills/coflowdock-project/references/training_diagnosis_protocol.md` |
| Paper wording and claim discipline | `.agents/skills/coflowdock-project/references/paper_positioning_protocol.md` |
| RL definition and post-training workflow | `.agents/skills/coflowdock-project/references/rl_posttraining_protocol.md` |

Skill references contain reusable procedures, not current project state.

## Update Rules

1. Give every fact one canonical owner.
2. Link to the owner instead of copying its detailed content.
3. Keep `README.md` concise and keep the full current state in `00`.
4. Move superseded actions and experiment outcomes to `04`.
5. Do not store checkpoint paths, current metrics, or run progress in
   `AGENTS.md`, `.agents/skills/coflowdock-project/SKILL.md`, or this map.
6. When two canonical documents disagree, resolve the conflict in the owner
   document and update dependent summaries.
7. Do not create parallel progress/decision/known-issue files without an
   explicit user request.
