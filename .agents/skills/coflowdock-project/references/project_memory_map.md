# Project Memory And Document Ownership Map

## Purpose

Paths beginning with `../` below are relative to this map. README.md and
AGENTS.md without a prefix refer to the code root. The material index is
`../../../../../MultiFlowDock_file/README.md`; it defines where new documents
are created. This map remains in the code repository so future sessions can
locate the separately stored knowledge.

This file routes MultiFlowDock / CoFlowDock work to the document that owns each
kind of knowledge. It intentionally contains no current checkpoint, run status,
cache count, metric, or experiment result.

Use the [project's evidence rules](../../../../AGENTS.md#evidence-priority) and select the topic in the [skill](../SKILL.md). For handoff, start with the [current task index](../../../../../MultiFlowDock_file/project/00_PROJECT_NAV_AUDIT_CURRENT_STATE.md#task-entry). For a training population go directly to its [maintained version and manifest](../../../../../MultiFlowDock_file/project/06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md#training-population).

## Engineering Document Owners

涉及新 holo 数据集的实验 apo 检索、PDBbind363/PoseBusters308 制作、官方 ligand instance、接触链/生物组装、导出结构到 AIDocking/PT、MOL2 恢复或覆盖率失败时，先读 `../../../../../MultiFlowDock_file/project/MultiFlowDock_Experimental_Apo_to_AIDocking_PT_Technical_Record.md`。它拥有本次流程提炼与查询导航；实时数量仍以 00 和真实产物为准，通用 PT 发布契约仍由 06 拥有。不要直接重跑专题内的历史 launcher。

| Knowledge | Canonical owner |
|---|---|
| Handoff and latest verified return to a job | [00 task table](../../../../../MultiFlowDock_file/project/00_PROJECT_NAV_AUDIT_CURRENT_STATE.md#task-entry) and the linked receipts. An archived next action is not a pending instruction. |
| Concise repository entry and handoff | `README.md` |
| Architecture, dataflow, forward/no-leak, module boundaries | `../../../../../MultiFlowDock_file/project/01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md` |
| Training modes, corruption, state construction, curriculum | `../../../../../MultiFlowDock_file/project/02_TRAINING_MODES_CORRUPTION_REPAIR.md` |
| Losses, parameters, configs, commands, resume semantics | `../../../../../MultiFlowDock_file/project/03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md` |
| Experiment history, superseded routes, durable decisions | `../../../../../MultiFlowDock_file/project/04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` |
| Metrics, diagnostics, dashboards, OOM, monitoring, recovery | `../../../../../MultiFlowDock_file/project/05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md` |
| PT/cache build, provenance, schema, validation, migration | `../../../../../MultiFlowDock_file/project/06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` |
| Cross-workstream V2 prebuild findings and readiness gate | `../../../../../MultiFlowDock_file/project/CoFlowDock_V2_Prebuild_Audit_Ledger.md` |
| Detailed forward, schedules, targets, and loss system design | `../../../../../MultiFlowDock_file/project/08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md` |
| Training policy and promotion by task | [Training guidance](../../../../../MultiFlowDock_file/project/coflowdock_training_guidance.md). Separate standing constraints from dated run decisions. |
| Instance-conditioned Trunk and final P | [SC53 Trunk](../../../../../MultiFlowDock_file/design/CoFlowDock_Trunk_SC53_架构与固定去噪训练设计_20261111.md) and the source named by the run |
| Historical Static Trunk migration design | `../../../../../MultiFlowDock_file/design/CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md` |
| Pocket-guided locator/refinement alignment | `../../../../../MultiFlowDock_file/design/CoFlowDock_pocket_guided_inference_and_refinement_training.md` |
| Full-DOF/local-physics/conservative-bias evidence gates | `../../../../../MultiFlowDock_file/design/CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md` |
| Affinity/NCI/confidence/interaction/reward state semantics | `../../../../../MultiFlowDock_file/design/CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` |
| Dashboard operation | `../../../../../MultiFlowDock_file/project/README_LIVE_DASHBOARD_GENREPAIR.md` |
| PT pipeline operation | `../../../../../MultiFlowDock_file/project/MultiFlowDock_PT_Pipeline_README.md` |

## Paper Document Owners

涉及 ligand/protein 联合评价、apo→holo 改善、侧链对称性、对齐、lDDT-PLI、结构有效性或跨模型比较时，先读 `../../../../../MultiFlowDock_file/design/MultiFlowDock_joint_evaluation_spec.md`（顶部本地修订优先），再按需读 `../../../../../MultiFlowDock_file/research/joint_flexible_docking_evaluation_knowledge.md` 与 `../../../../../MultiFlowDock_file/design/MultiFlowDock_joint_evaluation_implementation.md`。此路由不表示评价实现已经完成。

| Knowledge | Canonical owner |
|---|---|
| Contribution framing and claim boundaries | `../../../../../MultiFlowDock_file/paper/PAPER_Core_Ideas_Claim_Boundaries.md` |
| Reference knowledge on datasets, baseline fairness, leakage and evaluation; not an approved execution plan | `../../../../../MultiFlowDock_file/research/CoFlowDock_训练集_基线_公平比较_数据泄漏_评测设计_指导笔记.md` |
| Paper-facing architecture and Methods | `../../../../../MultiFlowDock_file/paper/PAPER_Forward_Network_Architecture_Methods.md` |
| Output taxonomy, NCI, energy, and clash wording | `../../../../../MultiFlowDock_file/paper/PAPER_Output_Taxonomy_NCI_Energy_Clash.md` |
| NCI, CoLDDT, and affinity method design | `../../../../../MultiFlowDock_file/paper/PAPER_NCI_CoLDDT_Affinity_Method_Design.md` |
| Confidence, reward, and RL bridge | `../../../../../MultiFlowDock_file/paper/PAPER_Confidence_Reward_RL_Integration_Design.md` |
| RL post-training research plan | `../../../../../MultiFlowDock_file/paper/PAPER_RL_Posttraining_Mainline.md` |

Paper documents do not own live engineering status.

## Skill Reference Owners

| Workflow | Reference |
|---|---|
| Code/config/schema edit and verification | [Editing protocol](code_editing_protocol.md) |
| Trunk and Dynamic FM training or evaluation | [Training diagnosis](training_diagnosis_protocol.md) |
| Historical locator, Strict Decoder and CoFlow metrics | [Legacy reproduction](legacy_training_diagnosis.md) |
| Paper wording and claim discipline | [Paper positioning](paper_positioning_protocol.md) |
| RL definition and post-training workflow | [RL protocol](rl_posttraining_protocol.md) |

Skill references contain reusable procedures, not current project state.

## Update Rules

Keep each fact with its owner. Follow [project-state updates](../../../../AGENTS.md#project-state-updates).
Update the task row when an event changes that job's handoff, even if a different
job wrote the receipt. Link the detailed record rather than copying its timeline.
Keep README and Skill references free of live progress. Resolve disagreements in
the owner after checking scope and dates; do not rewrite historical evidence.
