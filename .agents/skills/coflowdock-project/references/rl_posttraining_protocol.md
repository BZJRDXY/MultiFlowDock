# RL Post-Training Protocol

For a result, inspect the run's actual policy, committed updates and matched
control. The [historical FM plus reference comparison](../../../../../MultiFlowDock_file/evidence/rl_fm_reference_control_20261028/final_delivery/FM与RL_同更新数实际对照结果.md)
answers a specific incremental-benefit question, not whether RL works in general.
Use the [research plan](../../../../../MultiFlowDock_file/design/MultiFlowDock_RL_Posttraining_Overall_Experimental_Plan.md)
for proposals and the [paper framing](../../../../../MultiFlowDock_file/paper/PAPER_RL_Posttraining_Mainline.md)
for wording. Neither establishes an active job or permission to resume one.

## Goal

Optimize protein and ligand jointly. Preserve and improve ligand pose success,
actively improve apo-to-holo receptor backbone/chi recovery, reduce clashes and
improve interaction/energy plausibility under valid chemistry.

Do not reduce the task to ligand-only refinement or make protein merely a
fixed environment. Respect valid action masks; correct parts need not move.
A bounded RL study can use a validated training-reference reward. Run authorization and the generator compatibility boundary come from the applicable task contract.

## Minimum RL Definition

Establish state, action, policy, rollout, reward, credit assignment and
validation from actual executable/runtime evidence. Ranking, filtering,
teacher regression and reward-weighted FM alone do not establish RL.

Treat proposed controllers, adapters and policy objectives as designs. Changes
to the A100 generator remain subject to the [unchanged architecture, motions and full parameter inheritance](../../../../../MultiFlowDock_file/project/coflowdock_training_guidance.md#a100-continuation-hard-contract)
contract. No proposed architecture is an exception to it.

## Evidence Before And During A Bounded Run

1. Freeze source component, input/seed/pocket protocol and evaluation rules.
2. Verify ligand and protein action masks, raw versus physical frame variables,
   actual integration and geometry constraints.
3. Validate same-policy log-probability ratios and actual parameter/coordinate
   changes on applicable ligand and protein DOFs.
4. Keep holo/reference labels in training reward/evaluation only, outside policy
   observations, blind routing and inference-time selection.
5. Compare frozen generation, matched FM continuation and RL; assess stochastic
   and deterministic deployment separately.
6. Report raw generation, ranking and external postprocessing independently,
   with all failures, unknown applicability and compute costs.
7. Stop at the declared boundary and choose the next branch from evidence.

Only real training contracts determine active FM/CoFlow/ColdBridge objectives;
do not restore old target fields, branch gates or freeze rules from prior plans.

## Rewards And Quality

Use explicit ligand success/progress and positive receptor-recovery signals,
with topology-aware clashes and correct interaction recovery. Energy requires
defined chemistry, environment, parameters and units; it is not binding free
energy. A learned terminal scorer is optional and needs scope validation.

Reject reward gains obtained through pocket escape, unreasonable receptor
drift, suppressed necessary motion, fake contacts, changed chemical identity,
chain damage or silently excluded failures.

Use the joint evaluation specification for mapping, coordinate gauge,
symmetry, coverage and requested denominators. Do not infer generator benefit
from only reranking, only relaxation, reward increase or loss decrease.
