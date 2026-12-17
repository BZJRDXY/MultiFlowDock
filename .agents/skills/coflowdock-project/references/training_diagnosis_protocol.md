# Training and Inference Diagnosis

Use the run's frozen implementation and effective configuration for a past result.
Use the current entry point for a question about current code. An A/B label has
meaning only within its experiment; identify the parent and what changed.

## Trunk

- In Global distinguish the threshold list from the two-route Broad workspace.
  Compare coverage and missed regions at comparable size or compute.
- In Joint evaluate the instance-conditioned final P on the agreed reference.
  Compare precision, recall, IoU and misses inside or outside Broad. Pair by UID,
  build and reference. If a reference changed, distinguish total scored from
  comparable pairs. A training panel measures in-population change, not transfer.
- A downstream benefit needs evidence that the predicted pocket and matching
  center actually reached the denoiser. A Trunk metric alone cannot show this.

## Base Dynamic FM

The base [trainer](../../../../scripts/train_dynamic_v2.py) conditions EquiformerV3
on the joint state, time and an explicit pocket. Trace [state construction](../../../../multiflowdock/dynamic_v2/state.py),
[velocity losses](../../../../multiflowdock/dynamic_v2/loss.py) or [rollout](../../../../multiflowdock/dynamic_v2/rollout.py)
as needed. For learning questions inspect effective objectives, masks, targets and
actual gradients or updates on the affected motions. Total loss or clipping alone
cannot establish learning. For generated errors distinguish seed/Apo, reachable
teacher, prediction on teacher states and autonomous rollout when available.

## Comparing results

Start from the saved candidates and the definition used in that run. Consult the
[joint evaluation spec](../../../../../MultiFlowDock_file/design/MultiFlowDock_joint_evaluation_spec.md)
where applicable. A rescore under new rules is a separate result. Match the
checks to the question:

- **Generalization:** separate systems from initial states per system, seen from
  held-out systems, and known-pocket from blind. Identify the actual success rule
  on the same candidate, failure counts and unavailable checks. Do not assemble
  a joint success from different candidates' best metrics.
- **Attribution:** pair UID, build, reference, initial state, seed and evaluation
  version where applicable. Compare against both the baseline and an equally
  trained control when isolating an added objective. Without that control, report
  the combined change. On small panels show gains and regressions by system; if
  one dominates, say whether the conclusion holds without it. Keep the full result.
- **Stage swaps:** name which model supplied the incoming state and which made
  the final decision. A replay, reference intervention, mixed route and single
  model rollout support different claims. Compare the same prefix to isolate a
  final change. Report extra weights or compute even if step count is unchanged.
- **Trajectory:** preserve atom identities, mappings and coordinate gauges across
  frames. Separate new, persistent, repaired and recurring events. Check what
  happened to ligand, receptor, interface and path on those same candidates.
  Give raw generation, deployable ranking, oracle selection and repair separate
  labels and denominators. A terminal gain is not proof of a better path.

## Closed-loop evidence

Verify which actions actually change coordinates, not just the output heads.
Before adding an unintegrated protein head or claiming full-DOF generation,
resolve coarse/full-resolution double counting, local/all-residue chi overlap,
frame/chi order, peptide continuity, Euler/Heun consistency, apo-only stable-core
selection and cumulative caps. Preserve raw frame variables and physical
coordinates separately. Do not assume `tools/infer_usfmdock_upperbound_trace_audit.py`
is production inference without evidence from the relevant entry point.

## Execution failures

Trace the failing operation and last complete artifact. Use the run's own OOM
and restart rules, not another job's exclusion list. Verify the affected
[operation](code_editing_protocol.md#verification) under the granted scope.

<a id="legacy-reproduction"></a>

## Branch-specific diagnostics

Use the [reproduction guide](legacy_training_diagnosis.md) only for a run using
the historical locator, Strict Decoder, CoFlow, ColdBridge, low-rank or weak-NCI
path. For RL or GeoFM, inspect that experiment's objective, rollout and matched
controls. For a terminal scorer, check candidate inputs, labels and ranking.
