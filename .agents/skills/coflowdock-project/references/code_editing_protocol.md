# Code Editing Protocol

Use the following checks for the affected interfaces. The [A100 generator contract](../../../../../MultiFlowDock_file/project/coflowdock_training_guidance.md#a100-continuation-hard-contract) requires complete loading of the designated parameters and preserves the architecture and six motion definitions. The general migration guidance below applies to components whose task contract permits migration.

## Scope of the change

For documentation or rules only, follow changed links and exercise the entry
with a representative request. Check that existing anchors and independent
instructions still work. There is no model, data or training checklist for a
wording change. A read-only review needs no edits.

For code, trace the affected caller, its contract and the implementation. Check
only the relevant interfaces: loss or target, mask/schema/loader, model state,
monitoring, launch or resume. Explain any material change in behavior, checkpoint
interpretation or rollback. Keep trial code with the experiment until adopted.

## Shape / Checkpoint Rules

Preserve existing parameter shapes by default. If an architecture edit is
required, explicitly state:

```text
old checkpoint loadable? yes/no/shape_safe_only
resume_shape_safe needed? yes/no
new no-op config needed? yes/no
migration needed? yes/no
```

Prefer no-op defaults for new options so old checkpoints and current configs
continue to run.

## Target And Loss Edits

For CoFlow changes, preserve [both current-geometry targets](legacy_training_diagnosis.md#first-checks).
If modifying loss weights or masks, log effective weights, active counts, target scale,
prediction scale, and conflict damping.

For protein full-DOF edits, avoid learned gates that can silently close loss
paths unless explicitly tested. Log target/pred amplitude and gradient norms.

## Data / Schema Edits

When changing cache fields, collate, or sidecars, state whether PT caches need
to be rebuilt. If a new field is optional, provide fallback behavior and log
whether fallback was used.

## Monitoring Edits

Dashboard changes should preserve active-window views for sparse objectives.
Do not hide zero-heavy metrics; separate raw, active-only, and summary views.

## Verification

Exercise the operation the change could break, within the authorized scope.
For example:

- For an epoch-end export, use the real writer with a complete saved state and
  load the resulting inference component from an isolated destination.
- For a resume change, compare the next identities and committed update. If
  training is excluded, test loading and cursor calculation without an update;
  report what remains unverified. A successful import is not a recovered run.
- For cache changes test the affected schema and reader. For a dashboard, render
  a representative window. Match regression depth to the affected behavior.

## Rollback

Use the smallest reversible change. Compare with the pre-edit version and undo
only the intended edits, preserving later or unrelated work. A snapshot is a
reference, not permission to replace a working tree. For operational changes,
identify the compatible prior state and authorized recovery path; do not overwrite
clean caches or existing runs.
