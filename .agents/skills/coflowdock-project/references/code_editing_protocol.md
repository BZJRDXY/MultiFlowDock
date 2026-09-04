# Code Editing Protocol

Default to checkpoint-compatible edits. The project has long-running checkpoints
and formal training states; avoid unnecessary `state_dict` shape changes.

## Before Editing

1. Read the relevant current docs.
2. Locate the real code path with `rg` / `rg --files`.
3. Inspect the current implementation before proposing a change.
4. State whether the edit touches:
   - loss
   - target construction
   - mask/schema/collate/data loading
   - model head / state_dict shape
   - monitoring/dashboard
   - training command/resume behavior
5. State checkpoint compatibility risk.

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

For CoFlow ligand torsion, preserve `current_geom`. Do not reintroduce legacy
sidecar torsion as formal training target. If modifying loss weights or masks,
log enough diagnostics to show effective weights, active counts, target scale,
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

After edits, provide commands appropriate to the risk level:

- syntax/import check for small changes;
- short smoke for training-path edits;
- cache audit for schema/data edits;
- dashboard one-shot render for monitoring edits;
- checkpoint load smoke for model-head changes.

## Rollback

Describe the minimal rollback path: revert edited files, disable new config
flags, or resume from the previous checkpoint/output directory. Never silently
overwrite clean caches or formal run directories.
