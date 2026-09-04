# CoFlowDock Torsion StateFlow V3 Implementation

Last updated: 2026-07-13

## Status

The checkpoint-compatible implementation is present. Server handoff evidence
reports that the real-cache GPU smoke, corrective stage, and V3-focused
long5000 run completed, with a final candidate near step 818150. Those server
artifacts are not locally verified in this workspace, and the sign-probe gain
does not by itself validate closed-loop docking quality. The implementation is
therefore rollout-pending, not GPU-smoke-pending.

```text
multiflowdock/models/torsion_stateflow_v3.py
configs/train_coflowdock_torsion_stateflow_v3.yaml
tools/check_torsion_stateflow_v3_contract.py
tools/check_torsion_v3_optimizer_contract.py
tools/check_torsion_v3_loss_contract.py
tools/check_auto_resume_optimizer_contract.py
tools/run_torsion_v3_preflight.sh
scripts/audit_torsion_failure.py
```

The 2026-07-12 P0 hardening pass is merged. Fragment-axis features now use
rotation-invariant vector dot products rather than componentwise products.
Strict mode validates seed coordinates, directed torsion quads, torsion groups,
same-ligand membership, current-state force/vector shapes, and finite values.
The retired torsion readout is not evaluated when its prior mix is zero.

## Active Contract

V3 reads the current RDKit-convention signed dihedral, seed-relative phase,
oriented four-atom geometry, moving/fixed fragment features, pocket-conditioned
force/torque summaries, Static Trunk torsion context, and a same-ligand torsion
graph. It predicts an endpoint phase plus a bounded direct velocity residual.
The public generator output remains `theta_dot`.

The old `strict_se3_decoder.torsion_head` remains in `state_dict` for old
checkpoint loadability, but is frozen and does not control V3 output. The old
prior mix defaults to zero.

## Targets And Losses

Historical first-run contract: only clean `rdkit_torsion_sidecar_v0.2` roots
were permitted, and synthetic/index fallback were disabled. The balanced
curriculum only scales down real RDKit displacements while preserving sign; it
never fabricates a larger conformer displacement.

```text
final velocity SmoothL1
endpoint circular loss
endpoint-derived velocity SmoothL1
class-balanced sign BCE for |target| >= 5 degrees
log amplitude-ratio loss
symmetric paired-state velocity / antisymmetry / flip-margin losses
```

Paired states use endpoint-relative `+/- delta`. At late time, delta is reduced
when necessary so `delta / (1-t)` remains inside the decoder's representable
velocity range. This avoids impossible supervision.

## Schedule And Resume

```text
relative optimizer updates 0-499:
  V3 LR 3e-5; all other optimizer groups LR 0

relative optimizer updates >=500:
  V3 1e-5
  shared strict decoder 3e-7
  backbone 1e-7
  Static Fusion 6e-8
  Static Trunk and retired torsion paths frozen
```

LR zero is an execution freeze, not only a parameter-update freeze. Gradients
for zero-LR groups are cleared after every backward microstep and excluded from
global clipping/all-reduce diagnostics, so the V3-only warmup cannot be altered
by frozen-group gradients or Adam moments.

The initial migration from an old generator checkpoint deliberately uses fresh
optimizer/scaler state (`resume_load_optimizer=0`, `resume_load_scaler=0`). If
the auto-resume wrapper restarts from a checkpoint produced inside the current
V3 output directory, it overrides both flags to `1`, restoring the current V3
optimizer-group state and AMP state instead of silently restarting warmup.

The schedule origin is persisted in `torsion_v3_schedule_state.json` and in
V3 checkpoints. Old checkpoint migration permits missing keys only under:

```text
strict_se3_decoder.torsion_stateflow_v3.
```

Any other missing key, shape mismatch, or unexpected old key is fatal.

## Verification Gate

Run before training:

```bash
bash tools/run_torsion_v3_preflight.sh
```

The preflight covers the SE(3) contract, optimizer-group freeze/masking,
loss/endpoint consistency, and first-run versus same-run auto-resume semantics.

## First Warmup Evidence (2026-07-12)

The first clean-v0.2 V3-only run completed 500 optimizer updates without OOM,
NaN/Inf, synthetic targets, or catastrophic skips. Paired augmentation was
active on 118/500 updates (23.6%). External probes used identical records at
relative updates 200 and 500.

```text
metric                         update 200    update 500
sign_flip_rate                 0.1572        0.1832
both_correct_rate              0.0728        0.0734
antisymmetry_relative_error    0.9322        0.9085
phase_velocity_sign_flip_rate  0.1541        0.1991
```

This proves that V3 learns measurable signed-current-state sensitivity, but it
does not yet justify joint unfreezing. At update 500 the 20-degree sign-flip
rate was only 0.0680 and the 7+ torsion stratum remained weakest. The endpoint
prediction was still close to copying the current phase. The direct residual
was strictly positive across the probe records, grew from mean absolute 0.0599
to 0.1613, and reduced final sign-flip relative to endpoint-derived velocity
(0.1832 versus 0.1991). Therefore the historical corrective experiment used
`configs/train_coflowdock_torsion_stateflow_v3_corrective.yaml`: direct residual
mix zero, stronger/more frequent paired supervision, and 500 additional
V3-only updates before another external probe. This is an empirical corrective
test, not evidence that the direct branch is permanently unnecessary.

Corrective continuation must keep `resume_reset_epoch_counter=0`; setting it to
1 forces optimizer/scaler restoration off even when the corresponding resume
flags are enabled. A direct one-shot run may use `epochs_add=1`. Under the
auto-resume wrapper, pin the final epoch with `--fixed-end-epoch` because an
unbounded `epochs_add=1` can add another epoch after each restart. Keep the
Python package directory exactly lowercase as `multiflowdock/`; a capitalized
`MultiFlowDock/` package can appear to work on Windows but fails imports on a
case-sensitive Linux server.

## July 13 Handoff-Reported Long-Run Status

The handoff reports that the corrective run and subsequent V3-focused long run
completed, with matched-probe sign flip improving from 0.2653 at step 808700 to
0.3732 at the final roughly step-818150 checkpoint, while antisymmetry error
fell from 0.868 to 0.733. Small-angle response reportedly improved most at
10-20 degrees. These values have not been independently verified from a local
diagnostic pack in this workspace.

The reported recommended checkpoint is:

```text
/home/dataset-local/data_local/wuzheyu/outputs/
pocket_refine_torsionV3_long5000_from_step808700_2gpu23_run1/ckpt_epoch0.pt
```

The V3 final checkpoint subsequently warm-started the July 16 fixed-100 all-DOF
capacity branch. Matched fixed-state evidence showed torsion loss/cosine
improvement, but torsion amplitude calibration moved below one and complete
docking rollout remains untested. Promotion therefore still requires ligand
RMSD, torsion MAE/per-bond recovery, clash/strain, contact retention,
multi-torsion stability, cumulative drift, and unintended receptor motion.

Historical pre-long-run gate: before the reported corrective and long5000 runs,
the plan required a clean-root 200-step smoke with finite losses, no target
fallback, nonzero V3 gradients after zero-last startup, no retired-head
gradients, and paired augmentation near its configured rate. That smoke is not
the current promotion gate. The current sequence is a chi-only controlled audit,
then a standard matched closed-loop comparison that includes the V3 start and
fixed100 step5000/step15000 checkpoints.

Do not run sign probes inline inside a live DDP checkpoint save. Save the
milestone checkpoint, then run `scripts/audit_torsion_failure.py --mode
sign_probe` externally; inline rank-0 probing can make other ranks time out.
