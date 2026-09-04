# CoFlowDock FM Torsion Target And Noise Semantics

Last verified: 2026-06-25

This document records the code-grounded meaning of the current
`c_rdkit_torsion_fullpose_repair` training mode, the ligand pose noise schedule,
and the distinction between seed conformers, projected poses, crystal endpoints,
and RDKit torsion sidecar conformer pools.

It is an engineering-state note, not a paper-facing method claim.

## Executive Summary

The current default ligand FM path is:

```text
endpoint = lig_atom_pos_crystal
s = 1 - t

lig_pos_t =
  crystal ligand
  -> apply s * torsion_delta
  -> optionally recenter after torsion
  -> apply s * rotation_delta around the endpoint ligand center
  -> apply s * translation_delta
```

The model is trained to predict the parameter-space velocity back toward the
endpoint:

```text
v_trans   target = -translation_delta / trans_scale
omega     target = -rotation_delta
theta_dot target = -torsion_delta
```

In `c_rdkit_torsion_fullpose_repair`, the endpoint remains
`lig_atom_pos_crystal`. RDKit torsion sidecar data only changes the ligand
torsion delta where valid. Translation and rotation deltas are still sampled by
the ordinary FM search/refine curriculum.

## Accuracy Audit Of Recent Explanations

The previous explanations are mostly correct, with two important precision
notes.

Correct:

```text
1. c_rdkit_torsion_fullpose_repair uses lig_atom_pos_crystal as the main ligand endpoint.
2. lig_atom_pos_proj is not the main endpoint in this mode.
3. lig_atom_pos_seed is a single selected seed conformer used by Static Trunk.
4. RDKit torsion sidecar conformer pool is separate from lig_atom_pos_seed.
5. RDKit sidecar conformers affect torsion target construction only.
6. Translation and rotation noise remain sampled FM noise.
7. t controls the current torsion noise amount through s = 1 - t.
8. The torsion velocity target is normally -torsion_delta, not -(1 - t) * torsion_delta.
```

Precision notes:

```text
1. The quoted search/refine/hard-refine proportions from base config are not
   always the effective proportions, because trainer runtime schedule can
   multiply p_refine and hard_refine_prob by refine_scale and hard_refine_scale.

2. Rotation and torsion clipping can reduce the effective delta and therefore
   the target magnitude. In code, clipping is applied to s * delta and the
   corresponding delta is recomputed from the clipped current displacement.
```

## Key Fields

### `lig_atom_pos_seed`

`lig_atom_pos_seed` is the selected ligand seed conformer stored in the cache.
It is used as the ligand coordinate input to the apo/seed-only Static Trunk.

It is not selected freshly during each training step.

Cache construction may generate a pool of seed candidates, but only one selected
seed conformer is saved as `lig_atom_pos_seed`. That selected seed is not
necessarily the first conformer. The cache builder chooses it by RDKit/ETKDG
generation, energy filtering, rigid RMSD, and quick projection scoring.

Relevant code:

```text
scripts/build_coflowdock_apo2mol_cache.py
  choose_seed_mol(...)
  lig["lig_atom_pos_seed"] = selected conformer coordinates

multiflowdock/supervision/project_gt.py
  generate_rdkit_seed(...)
  _pick_best_seed_from_pool(...)
```

### `lig_atom_pos_crystal`

`lig_atom_pos_crystal` is the bound/crystal ligand coordinate endpoint in the
apo-aligned protein frame. In the current `c_rdkit_torsion_fullpose_repair`
mode, this is the main ligand endpoint used to construct `lig_pos_t` and the
FM pose targets.

Relevant code:

```text
multiflowdock/train/trainer_se3torsion_fm.py
  _select_lig_pos_gt(...)
```

### `lig_atom_pos_proj`

`lig_atom_pos_proj` is a projected, seed-reachable pose:

```text
selected seed conformer
  + rigid transform
  + torsion adjustment
  -> approximate crystal pose on the seed SE(3)+torsion manifold
```

It is useful for projection diagnostics and other training modes, especially
`a_proj`. It is not the main endpoint for the current `c_rdkit...` mode.

Relevant code:

```text
scripts/build_coflowdock_apo2mol_cache.py
  project_crystal_to_reachable(...)
  lig["lig_atom_pos_proj"] = proj["coords_proj"]
```

### RDKit Torsion Sidecar Conformer Pool

The RDKit torsion sidecar is separate from Static Trunk input. For each complex,
it may contain multiple RDKit conformers, but it stores torsion angle matrices,
not a second Static Trunk ligand coordinate input:

```text
theta_crystal_rad      [T]
theta_rdkit_pool_rad   [K, T]
theta_valid_mask       [K, T]
conf_energy            [K]
conf_weight            [K]
rotatable_bonds
torsion_dihedral_quads
```

Here:

```text
K = number of kept RDKit conformers
T = number of rotatable torsions
```

These sidecar conformers are used only to build ligand torsion deltas for
training. They are not the `lig_atom_pos_seed` conformer and are not passed to
Static Trunk forward.

Relevant code:

```text
scripts/build_rdkit_torsion_sidecar.py
  theta_rdkit_pool_rad
  theta_valid_mask

multiflowdock/data/collate.py
  sidecar_rdkit_theta_crystal
  sidecar_rdkit_theta_pool
  sidecar_rdkit_theta_valid_mask
```

## What `c_rdkit_torsion_fullpose_repair` Does

The mode name can be read as:

```text
c:
  crystal endpoint mode

rdkit_torsion_fullpose_repair:
  use RDKit sidecar torsion deltas as hard overrides for valid torsions,
  so the internal ligand path starts from an RDKit-like conformer and flows
  back toward the crystal/bound conformer.
```

The endpoint selection is:

```text
lig_pos_gt_sel = lig_atom_pos_crystal
```

The torsion target repair builds:

```text
delta_j = wrap(theta_rdkit[k, j] - theta_crystal[j])
```

for matched and valid torsions. Then the FM batch uses:

```text
dtheta0[j] = delta_j
theta_dot_target[j] = -dtheta0[j]
```

If a torsion is not valid in the sidecar, the code does not silently train it
as zero. With the default safe fallback, invalid RDKit torsions keep the
synthetic torsion delta. If synthetic fallback is disabled, invalid torsions can
be masked out of the main torsion loss.

Validity is schema-aware. A torsion is RDKit-valid only if:

```text
1. graph rotatable bond / dihedral schema can be matched to sidecar schema
2. crystal torsion angle is valid
3. selected RDKit conformer torsion angle is valid
4. delta is finite
```

Relevant code:

```text
multiflowdock/train/trainer_se3torsion_fm.py
  _build_rdkit_torsion_fullpose_delta_v2(...)
```

## RDKit Conformer Sampling

The current base config uses:

```text
rdkit_conf_sample_mode: mixed_hard_delta
rdkit_hard_frac: 0.50
rdkit_hard_topk: 3
rdkit_hard_min_delta_deg: 20.0
```

For a complex with `K` sidecar conformers, each training occurrence can choose a
different conformer. Under `mixed_hard_delta`:

```text
with probability rdkit_hard_frac:
  pick uniformly from top-k conformers with the largest valid torsion-delta score,
  subject to rdkit_hard_min_delta_deg

otherwise:
  sample by conf_weight, or fall back to uniform if weights are unavailable
```

Modes have different behavior:

```text
weighted:
  weighted random sampling by conf_weight

uniform:
  uniform random sampling

lowest_energy:
  deterministic lowest-energy conformer, when energies are valid

hard_delta:
  random among top hard conformers

mixed_hard_delta:
  mixture of hard_delta and weighted/uniform fallback
```

This sampling affects only `dtheta0` for torsion target construction.

## Ligand Noise Schedule

The ligand path uses:

```text
s = 1 - t
```

For torsion:

```text
angles = s[torsion_batch] * dtheta0
theta_dot = -dtheta0
```

For rotation:

```text
aa = s * w0
omega = -w0
```

For translation:

```text
lig_pos_t += s * dt0
v_trans = -dt0 / trans_scale
```

Current base config:

```text
train_mode: c_rdkit_torsion_fullpose_repair
dof_schedule_enable: 1

p_refine: 0.75
t_search_lo: 0.02
t_search_hi: 0.60
t_refine_lo: 0.25
t_refine_hi: 0.85

hard_refine_enable: 1
hard_refine_prob: 0.35
hard_refine_t_lo: 0.28
hard_refine_t_hi: 0.68
```

Base interpretation before runtime schedule scaling:

```text
search:
  t sampled uniformly from [0.02, 0.60]

refine:
  t sampled uniformly from [0.25, 0.85]

hard-refine:
  sampled only inside refine samples
  t sampled uniformly from [0.28, 0.68]
```

Runtime schedule caveat:

```text
effective p_refine =
  p_refine * dof_schedule.refine_scale

effective hard_refine_prob =
  hard_refine_prob * dof_schedule.hard_refine_scale
```

Therefore the nominal `25% search / 75% refine / 26.25% hard-refine overall`
statement is only valid when the schedule scales have ramped to 1.0 and no CLI
override changed these fields. The actual run should be read from logs/metrics:

```text
eff_p_refine
eff_hard_refine_prob
dof_refine_scale
dof_hard_refine_scale
```

Relevant code:

```text
multiflowdock/fm/se3torsion_fm.py
  _sample_t_mixed(...)
  make_batch(...)

multiflowdock/train/trainer_se3torsion_fm.py
  dof_schedule
  fm_runtime_cfg_overrides
```

## Translation, Rotation, And Torsion Details

### Translation

RDKit conformer sampling does not affect translation.

Search translation:

```text
80% anchor-based sampling around protein anchors
20% global sampling from the protein bounding box
```

Refine translation:

```text
60% local Gaussian around the endpoint ligand centroid
40% near-GT top-k anchor plus jitter
```

Hard-refine translation:

```text
near-pocket shell with radius roughly [2.0, 5.5] Angstrom before scaling by s
```

### Rotation

RDKit conformer sampling does not affect rotation.

Base config:

```text
search rot sigma: 0.55 rad
refine rot sigma: 1.15 rad
hard-refine rot sigma: 1.25 rad
```

Hard-refine may also create large orientation flips. Rotation displacement is
applied as:

```text
aa = s * w0
```

Default rotation clipping:

```text
rot_deg_clip = 90 degrees
```

If clipping activates, the effective `w0` and therefore `omega` target are
recomputed from the clipped displacement.

### Torsion

In ordinary synthetic sampling:

```text
search:
  95% local torsion noise in about +/-35 degrees
  5% global torsion noise in about +/-180 degrees

refine:
  90% local torsion noise in about +/-105 degrees
  10% global torsion noise in about +/-180 degrees

hard-refine:
  local torsion range about +/-120 degrees
```

In `c_rdkit_torsion_fullpose_repair`, valid RDKit sidecar deltas override these
synthetic torsion deltas. Invalid sidecar torsions keep synthetic deltas by
default.

Default torsion clipping:

```text
torsion_deg_clip = 75 degrees
```

Clipping is applied to:

```text
angles = s * dtheta0
```

If clipping activates, the effective `dtheta0` and therefore `theta_dot` target
are recomputed from the clipped displacement.

## Order Of Ligand State Construction

The current `lig_pos_t` is constructed in this order:

```text
1. clone lig_pos_gt_sel, normally lig_atom_pos_crystal
2. apply torsions by angles = s * dtheta0
3. optionally recenter ligand after torsion
4. compute endpoint ligand center from lig_pos_gt_sel
5. apply rotation by aa = s * w0 around the endpoint center
6. apply translation by s * dt0
```

This means RDKit sidecar torsion affects the ligand internal conformation before
the rigid-body rotation and translation are applied.

## Protein Current-State Path

This is separate from ligand `c_rdkit...` torsion repair.

The full-residue protein path, when enabled, is not sampled like ligand rigid
noise. It attaches an apo-to-holo sidecar path:

```text
prot_res_pos_t = apo_res_pos + t * target_res_tr
res_tr_dot_target = target_res_tr
res_rot_dot_target = target_res_rot
```

Default extra random residue-position noise is:

```text
fm_protein_fullres_path_noise_std = 0.0
```

Protein side-chain chi has its own stochastic corruption. It samples chi noise
for valid/active chi slots, and whether chi noise is enabled is controlled by
the noise level `s = 1 - t`.

Relevant code:

```text
multiflowdock/train/trainer_se3torsion_fm.py
  _attach_fm_protein_fullres_path(...)

multiflowdock/fm/se3torsion_fm.py
  _sample_chi_delta(...)
```

## Static Trunk Boundary

Static Trunk does not use the FM noise schedule.

Static Trunk forward input:

```text
apo protein
ligand graph/features
lig_atom_pos_seed
```

Static Trunk must not use:

```text
lig_pos_t
t
current protein-ligand cross geometry
holo labels as forward inputs
```

Static losses are endpoint-derived and are constructed after forward. The main
dynamic FM corruption schedule belongs to Dynamic StateFlow, not Static Trunk.

## What To Check In Logs

Use these log lines and metrics to confirm the actual run, because CLI/config
overrides may change defaults:

```text
[DETAIL][MODE]
  train_mode
  proj_rmsd_max

[DETAIL][RDKIT]
  use_rdkit_torsion_sidecar
  conf_mode
  hard_frac
  hard_topk
  hard_min_delta_deg

[DETAIL][TORSION_TARGET_REPAIR]
  enable
  safe_fallback
  per_torsion_fallback
  allow_synthetic
  loss_valid_mask

[DETAIL][HARD_REFINE]
  enable
  prob
  t range
  trans shell
  rot_sigma
  torsion_deg

[DETAIL][RDKIT_STEP]
  rdkit_valid_n
  rdkit_invalid_n
  rdkit_valid_frac
  fallback_synthetic
  fallback_synth_frac

metrics / metrics_detail:
  eff_p_refine
  eff_hard_refine_prob
  dof_refine_scale
  dof_hard_refine_scale
  rdkit_fullpose_valid_frac
  rdkit_fullpose_fallback_synthetic
  torsion_target_rdkit_n
  torsion_target_synthetic_n
  torsion_target_invalid_n
```

## Short Answer For Future Reference

The current `c_rdkit_torsion_fullpose_repair` mode means:

```text
Use crystal ligand coordinates as the endpoint.
Construct x_t by applying t-scaled torsion, rotation, and translation deltas.
For torsion only, prefer RDKit sidecar conformer-pool deltas when schema-valid.
Keep synthetic torsion deltas when RDKit sidecar labels are invalid.
Train translation and rotation with the ordinary FM search/refine noise.
Train torsion with theta_dot = -effective_dtheta0 after fallback and clipping.
Do not confuse RDKit sidecar conformers with the Static Trunk seed conformer.
```

## Torsion Target Failure Audit

Use `scripts/audit_torsion_failure.py` before changing the torsion architecture
after a direction/sign plateau.

The audit must load `train_config_full` from the matching
`run_config_detailed.json`. Checkpoint `cfg` is compact metadata and is only a
cross-check. Never silently fall back to `TrainConfig` defaults for target
semantics.

For one torsion `k`, the formal schema check starts from the selected endpoint,
replays only the actual applied angle
`(1-t) * (-theta_dot_target[k])`, measures the resulting quad angle, and compares
the measured recovery velocity with `theta_dot_target[k]`. This single-torsion
replay isolates axis/group/quad/target consistency.

Do not require the same equality from a state in which every torsion was applied.
An upstream or downstream torsion can also change the measured `i-a-b-j`
dihedral. The full-state residual is useful for quantifying multi-torsion
coupling, but it is not the pass/fail schema metric.

For a `+/-delta` sign probe, derive the expected recovery direction from the
actual measured angle:

```text
measured_delta = wrap(phi_state - phi_endpoint)
expected_velocity = wrap(phi_endpoint - phi_state) / (1 - t)
```

This catches group/axis orientation mistakes without assuming that a positive
Rodrigues rotation necessarily increases the stored quad angle.

For an independent sidecar check, compare the crystal-coordinate graph quad
angle with the matched `sidecar_rdkit_theta_crystal`. Report the evaluable
count, match rate, and wrapped MAE. This validates sidecar/graph angle
conventions independently of replaying a target-derived rotation.
