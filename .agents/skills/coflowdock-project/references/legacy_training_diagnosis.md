# Historical Locator, Strict Decoder and CoFlow Reproduction

Use this reference when the frozen command and model select the historical branch named in a section. Names such as `p_anchor`, `p_res`, `protein_frame_apply_scope` and the old strict decoder refer to that implementation. The [diagnosis entry](training_diagnosis_protocol.md) covers the base Dynamic FM and current Trunk paths.

In the historical locator, the Static distogram supplied a deterministic residue/anchor route. The Dynamic backbone produced learned anchor and residue beliefs. Current pose, topology and configured budgets selected local context and chi masks. `protein_frame_apply_scope` controlled frame writeback. Call the compatibility-named lowrank head a domain-like coarse response unless the version being studied demonstrates a shared mode basis, domain assignment or low-rank factorization.

## Phase First

Before interpreting metrics, classify the run:

```text
base/full-DOF supervised
full-DOF supervised + weak NCI auxiliary activation/stabilization
Stage A BRSE3/e3nn decoder cold-start
Stage A3 gate-free strict continuation
CoLDDT confidence training
Affinity terminal-candidate ranking training
RL post-training
```

Do not infer the active phase from this protocol. Read the current run command,
`run_config_detailed.json`, checkpoint provenance, and current-state docs. In
particular, distinguish Static Trunk migration/pretraining, locator-only,
pocket-local full-DOF refinement, terminal Affinity, and terminal NCI runs.

This is supervised generator training. Do not call a run CoLDDT, Affinity, or
RL unless its command/logs prove those stages are active.
The old in-flow affinity head/loss path and generator flags have been removed.
If affinity labels appear in
logs, treat them as label coverage plumbing unless a redesigned terminal /
near-bound scorer is explicitly present. Dense affinity supervision on
arbitrary `x_t` states is not a valid Stage A objective.

## First Checks

1. Confirm all intended cache roots contribute samples.
2. Confirm resume/epoch/step semantics are continuous.
3. For a run that actually enables CoFlow, confirm `coflow_lig_tor_target_mode=current_geom` and `coflow_res_tr_target_mode=current_geom`.
4. Confirm OOM blacklist and auto-resume events are understood.
5. In Stage A, confirm CoFlow/CB losses are intentionally inactive rather than
   silently missing.
6. In Stage A, confirm affinity remains label plumbing only unless the run is
   explicitly using a redesigned terminal-scoring experiment.
7. Check active-window dashboard CSV/PNG files, not only raw zero-heavy logs.

## Stage A3 Strict Decoder Continuation

For a reproduction of the Stage A run, prioritize:

```text
strict decoder parameter/gradient norms
strict decoder output amplitudes for each active DOF
backbone load report / skipped decoder keys
interaction pair coverage and nonzero windows
FM pose and torsion active-window metrics
protein frame / lowrank / chi target and prediction amplitudes
OOM auto-resume state from an initially empty blacklist
```

The Stage A3 source contains strict decoder tensors. Confirm full strict
continuation, shape-safe load reporting, and preservation of the decoder on
auto-resume.

For suspected conservative bias, do not infer a global problem from early
pred/target ratios. After adequate training, use
`../../../../../MultiFlowDock_file/design/CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md` and require
direction, `alpha_opt`, basis reachability, target aggregation, and frozen
closed-loop scaling evidence before changing amplitude behavior. For local
physics, also require separate candidate-pair, atom micro-edge, passive-context,
and energy-teacher evidence.

## Ligand Translation

Look at `loss_t`, `cos_t`, `rel_t_err`, target scale, and whether translation
improves without driving ligand away from pocket/contact constraints.

## Ligand Rotation

Look at `loss_r`, `cos_r`, `rel_r_err`, rotation target magnitude, and whether
rotation remains noisy but finite. Rotation can improve slower than translation.

## Ligand Torsion

Prioritize:

```text
torsion_target_abs
torsion_pred_abs
torsion_amp_ratio
torsion_sign_acc
cos_th
rel_th_err
zero_bias
rdkit_valid_frac
torsion_active_timeseries.csv
```

Healthy torsion has nonzero active targets, nonzero predictions, no persistent
zero-bias collapse, and improving amplitude/sign/cos over active windows. Do not
trust total loss if torsion masks are sparse.

## CoFlow Ligand Torsion

When this objective is enabled, verify `current_geom` target consistency. Monitor:

```text
fm_cf_tor_cos
fm_cf_tor_sign_agree
fm_cf_tor_conflict_frac
coflow_lig_tor_teacher_scale
eff_w_coflow_lig_tor_adjusted
sidecar_geom_mae
```

`sidecar_geom_mae` is diagnostic. A remaining FM-CoFlow conflict after
`current_geom` is expected because they supervise different current states. Do
not respond by flipping signs.

## Weak NCI Auxiliary Phase

When weak NCI is enabled, inspect active windows rather than isolated zeros:

```text
inter_pos_pair_total
inter_pos_pair_matched
inter_pos_pair_coverage
inter_inst_coverage
ip, id, igd, iga, iga2, igo
inter_pair_cov
inter_inst_cov
```

Sparse zero windows are expected when a batch has no matched local interaction
pairs. Treat persistent zero coverage, zero NCI losses, and zero NCI gradients
across active windows as a wiring/label/sampling problem.

Do not equate these coverage values with interaction accuracy or atom-level
context coverage. The strict decoder can have active ligand-protein atom micro
edges while the ligand-atom/protein-residue candidate head misses sidecar
positive pairs. Direct `inter_inst_*` outputs are empty in strict candidate-pair
geometry mode, while matched instance labels can still supervise
`inter_pair_geom_*` losses.

Interaction sidecar labels should be interpreted as target-contact recovery or
native-compatible contact guidance. Do not call them factual current-state
interaction labels unless labels are computed from current geometry.

## Affinity / Candidate Scoring

Follow `../../../../../MultiFlowDock_file/design/CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`.

Affinity is not a normal current-state loss. The current generator has no active
affinity head; for a future redesigned affinity run, inspect:

```text
enable_affinity_labels
new scorer module/checkpoint identity
new scorer loss weights
affinity_label_n / affinity_label_frac
terminal or generated-final supervision mode
same-pair multi-candidate affinity variance
identity-only baseline comparison
```

If the run supervises every sampled `x_t` with the same experimental affinity
label, treat it as semantically unsafe and do not interpret improvements as
validated structure-conditioned affinity.

## Local Atom And Energy/Clash Audit

Keep three layers separate:

```text
weak-NCI candidate/instance coverage
ligand-protein atom micro-edge and force-context activity
passive physchem versus active energy-gradient loss
```

Before any energy weight is enabled, inspect soft repulsion separately from
overlap-only clash, record valid-site/pair counts, and compare translation,
rotation, torsion, and chi energy teachers with both model predictions and the
matching FM targets. Segment by noise/stage/clash severity and target magnitude.

Negative-gradient alignment is not proof against ligand escape. An energy smoke
is successful only if clash improves without worse pocket retention, contact
recovery, RMSD, stable-core drift, or trajectory monotonicity.

## Protein Side-Chain Chi

Look at active chi counts, valid masks, chi target scale, prediction scale,
gradient norms, and all-res/local split. Sparse chi zeros are not automatically
bad; active nonzero windows matter.

## Protein Residue-Frame Motion

Look at:

```text
fullres_res_tr target_abs / pred_abs
fullres_res_rot target_abs / pred_abs
coflow_res_tr/res_rot losses
residue-frame signed response coefficients and under-amplitude fraction
gradient norms
```

Small early prediction amplitude does not prove failure. Diagnose target scale,
pred/target ratio, over-regularization, gradient conflict, data distribution,
and closed-loop state mismatch before changing architecture.

## Low-Rank / Domain-Like Motion

Check low-rank target/pred amplitude, K mode activity, gradient norms, and
whether coarse receptor movement helps without causing stable-core drift.

## OOM / Blacklist / Resume

Inspect:

```text
run.log
auto_resume_events.jsonl
auto_oom_blacklist.txt
oom_events.csv
sample_exclude_events.csv
rank_trace*.log
```

OOM outliers are often sample/graph-size issues. Use auto-OOM exact resume and
keep exclusions explicit.

## Closed-Loop Validation

Run closed-loop validation when:

- teacher-forced losses improve but inference behavior is unclear;
- torsion appears alive in training but ligand conformer still freezes;
- protein full-DOF predictions remain under-amplified for long windows;
- changing loss weights could destabilize pose;
- a checkpoint is proposed as a new handoff point.

## Decision Rules

Continue training when targets are nonzero, gradients are finite, runtime is
healthy, and active metrics trend or remain stable.

Change loss when active targets exist but the corresponding prediction remains
persistently collapsed despite gradients and adequate data coverage.

Change data when failures are root-specific, recovered-cache-specific,
chemistry-specific, or dominated by read/sanitize/schema issues.

Change target/mask when self-consistency, valid masks, or current-state
alignment is wrong.

For a historical command, recover active losses and their original flag names from its frozen parser and recipe. These may include `w_trans`, `w_rot`, `w_torsion`, `w_torsion_amp` or `w_torsion_sign`. In a historical denoising curriculum that varied pose, torsion and pocket difficulty, changing one axis at a time supported attribution. Use the active task's generator contract for any new work.
