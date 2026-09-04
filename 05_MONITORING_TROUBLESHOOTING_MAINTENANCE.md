# 05 Monitoring, Stability, And Troubleshooting

## Local Git version control

Initialized on 2026-09-04 in the desktop project `G:/桌面/MultiFlowDock`,
with branch `main`. The initial commit captures the current working project,
not a reconstruction of earlier ZIP/run history or a claim of new test results.
GitHub remote `origin` is the private repository
`https://github.com/BZJRDXY/MultiFlowDock.git`, created at the owner's request
on 2026-09-04. Branch `main` and baseline tag `baseline-20260904` are synchronized
there. No server-side checkout was created or changed by this desktop setup.

Track source, configs, canonical documents, project skills and small test
fixtures. `.gitignore` excludes runtime caches, datasets, weights/checkpoints,
logs, archives and credentials; ignored files are not deleted or backed up by
Git. Protected dataset/checkpoint storage rules remain unchanged. `.gitattributes`
disables automatic newline conversion to preserve hash-sensitive file bytes.

Normal inspection: `git status --short`, `git diff`, `git log --oneline -5`.
Before committing, inspect staged changes with `git diff --cached --stat` and
`git diff --cached`; make scoped commits with meaningful messages. Record
`git rev-parse HEAD` with future formal run provenance, together with dirty-tree
status and the existing code/config/artifact hashes. A commit ID alone does not
prove that uncommitted changes were absent during execution.

Do not force-add datasets/checkpoints, rewrite published history, or use hard
reset/clean as a cleanup method. This local repository is not an off-device
backup of datasets or checkpoints. The private GitHub remote backs up committed
source history only; making it public or sharing access requires a separate
owner request.

## Canonical server resource profile

Last measured: 2026-09-04 from
`server_full_pt_v2_resource_diagnostic_20260904_120348.txt` supplied by the
user. Treat hardware and cgroup limits below as the current default server
profile. Treat free memory, free disk and process occupancy as a point-in-time
snapshot that must be checked again before a long build or training run.

```text
Host CPU view:       128 logical CPUs
CPU hardware:        2 sockets x 32 cores x 2 threads
CPU model:           Intel Xeon Platinum 8358 @ 2.60 GHz
Container CPU quota: 4,800,000 / 100,000 = 48 CPU cores
Container cpuset:    0-127

Host memory view:    2.0 TiB
Container memory:    515,396,075,520 bytes = 480 GiB
Swap:                none

GPU:                 4 x NVIDIA A100-SXM4-80GB
Physical indices:    0,1,2,3
Interconnect:        NV12 among all four GPUs
Compute capability:  8.0
Driver:              580.65.06
PyTorch:             2.5.1+cu121
cuDNN:               9.1.0
BF16:                supported

Dataset filesystem:  /dev/nvme0n1, XFS, local NVMe-backed mount
Mount:               /home/dataset-local/data_local
Capacity snapshot:   4.0 TB total, 2.6 TB used, 1.4 TB available
Inode snapshot:      1% used

Python:              3.10.19
RDKit:               2025.09.4
Biopython:           1.86
gemmi:               0.7.4
NumPy:               2.2.6
```

Operational interpretation:

- `nproc=128` is not the schedulable CPU budget. Use the cgroup quota of 48
  cores when choosing worker counts. The established data-audit default of 24
  single-threaded workers fits this budget.
- Four A100s are visible to PyTorch. GPU indices are physical only while
  `CUDA_VISIBLE_DEVICES` is unset; when it is set, programs see a remapped
  local index space. Record both physical assignment and environment mapping.
- The PT V2 builder is currently one sequential sample loop with one resident
  ESM owner per PT root. Two independent formal roots may safely run in
  parallel on two GPUs. Do not make multiple processes write one PT root merely
  to occupy all four GPUs; no validated shard/merge publication contract exists.
- The server has no swap. Keep bounded worker queues and avoid multiplying
  large in-memory protein/ESM payloads across the 48-core quota.
- The high open-file limit (1,048,576), unlimited process/locked-memory limits,
  local XFS/NVMe storage and inode headroom are suitable for PT publication.
  Disk availability must still be rechecked before every full build.
- On the measured snapshot all four GPUs were idle and no Data V2 builder,
  audit or training process was active. This is not a persistent reservation.

Shell/path safety: the diagnostic was invoked while the shell's physical CWD
was the trashed historical directory
`/home/dataset-local/data_local/.Trash-1000/files/MultiFlowDock`, although the
real project existed at
`/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock`. Every formal
command must first `cd /home`, then enter and verify the latter absolute path.
Never infer the active source tree from the visible shell prompt alone.

The measured ESM checkpoint was
`/home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt`
with SHA256
`ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c`.
Rehash it when its path, file timestamp or storage source changes.

## Static V6 read-only key-diagnostic snapshot

Use `scripts/package_static_v6_training_keydiag.py` to snapshot a live V6
smoke/formal run without stopping training or copying checkpoint payloads. It
copies bounded top-level text artifacts, preserves raw JSONL snapshots, emits
valid-row-only JSONL plus numeric summaries, reads one atomic latest checkpoint
for metadata, records code hashes and scoped runtime state, and publishes a
timestamped `.tar.gz` plus `.sha256` under the project output root. Source run
directories are read-only; a manifest marks files that changed while copied.
The optional `--source-outdir` adds the predecessor run as cross-run context
without copying checkpoint payloads. FRONT launch validation accepts the formal
2-GPU or 4-GPU contracts only when the effective global batch remains four. For
a world-size-transition run such as completed E2 -> terminal E3, the expected
number of complete epoch summaries in the new directory is computed as
`formal_full_dataset_epochs - resume_epoch_override`; it must not be
mistakenly compared with the terminal epoch number itself.

## Static V6 Residue-Pocket Monitoring

Current V6b selector-alignment rows record five raw losses: `static_distance`,
`static_pocket_retrieval`, `static_pocket_local_rank`,
`static_pocket_calibration`, and `static_pf_selector_rank`. The fifth term is
parameter-free and uses the exact PF proximity score consumed by atom-wise
Sparse Top-k selection. Legacy V6 rows still contain only the first four. Core
quality metrics are:

```text
static_pocket_nonfinite_score_frac
static_pocket_route_ap_exact/strict
static_pocket_local_ap_exact/strict
static_pocket_final_ap_exact/strict
static_pocket_{best,worst,positive_p10,p25,p50}_far_gap_mean
static_pocket_{best,worst,positive_p10,p25,p50}_beats_far_frac
static_pocket_broad_res_mean
static_pocket_broad_recall_macro/micro
static_pocket_top{16,24,32,48,64,96}_{precision,recall,f1}_macro
static_pocket_top{...}_strict_{precision,recall,f1}_macro
static_pocket_top{...}_core_recall
static_pocket_top{...}_far_pred_frac
static_pf_selector_rank_{loss_raw,violation_frac,gap_mean}
static_pf_selector_rank_{hard_positive,hard_negative}_score_mean
static_pf_selector_rank_{valid_complex_n,valid_atom_n,comparison_n}
```

Sparse selection is also described directly against the same heavy-atom
`<6 A` pocket label:

```text
static_sparse_pair_mean
static_sparse_unique_res_mean
static_sparse_unique_mapped_res_mean
static_sparse_unique_pocket_res_mean
static_sparse_res_mapping_coverage
static_sparse_pocket_res_precision
static_sparse_pocket_res_recall
static_sparse_pair_mapping_coverage
static_sparse_pair_pocket_res_frac
static_pf_to_sparse_ca_near_{4p5,6A}_retention_macro/micro
static_sparse_ca_near_{4p5,6A}_res_recall_macro/micro
static_sparse_heavy_only_res_recall_macro/micro
static_sparse_union_res_recall_macro/micro
static_sparse_union_res_precision_evaluable_macro/micro
static_sparse_union_res_precision_all_selected_macro/micro
static_sparse_unknown_{res,pair}_frac_macro/micro
static_sparse_true_far_{res,pair}_frac_mapped_macro/micro
```

`unique_res_mean` counts distinct protein residues touched by at least one
selected ligand-atom x residue Sparse pair. `unique_pocket_res_mean` counts the
subset whose mapped protein heavy atoms lie within `<6 A` of a holo ligand
heavy atom. Precision uses only mapped selected residues; recall divides by all
mapped heavy-atom pocket residues in the evaluable complex. `pair_pocket_res_frac`
is the fraction of mapped selected pairs whose residue is a true pocket
residue; it is not the fraction of pair representative-point distances below
6 A. `union_res_precision_evaluable` excludes selected residues without a
Global-C-alpha or mapped-heavy label, while
`union_res_precision_all_selected` conservatively counts every selected
residue in the denominator. `unknown_res/pair_frac` reports the omitted
fraction explicitly. The true-far pollution fields are suffixed `mapped`
because heavy-atom far status cannot be assigned to unmapped residues. Legacy
unsuffixed keys remain compatibility aliases only. Always inspect the two
Sparse mapping-coverage fields and unknown fractions before interpreting
precision, recall, pair fraction, or far pollution.

The C-alpha unique-residue denominator is the complete all-protein target, so
it exposes misses introduced by Broad. PF-to-Sparse pair retention is instead
conditional on the Broad Pairformer map. Heavy-only recovery means mapped
heavy-atom pocket-positive but not C-alpha-near at 6 A. True-far pollution
requires both C-alpha and mapped heavy-atom distance to be at least 10 A.

Always read recall together with predicted residue count/precision. A wide
Broad set can have high recall without being an accurate pocket. `exact`
metrics treat the 6-10 A shell as nonpositive and therefore penalize selecting
it; `strict` metrics exclude shell and compare positives only with >=10 A far
residues. Neither should be reported without its suffix.

Compare Route AP with Final AP for end-to-end gain, and Broad-only Local AP for
PF/Sparse ranking conditioned on the same Broad set. Final AP alone cannot
attribute improvement to Global retrieval or Local refinement. Best-positive
gap is only a detectability statistic; worst/P10/P25 gaps are required when the
claim is that the pocket is recovered without omissions. Any nonzero
`static_pocket_nonfinite_score_frac` is a metric/forward anomaly to inspect,
not a valid low-AP sample. Do not mix V5 Anchor rows with V6 residue rows.

The Local losses are not gradient-isolated from Global. During the V6 probe,
monitor Global/PF/Sparse distance MAE, Route AP, Broad recall, Local AP, and
periodic loss-wise gradient cosine. Only a measured conflict/regression can
justify detaching Global inputs.

The current `scripts/train_timed_gpu_transition.py` embeds the historical V5
Static Anchor loss contract and is not V6-compatible. Record this as deferred
orchestration migration; do not use it for a V6 run until its self-test and
command contract are updated.

Likewise, `scripts/live_plot_static_trunk_v5.py` is a historical V5 Anchor
dashboard. V6 truth is the raw `metrics*.jsonl` fields listed above until a
separate residue-pocket dashboard is implemented; blank/legacy Anchor panels
must not be interpreted as V6 failure.

## Server Output-Path Rule

All logs, diagnostics, temporary ID files, hash lists, invalid-ID reports,
audit JSON, builder state, and training outputs produced by project commands
must be written under:

```text
/home/dataset-local/data_local/wuzheyu/
```

Use a timestamped task directory below
`/home/dataset-local/data_local/wuzheyu/outputs/` by default. Do not use
`/tmp`, `/home`, or a global system temporary directory for project artifacts.

## Timed GPU World-Size Transition

`scripts/train_timed_gpu_transition.py` composes the maintained
`train_auto_oom_resume.py` wrapper for an absolute-time GPU transition. It
resumes an existing output on phase-A GPUs, writes the normal trainer
`graceful_stop_file` at the deadline, validates the resulting full checkpoint,
translates the consumed global-sample-slot offset to the phase-B world size,
and resumes optimizer/scaler/counters in a new output directory.

The intended 4-to-2 Static use keeps effective batch unchanged by using:

```text
phase A: world_size=4, batch_size=1, grad_accum_steps=1
phase B: world_size=2, batch_size=1, grad_accum_steps=2
```

The controller writes:

```text
transition_controller.log
transition_events.jsonl
transition_state.json
world_transition_manifest.json
```

It does not change model/loss/PT/checkpoint schemas. It requires a regular
checkpoint containing optimizer state and exact intra-epoch metadata. It
inherits the current blacklist and keeps `save_latest_every_steps=1`.

Important limitation: `StaticCostBalancedDistributedSampler` forms and shuffles
groups using the active `world_size`. A mid-epoch 4-to-2 transition therefore
preserves the number of consumed global sample slots, optimizer and schedule
counters, but it is not sample-identity-exact within the transition epoch.
The manifest records
`sample_identity_exact_within_transition_epoch=false`; do not describe it as a
zero-replay/zero-skip sample continuation. Epoch-boundary transitions do not
have this ambiguity.

## 2026-07-27 Stage-Aware Audit Checklist

### Stopped graph-seed Static V5 baseline / pending clean-seed run

No current static-training blocker is confirmed. Keep the run active and retain
multiple step/epoch candidates. Promotion must use one immutable heldout
manifest and report:

```text
Global / Pairformer / Sparse distogram CE and expected-distance MAE
Top-1 and Top-5 pocket hit
Top-1 DCC
route residue recall20
bad-pocket fraction
pass0 -> final recycle rescue and harm
fixed-manifest generalization
one real closed-loop docking evaluation driven by the predicted pocket
```

`grad_clip_fraction=100%` is not by itself evidence that the model cannot
learn. Before changing clipping, collect per-loss and per-parameter-group
pre-clip norms, gradient cosine, AdamW update/weight ratios, and a controlled
clipping A/B. Likewise, center/rank objectives are explicitly active; diagnose
competition rather than assuming they are invalid.

For the sparse-unmatched hypothesis, record matched versus unmatched
`sparse_condition` norms, `sparse_pair_adapter(zeros)` norm, final canonical
output differences before/after masking, downstream belief/DOF differences,
and effects on an old Fusion checkpoint. Do not apply a `sparse_match`
multiplier from static inspection alone.

### Closed-loop promotion preflight

Before using a V5 candidate for docking promotion:

- verify Static ESM is actually present at the model call;
- require apo residue coordinates and fail fast if absent;
- disable all holo-derived stable-core masks in blind mode;
- distinguish oracle true-RMSD upper-bound selection from model-ranked blind
  selection;
- report which DOFs are proposed and which are actually written to
  coordinates.

`tools/infer_usfmdock_upperbound_trace_audit.py` is currently an
upper-bound/trace audit tool, not established production inference. It applies
ligand translation/rotation/torsion, local chi, and scope-limited residue-frame
updates. It does not apply all-residue chi or the domain-like coarse response
updates. Therefore it cannot validate a complete full-DOF claim.

### Protein integration acceptance

A future integration experiment must separately monitor:

```text
coarse and fullres common-motion overlap
local/all-res chi index overlap and de-duplication
frame-before-chi versus chi-before-frame behavior
peptide bond length/angle and chain-break statistics
Euler versus Heun matched-step behavior for every protein DOF
apo-only stable-core coverage
per-residue and cumulative displacement caps
```

The absence of an explicit continuity contract is confirmed; the magnitude of
actual peptide damage remains experiment-dependent.

Last updated: 2026-07-16

## 1. Monitoring Goal

The current project phase is a controlled chi diagnosis plus construction of a
standard matched closed-loop evaluation path. The completed fixed-100 run
showed one-step learning for torsion, protein frames, and low-rank motion, while
local chi stayed flat. The eight questions below are the locator-stage
monitoring checklist retained for future locator-specific work; they are not
the current global action:

1. Is the run technically healthy?
2. Are the intended trainable modules exactly `static_trunk.*`,
   `static_fusion.route_res_adapter.*`,
   `static_fusion.route_anchor_adapter.*`, and `backbone.*` in default
   locator-only mode? Full `static_fusion.*` should only be trainable when
   `pocket_locator_only_forward=0` or another forward path really uses the
   Fusion projector/token/pair adapters.
3. Does Static Trunk anchor routing locate the pocket
   (`static_anchor_topK_hit`, `static_anchor_dcc_mean`, DCC<4/6/8)?
4. Does dynamic backbone belief recover the pocket from true/pred/wrong/far
   states (`belief_anchor_*`, `belief_res_recall*`)?
5. Does the backbone message context actually include the true pocket
   neighborhood under the current noise/mode (`bb_anchor_cover6`,
   `bb_res_cover`, `bb_contact_res_cover`, plus `bb_high/mid/low_*` and
   `bb_mode_true/pred/wrong/far_*` buckets)?
6. Does wrong/far static consistency activate when configured
   (`belief_static_consistency_kl`, `belief_static_consistency_wrong_n`,
   `belief_static_consistency_far_n`)?
7. Does the sampler actually cover all locator state families
   (`locator_mode_true_pocket`, `locator_mode_pred_pocket`,
   `locator_mode_wrong_pocket`, `locator_mode_far_global`)?
8. If optional step2 recenter is enabled, does every rank take the same branch?
   Current code synchronizes this flag across ranks; a `BROADCAST` versus
   `ALLREDUCE` NCCL mismatch usually means a rank-divergent conditional branch,
   not a pocket-quality failure.

Total loss alone is not enough.

Interpretation rule for locator diagnostics:

```text
static_anchor_* good, bb_* low      -> dynamic context/route coverage problem
bb_* high, belief_* poor            -> backbone belief/loss calibration problem
belief_* good, later DOF poor       -> pocket-internal refinement problem
```

`bb_*` is computed after forward from debug-selected indices and holo labels in
the trainer only. It does not feed labels into the model. It currently describes
the final Backbone cross-context selection returned to the downstream state,
not the union of every intermediate message-passing layer.

The older Stage A3 full-DOF monitoring questions remain relevant only when the
strict decoder/full-DOF losses are re-enabled for pocket-internal refinement.

## 2. Live Dashboard Command

Historical dashboard example for a Stage A training output directory:

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
OUTDIR=/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stage1_noCoFlow_noCB_interloss_10ep_4gpu0123

"$PYTHON" "$PROJECT/tools/live_metrics_mega_dashboard.py" \
  --outdirs "$OUTDIR" \
  --save-dir "$OUTDIR/dashboard_v2_live" \
  --stage joint \
  --headless \
  --refresh 60 \
  --dpi 150 \
  --smooth-window 7 \
  --health-window 120 \
  --vram-limit-mb 80000 \
  --vram-warn-frac 0.90
```

Use this for Static Constraint Trunk pretraining:

```bash
cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock

PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
OUTDIR=/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_pretrain_10ep_from_step363200_2gpu23

"$PYTHON" "$PROJECT/tools/live_metrics_mega_dashboard.py" \
  --outdirs "$OUTDIR" \
  --save-dir "$OUTDIR/dashboard_static_live" \
  --stage static_trunk \
  --headless \
  --refresh 60 \
  --dpi 150 \
  --smooth-window 7 \
  --health-window 120 \
  --vram-limit-mb 80000 \
  --vram-warn-frac 0.90
```

One-shot render:

```bash
"$PYTHON" "$PROJECT/tools/live_metrics_mega_dashboard.py" \
  --outdirs "$OUTDIR" \
  --save-dir "$OUTDIR/dashboard_v2_live" \
  --stage joint \
  --once \
  --headless \
  --dpi 150 \
  --smooth-window 7 \
  --health-window 120 \
  --vram-limit-mb 80000 \
  --vram-warn-frac 0.90
```

Most useful files:

```text
dashboard_00_overview.png
dashboard_01_fm_pose.png
dashboard_02_torsion_alive.png
dashboard_03_rdkit_targets.png
dashboard_04_coflow.png
dashboard_05_protein_flex.png
dashboard_06_runtime_health.png
dashboard_07_epoch_summary.png
dashboard_08_full_dof.png
dashboard_09_static_trunk.png
summary.txt
health.json
alerts.txt
runtime_events.json
oom_events.csv
sample_exclude_events.csv
dataset_events.csv
metrics_timeseries.csv
torsion_active_timeseries.csv
coflow_active_timeseries.csv
full_dof_timeseries.csv
static_active_timeseries.csv
```

The dashboard CLI requires both `--outdirs` and `--save-dir`. The old
`--outdir` single-argument form is invalid.

`dashboard_06_runtime_health.png` is the first page to inspect after a crash.
It now separates memory, graph sizes, OOM rows, excluded sample rows, health
messages, and recent meta logs. For 80GB A100 training, the orange line marks
90% VRAM and the red line marks the configured 80GB limit.

## 3. Quick Log Checks

After launch:

```bash
grep -E "RESUME|EPOCH_RANGE|DATASET|steps_per_epoch|cache_roots|coflow_lig_tor_target_mode|Traceback|RuntimeError|CUDA out of memory|NaN|nan" \
  "$OUTDIR/run.log" | tail -300
```

During training:

```bash
tail -n 80 "$OUTDIR/run.log"
tail -n 20 "$OUTDIR/metrics_detail.jsonl"
```

Check checkpoints:

```bash
find "$OUTDIR" -maxdepth 1 -name "ckpt_epoch*.pt" -o -name "ckpt_step*.pt" | sort
```

## 4. Stability Checklist

### Runtime health

Good:

- no `Traceback`
- no persistent OOM
- no NaN/Inf
- checkpoint saves normally
- DDP rank0 logs continue
- epoch step count reaches planned steps

Bad:

- repeated `cat_skip` or bad-step guard
- memory rises without bound
- one DDP rank stalls
- checkpoint not written at epoch end

### Data coverage

Good:

- every intended cache root appears in run config/logs
- `steps_per_epoch=0` resolves to full dataloader length
- epoch summary marks complete
- no root contributes zero samples silently

Bad:

- a recovered cache root exists but has no samples
- a run intended as full training has `steps_per_epoch=10/50/500`
- epoch numbering resets unexpectedly

### Main FM learning

Good:

- smoothed loss decreases or plateaus after adaptation
- `loss_t`, `loss_r`, `loss_th` are finite
- `cos_t`, `cos_r`, `cos_th` improve or stay sane
- hard/refine routing appears as intended

Bad:

- total loss decreases only because active masks are missing
- one main term explodes while total looks smooth
- closed-loop trace later shows no movement

### Torsion health

Good:

- `torsion_active` appears regularly
- `torsion_valid_n` is nonzero on active steps
- `torsion_target_abs` is nonzero
- `torsion_pred_abs` is not stuck near zero
- `torsion_amp_ratio` improves from severe under-rotation
- `torsion_sign_acc` and `cos_th` do not collapse
- `torsion_dir_5_10deg_sign_acc`, `torsion_dir_10_30deg_sign_acc`, and
  `torsion_dir_ge30deg_sign_acc` are interpreted separately
- `grad_norm_strict_se3_torsion_head` is finite and its dedicated optimizer LR
  is visible as `lr_strict_se3_torsion_head`

Bad:

- target amplitude is large but prediction amplitude remains tiny
- `torsion_valid_n=0` dominates active windows
- `torsion_amp_ratio` stays near zero
- large-target (`>=30 deg`) sign accuracy remains near 0.5 after adequate
  active-window exposure
- `coflow_lig_tor_target_mode` is not `current_geom`

For the strict torsion direction continuation, the dashboard uses the final
panel of `dashboard_02_torsion_alive.png` for target-magnitude sign buckets
when those fields are available. When they are absent, it keeps the legacy
CoFlow current-geometry panel for older logs.

### CoFlow health

In Stage A, CoFlow online decoy, CoFlow losses, and the CB bridge are
intentionally off. CoFlow loss terms should be absent or zero in this stage;
do not treat that as a failure unless the command was meant to enable CoFlow.

Good:

- `coflow_active` appears when enabled
- `coflow_tor_target_current_geom` is active
- CoFlow ligand torsion is low-weight in formal training
- protein/chi/frame losses are finite when masks exist
- state/unified gradients are nonzero but not exploding

Bad:

- old sidecar target mode appears in formal training
- `align_fm_cf_tor_conflict_frac` is high and CoFlow torsion has high weight
- CoFlow branch dominates total loss
- CoFlow turns main FM torsion back toward zero

### Full-DOF protein health

Good:

- `fm_protein_path_active` appears after full-res targets are loaded
- `eff_w_fullres_*` is nonzero after an explicitly authorized schedule ramp
- `fullres_res_tr_n`, `fullres_res_rot_n`, and `fullres_chi_n` are nonzero
- `cb_coflow_bridge_res_n` and `cb_coflow_bridge_shift_abs` appear only in later
  CoFlow/CB-enabled stages
- retained residue-frame/chi head gradients are finite when their losses are active

Bad:

- full-res targets are nonzero but effective weights are zero
- learned gates suppress loss targets early
- all-residue chi prediction amplitude remains exactly zero for many active windows
- CB-CoFlow fusion is configured on but `cb_coflow_bridge_res_n=0` on all CoFlow windows

The former `lowrank_*` metrics belong only to historical runs. Their absence in
current logs is expected because that branch is retired; do not treat it as a
monitoring failure or add the old flags back.

### Registered future local-physics audit

After the unchanged Stage A3 baseline has at least 2-3 complete epochs and
adequate active counts, follow
`CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md`.
The first implementation is detached diagnostics only.

Keep these metric families separate:

```text
weak-NCI candidate coverage:
  inter_pos_pair_total / matched / coverage
  inter_inst_total / matched / coverage
  n_candidate_pairs / n_hardneg_pairs

atom-level local context:
  lp_atom_edges / lp_atom_context_active / e3nn_tp_edges
  local_res_count / local_prot_atom_count
  local_res_force_norm / lig_atom_force_norm

energy/passive physics:
  E_soft_repulsion / E_overlap_only / overlap_pair_frac / max_overlap
  valid_site_count / local_pair_count
  energy requested / sidecar available / weight_nonzero / active_this_step
  teacher-versus-prediction and teacher-versus-FM-target cosine
```

Segment these by search/refine state, noise bin, target magnitude, pocket
distance, and cache root. A single aggregate mean is not an activation decision.

## 5. How To Tell If Training Is Still Learning

Use trend windows, not single steps.

Read the metrics by frequency scale:

- low-frequency learning: translation, coarse pocket localization, broad
  orientation trends;
- high-frequency learning: ligand torsion, side-chain chi, atom contacts,
  clashes, H-bond geometry, and residue-frame pocket response.

Low-frequency improvement is necessary but not sufficient. A run can show lower
global loss or better visual pose while still failing high-frequency binding
geometry.

Signs of continued learning:

- last-window average loss is lower than early-window average
- torsion active-window metrics improve
- full-data loss adapts after initial distribution jump
- checkpoint-to-checkpoint closed-loop traces improve
- controlled-subset anchor metrics do not catastrophically regress

Signs of stalled learning:

- loss flat for long windows while LR is nonzero
- predictions collapse to near-zero velocities
- amp ratio stays flat and low
- gradients are zero in new heads
- model only improves easy near-holo examples

Signs of forgetting:

- after adding full data, controlled-subset anchor loss jumps and stays high
- torsion amplitude learned in Stage 1b disappears
- closed-loop controlled-subset trajectories freeze or worsen
- CoFlow auxiliaries improve but main FM pose gets worse

## 6. Continual Learning Protocol

When continuing from a controlled subset to full data:

1. Save the controlled-subset checkpoint and do not overwrite it.
2. Train full data with `--epochs_add`.
3. After each epoch, render dashboard once.
4. Compare full-data trend and controlled-subset anchor behavior.
5. Keep clean-only and clean+recovered runs separate.

Minimum comparison table to maintain:

| Checkpoint | Dataset roots | avg loss | torsion amp ratio | torsion sign/cos | CoFlow loss | closed-loop note |
|---|---|---:|---:|---:|---:|---|
| controlled subset | subset | | | | | |
| full epoch 1 | clean | | | | | |
| full epoch 2 | clean | | | | | |
| full epoch 1 | clean+recovered | | | | | |

Do not call it continual improvement unless both full-data adaptation and
anchor-set retention are acceptable.

## 7. Common Problems And Responses

| Symptom | Interpretation | Response |
|---|---|---|
| many zero metrics | often sparse masks, not automatically abnormal | inspect active-only dashboard |
| torsion weak | old failure mode returning | check target amplitude, valid mask, amp ratio, CoFlow weight |
| CoFlow/FM conflict | can be normal due to different current states | keep CoFlow ligand torsion low |
| repair cache trains worse | repaired ligands may be noisier | evaluate recovered roots separately |
| epoch number resets | wrong resume mode | use `--epochs_add`, reset counter 0 |
| all samples not consumed | manual short `steps_per_epoch` | use `--steps_per_epoch 0` |
| OOM at one sample id | usually an outlier complex, not generic fragmentation | add the id to `--sample_exclude_ids` and resume |
| full protein outputs tiny | cold-start heads / high-frequency DOF | check active targets, weights, gradients, then train longer or strengthen gradually |
| pair coverage low | sparse candidate supervision, not automatically poor local atom context | inspect candidate misses and atom micro-edge metrics separately |
| direct `inter_inst_*` output empty | normal in strict candidate-pair geometry mode | verify mapped instance geometry losses/counts instead |
| `E_clash` positive | currently soft repulsion, not necessarily true overlap | inspect overlap-only statistics before interpreting |
| clash smoke improves but pocket retention drops | trivial ligand escape | stop the smoke or strengthen stage/severity constraints |
| dashboard CLI rejects command | missing required args | use `--outdirs "$OUTDIR" --save-dir "$OUTDIR/dashboard_v2_live"` |

## 8. OOM / Outlier Handling

The current trainer can skip some Python-visible OOMs, but DDP can still fail
before the skip path fully recovers. Treat repeated OOM on a specific sample as
a data/graph-size outlier and exclude it before DataLoader construction.

The dashboard records these events in:

```text
dashboard_v2_live/oom_events.csv
dashboard_v2_live/sample_exclude_events.csv
dashboard_v2_live/runtime_events.json
```

For that historical Stage A run, start with an empty `auto_oom_blacklist.txt` unless
the user explicitly asks to pre-exclude known samples. If a complex repeatedly
OOMs, let the wrapper append it to the blacklist and resume from the latest
checkpoint.

### Automatic OOM blacklist + exact resume

For unattended long runs, use the outer wrapper:

```text
scripts/train_auto_oom_resume.py
```

The wrapper does not change model math. It launches the normal training command,
keeps appending to the same `run.log`, and only when the child process exits
with a CUDA OOM plus parseable `batch_ids=[...]` does it:

1. append the OOM complex id to `auto_oom_blacklist.txt`;
2. find the newest regular checkpoint carrying optimizer continuity under
   `OUTDIR`; a model-only emergency checkpoint is used only when no regular
   checkpoint exists;
3. restart with `--resume <latest_ckpt>`;
4. force `--resume_exact_within_epoch 1`;
5. pass `--sample_exclude_ids_file auto_oom_blacklist.txt`.

Current timeout policy is `--ddp_timeout_sec 60` for the inner NCCL process
group, followed by a 20-second wrapper sleep after the failed child process
exits.

For interactive long runs, enable `--graceful-stop-on-signal 1`. The wrapper
starts torchrun in a separate Linux session, so the first Ctrl+C writes a
shared stop request instead of signaling every DDP worker. At the next complete
optimizer boundary, rank 0 writes `ckpt_interrupt_E*_S*.pt` with model,
optimizer, scaler when present, RNG state, and exact intra-epoch resume
metadata, then refreshes `ckpt_latest.pt` and `ckpt_safe_latest.pt`. A second
Ctrl+C forces termination. Do not press Ctrl+C repeatedly while the first
checkpoint is being written.

When using automatic restarts, prefer a fixed final epoch with
`--fixed-end-epoch N`. Do not rely on `--epochs_add N` across restarts, because
`epochs_add` is intentionally relative to the checkpoint start epoch and would
extend the run again after every resume.

For generator long runs, keep `--save_latest_every_steps 1` unless latest
checkpoint writing is intentionally disabled. In the current script this option
is boolean-like (`0` or `1`), not a numeric interval. Do not set values such as
`10`, `50`, or `100`; use `--save_every_steps` for retained periodic
`ckpt_step*.pt` checkpoints and keep `ckpt_latest.pt` enabled for precise
auto-resume after OOM, terminal disconnects, or wrapper restarts.

Artifacts:

```text
run.log                         continuous train log across restarts
auto_oom_blacklist.txt          one excluded complex id per line
auto_resume_events.jsonl        wrapper event history
auto_resume_state.json          latest wrapper state
auto_resume_attempts/*.log      per-attempt child logs
ckpt_interrupt_E*_S*.pt         full checkpoint written after graceful Ctrl+C
```

Use this while discovering memory outliers. After each OOM-prone sample has
been excluded once, turn off automatic exclusion and keep the blacklist as a
static training input.

## 9. Forensic Torsion Check

Use forensic dumps only when target semantics are in doubt. The expected modern
result with `current_geom` is:

```text
fm_self ok
cf_self ok
FM-vs-CoFlow may still conflict because current states differ
```

Do not treat FM-vs-CoFlow conflict alone as proof of a bug.

For RDKit fullpose target audits, separate three contracts:

```text
target/application replay:
  proves the generated velocity matches the angle actually applied

sidecar convention:
  proves crystal and pool theta use the declared RDKit signed convention

pool reconstruction:
  proves applying fixed raw delta to crystal reconstructs the selected pool angle
```

A replay pass does not clear a sidecar convention bug. Require v0.2 metadata,
`crystal_theta_match_rate >= 0.995`,
`pool_reconstruction_match_rate >= 0.995`, and
`capped_reconstruction_match_rate >= 0.995`. The capped reconstruction is
compared with `wrap(theta_crystal + delta_fixed_capped)`, not with the original
pool angle. Historical gate: recovered roots were kept out until their version,
pool validity, safe-zero, and synthetic-fallback rates were audited separately.
The recovered `_torsion_v02` migration/audit is reported complete in the July
13 server handoff, so that exclusion gate is satisfied; server artifact checks
must still verify counts, zero overlap, and blacklist applicability before a
formal four-root command.

## 10. Closed-Loop Validation Alignment

Teacher-forced metrics can look acceptable while integrated docking trajectories
still fail. For checkpoint-to-checkpoint **oracle upper-bound/trace audit**,
run `tools/infer_usfmdock_upperbound_trace_audit.py` with:

```bash
--upperbound-profile formal_v05
```

This profile aligns the trace probe with the formal v05 training schedule:
RDKit 32/8 pool, current-pose flex top-k 16,
search torsion 35 deg, and refine torsion 105 deg with time scaling. Use the
older `generation` profile only as an ablation, not as the sole formal verdict.
Do not call a result blind Top-1 when candidates were selected by true RMSD.
The canonical blind model-ranked sampler is still missing.

## 11. Static Constraint Trunk Diagnostics

For static-enabled runs, use `--stage static_trunk` and inspect
`dashboard_09_static_trunk.png`, `summary.txt`, `health.json`, and
`static_active_timeseries.csv`. Do not judge only total loss. Monitor:

```text
loss_static_distance
static_global_distance_ce_near / mid / far
static_sparse_distance_ce_near / mid / far
static_global_distance_expected_mae
static_sparse_distance_expected_mae
static_anchor_dcc_* / static_anchor_topK_hit
static_route_pocket_res_recall20
static_sparse_contact_recall_4p5
static_sparse_near_recall_6A / 8A
static_recycle_edge_count, static_recycle_z_lr_delta_norm,
static_recycle_edge_jaccard
grad_norm_static_trunk, grad_norm_static_trunk_module, grad_norm_static_fusion
static_pair_query_n, static_global_pair_match_frac,
static_sparse_pair_match_frac, static_token_conditioning_active
static_route_edges_used
```

The 2026-07-28 retrieval-support observability patch also separates candidate
availability, Global retrieval, hard broad support, and final ranking:

```text
static_retrieval_anchor_oracle_good_frac
static_retrieval_good_anchor_rank_mean / static_retrieval_good_anchor_mrr
static_retrieval_top10_miss_given_oracle_frac
static_retrieval_ranking_failure_top5_given_top1_miss_frac
static_retrieval_ranking_failure_top10_given_top1_miss_frac
static_retrieval_broad_gt_pocket_res_recall_macro / micro
static_retrieval_broad_gt_respoint_near_4p5_recall_macro / micro
static_retrieval_pairformer_gt_respoint_pair_recall_4p5 / 6A
```

These are loss-only observers and never enter Static forward selection, loss,
optimizer, or checkpoint state. Raw `static_retrieval_*_n` / `*_sum` fields
are reduced together with the existing recycle diagnostic collective, using a
fixed key set on every rank; do not add a data-dependent second collective.
Undefined conditional rates are omitted, not logged as a false zero.

The 2026-07-30 Phase-A training observability extension adds three causal
views without changing forward selection or any loss:

```text
Rank competition:
  static_rank_gap_good_non_good_mean
  static_rank_gap_good_gray_mean / static_rank_gray_beats_good_frac
  static_rank_gap_good_far_mean / static_rank_far_beats_good_frac

Good-anchor rank distribution:
  static_retrieval_good_rank_1_frac
  static_retrieval_good_rank_2_3_frac / 4_5_frac / 6_10_frac
  static_retrieval_good_rank_11_20_frac / 21_50_frac / gt50_frac
  static_retrieval_no_good_candidate_frac
  corresponding *_given_oracle_frac fields

PF -> Sparse:
  static_pf_to_sparse_respoint_near_retention_4p5 / 6A
  static_sparse_pre_cap_unique_pair_mean
  static_sparse_post_cap_pair_mean
  static_sparse_budget_utilization
  static_sparse_cap_applied_frac
```

Good/gray/far boundaries come from
`static_anchor_positive_cutoff` and `static_rank_negative_min_dist`; they are
not hard-coded by the logger. Sparse `cap_applied` means the unique proposal
count was strictly greater than `max_refined_edges`; merely ending at the
configured budget is not counted as truncation. Budget utilization uses
`min(A*R, max_refined_edges)` as the feasible denominator. All conditional
metrics follow the same fixed raw sum/count DDP contract described above.

The 4.5 Å `respoint` fields use the holo-aligned residue representative
(currently Cα) and must not be described as protein-atom contact recall. True
atom-contact coverage requires a separately validated holo protein-atom
mapping. `scripts/live_plot_static_trunk_v5.py` renders
`10b_retrieval_support.png` and `10c_retrieval_vs_ranking.png`; these remain
training-row diagnostics, not fixed-manifest promotion evidence.

The 2026-08-02 pocket-recovery observer supplies the separate, strict
heavy-atom view when the existing ColdBridge atom/mapping contract is valid.
It never falls back to the C-alpha `respoint` label.  First inspect:

```text
static_pocket_recovery_metric_contract_v2_frac
static_pocket_recovery_batch_tensor_contract_frac
static_pocket_recovery_evaluable_frac
static_pocket_recovery_res_mapping_coverage_all_same_frame
static_pocket_recovery_res_mapping_coverage_evaluable
static_pocket_recovery_complex_eligible_frac
static_pocket_recovery_same_frame_valid_frac
static_pocket_recovery_lig_heavy_available_frac
static_pocket_recovery_protein_heavy_available_frac
static_pocket_recovery_mapped_any_frac
static_pocket_recovery_pocket_positive_frac
static_pocket_recovery_lig_heavy_atom_mean
static_pocket_recovery_protein_heavy_atom_mean
static_pocket_recovery_pocket6_res_mean
```

Do not interpret downstream recovery metrics when evaluable or mapping
coverage is low.  The label is an operational definition of pocket-lining
residues around the holo ligand occupied region: protein/ligand heavy-atom
minimum distance `<4.5 A` is core/direct contact, `<6 A` is the primary pocket,
`6-10 A` is shell, and `>=10 A` is far.

The threshold-free live comparisons are:

```text
static_pocket_recovery_route_ap
static_pocket_recovery_route_oracle_size_overlap_macro / micro

static_pocket_recovery_k{K}_anchor_ap
static_pocket_recovery_k{K}_gate_ap
static_pocket_recovery_k{K}_full_ap
static_pocket_recovery_k{K}_*_oracle_size_overlap_macro / micro

static_pocket_recovery_k{K}_hard_precision_macro / micro
static_pocket_recovery_k{K}_hard_recall_macro / micro
static_pocket_recovery_k{K}_hard_f1_macro
static_pocket_recovery_k{K}_hard_size_ratio_micro
static_pocket_recovery_k{K}_hard_core_recall_micro
static_pocket_recovery_k{K}_hard_far_selected_frac_micro

static_pocket_recovery_k{K}_full_lig_atom_cover4p5 / 6
static_pocket_recovery_k{K}_full_core_recall
static_pocket_recovery_k{K}_full_far_selected_frac
static_pocket_recovery_k{K}_anchor_mass_mean
static_pocket_recovery_k{K}_mapped_support_mass_mean
static_pocket_recovery_k{K}_mapped_support_given_anchor_mass
static_pocket_recovery_k{K}_rank1_to_topk_max_dist_mean
static_pocket_recovery_k{K}_rank1_support_jaccard_mean
static_pocket_recovery_k{K}_topk_best_dcc_mean / dca_mean
```

Here `K` is one of `1,2,3,4,5,6,8,10,15,20`.  `anchor` is raw accumulated
Top-K anchor spatial support with no per-sample max normalization.  `gate` is
Route multiplied by that support and is a correlated spatial-consistency
readout, not independent evidence fusion.  `full` replaces Route inside Broad
with Pairformer route-like proximity and falls back to Route outside Broad,
then applies the same support.  Pairformer remains conditional on Broad
retrieval; monitor
`static_pocket_recovery_broad_heavy_pocket_recall_macro/micro` as its support
upper bound.  `static_pocket_recovery_broad_contract_frac` separates missing PF
output contracts from evaluable samples, while
`static_pocket_recovery_broad_nonempty_frac` records how often that valid
contract actually produced a nonempty Broad set.  A contract-valid empty Broad
set is a real retrieval failure and contributes recall zero; the full readout
then reduces to Route fallback gated by anchor support.

`oracle_size` means the post-forward metric selects as many highest-scoring
residues as the heavy-atom GT pocket contains.  It is useful for comparing
ranking quality without choosing a live threshold, but is not an inference
rule.  For Anchor/Gate/Full spatial-support readouts, selection is restricted
to finite residues with explicit nonzero anchor support and therefore may
select fewer than the GT size; unsupported zero-score residues are never used
to fill the budget.  Route-only retains its full-residue GT-size ranking.
All AP values are threshold AP evaluated only at complete equal-score groups,
so their values are invariant to packed residue order.  The hard-support
metrics instead use the literal union of residues in
the Top-K anchor mapping as a coverage baseline.  Raw `*_n` and `*_sum` fields
are part of the same fixed-key DDP collective as the existing retrieval
diagnostics.  Choose deployment K/threshold only with a fixed-manifest PR
curve and held-out calibration; online training rows do not establish a
promotion decision.

`anchor_mass_mean` is the selected Top-K softmax probability mass `M_K`.
`mapped_support_mass_mean` is `Q_K`, the sum of weighted anchor support on
residues that are actually available to the heavy-atom mapping contract.
`mapped_support_given_anchor_mass` is the per-sample `Q_K / M_K` average and
must be read together with the two mapping-coverage fields.  The historical
`static_pocket_recovery_res_mapping_coverage` key remains as a compatibility
alias for the explicitly named evaluable-only coverage; it is not an all-data
coverage statement.

Only compare repaired recovery rows when
`static_pocket_recovery_metric_contract_v2_frac == 1`.  Older rows without this
field use the index-sensitive AP/oracle and old nonempty-only Broad denominator
and must not be pooled with V2 rows under the unchanged human-facing metric
names.

Before accepting a synchronized server build, run
`scripts/check_static_pocket_recovery_diagnostics_contract.py`,
`scripts/check_static_trunk_training_contracts.py`,
`scripts/check_static_ddp_contract.py`, and
`scripts/check_static_only_logging_contract.py` in the docking environment.
The observer performs heavy-atom `cdist`, several rankings, and PF aggregation
at each training step.  Compare 100-300 matched steps with the prior logger for
step time and peak memory; overhead remains an optimization audit and is not a
training blocker without that measurement.

Interpret falling distogram CE without improving route DCC/residue recall and
sparse native-neighborhood recall as distance calibration without useful
pocket learning. A global pair match fraction below one means the dynamic path
is not querying the canonical full distogram correctly; sparse match may be
below one because `Z_lr` is deliberately bounded. During
`static_arch_migration=1`, only approved `static_trunk.*` reuse prefixes load;
the rewritten global distogram and complete lightweight `static_fusion.*`
adapter cold-start, while all non-static dynamic tensors must load exactly.
For trainable-joint runs, distinguish `grad_norm_static_trunk_module` from
`grad_norm_static_fusion`: the first confirms that the pretrained apo/seed
prior is actually receiving gradients, while the second confirms that the
lightweight conditioning adapter is learning. The legacy combined
`grad_norm_static_trunk` remains for historical comparison.
The project package directory should be lowercase `multiflowdock/`. If a server
copy still has only uppercase `MultiFlowDock/`, `import multiflowdock` will fail
on Linux before training starts; fix the package directory rather than treating
it as a checkpoint or CUDA issue. Frozen-Trunk S2 runs should also log
`[STATIC_TRUNK][PARAM_FREEZE] static_trunk_trainable=0 ... static_fusion_trainable=1`
after warmup; freezing before LazyLinear materialization is a startup bug.

The old Static NCI and generalized-DOF relevance diagnostics are retired.
Their parameterized Trunk heads no longer exist; use the standalone Terminal
NCI metrics and dynamic DOF activity table instead.

For isolated Static Trunk pretraining, FM/CoFlow/CB dynamic objectives may be
zero by design. Treat missing or zero `grad_norm_static_trunk`,
`static_labels_available`, main static losses, or recycle edge counts as the
first-order health checks before interpreting any downstream dynamic DOF
metrics.

Use `static_trunk_only=1` for an actual isolated S1 run. A zero dynamic learning
rate alone still leaves dynamic parameters trainable under DDP zero-touch and
still executes the generator forward. In the isolated mode, startup must report
`[STATIC_TRUNK_ONLY][PARAM_FREEZE] startup_dynamic_materialize=0 ...
startup_static_materialize=1`,
`trainable_static` near the Trunk parameter count, and an optimizer containing
only `static_trunk`. Only the Static Trunk lazy layers are materialized; the
dynamic generator must not run at startup or during training. Structured metrics write
direct `static_*` losses, label/coverage/recycle statistics, and
`grad_norm_static_trunk`; `dashboard_09_static_trunk.png` must no longer be
treated as inactive merely because a nested payload omitted these fields.

Static-only DDP should report `sampler_mode=cost_balanced`. With
`static_ddp_fail_fast=1`, `skip_oom` is forced off and local OOM/nonfinite/
catastrophic errors terminate torchrun instead of inserting rank-divergent
health collectives. The 600-second process-group timeout is only a watchdog,
not the load-balancing fix. During diagnosis, compare
`static_stage_rank0.jsonl` and `static_stage_rank1.jsonl`; disable
`static_ddp_stage_trace` after stability is established to avoid long-run I/O.
The Static log schema is `anchor/center/rank/distance`; any direct lookup of
retired `static_pocket/static_broad/static_refined` loss keys is a regression.
