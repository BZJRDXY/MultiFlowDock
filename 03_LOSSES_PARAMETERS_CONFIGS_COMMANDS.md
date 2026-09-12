# 03 Losses, Configs, And Training Commands

## 2026-09-12 Dynamic ligand endpoint target migration

`scripts/train_dynamic_v2.py` now accepts
`--ligand-endpoint-target-policy {measured_holo_minus_seed_v1,best_legal_reachable_v1}`.
The default remains the measured policy for historical command compatibility;
new target-migration runs must pass `best_legal_reachable_v1` explicitly.
Checkpoints and `run_config.json` record the policy, and the evaluator reads it
from the checkpoint (missing means historical measured semantics).  This
changes target construction but not loss weights or parameter shapes.  Use a
new output directory, fresh optimizer/scaler/counters and only weights-level
initialization from an old V3 checkpoint.

## 2026-09-11 Dynamic V2 -> V3 checkpoint rule

Geometric V2 checkpoints remain loadable by their historical architecture for
exact evaluation.  When one initializes V3, only `lig_rotation_head.*` and
`prot_chi_head.*` may be rebuilt.  Every other tensor must match by exact key
and shape.  This is a denoiser-only weights warm start with fresh AdamW state,
counters and output directory; it is never exact resume.  PT/cache migration is
not required.

## 2026-09-09 Dynamic V2 geometric-readout training contract

`scripts/train_dynamic_v2.py` defaults to
`--time-sampling-policy startup_mixture_v1 --protein-source-policy apo_near_v1`. The optional
`--init-checkpoint` is weights-only initialization. A V4 checkpoint may migrate
only these rebuilt prefixes:

```text
lig_rotation_head.*
prot_frame_translation_head.*
prot_frame_rotation_head.*
prot_chi_head.*
```

Every other tensor must exist with identical shape. For
`frame_vector_input.weight`, the historical seven columns are copied and the
four raw-frame columns are zero initialized. The trainer creates a fresh AdamW
optimizer and fresh step/epoch counters; it does not restore optimizer, scaler
or RNG state. Checkpoints record the initialization report and time-sampling
policy, source policy/noise and source checkpoint provenance. Initialization
requires the expected V4 decode protocol and pinned Equiformer commit. A
migration error fails before training.

The six active FM coefficients, endpoint labels, masks and units are unchanged.
Protein velocity teachers now account for the sampled apo-near source.
The CUDA contract defaults to this new source policy. The evaluator defaults to
exact-apo teacher paths for matched V4 comparison; its optional source policy
changes only teacher-state diagnostics, never the exact-apo free rollout.
This repair must first pass the real-PT CUDA contract and the matched
fixed64 memorization/rollout gate. It does not authorize formal full-data
training by itself.

2026-09-09 bounded diagnosis: evaluate_dynamic_v2_fixed_subset.py accepts
--startup-diagnostics with a user-supplied --time-grid. It records frame
displacement-feature sensitivity and local/remote chi/order breakdowns inside
each per-sample velocity row. Feature intervention keeps coordinates, graph,
time and targets fixed; it is out-of-distribution sensitivity, not a new
valid training path or causal proof. Default evaluation and checkpoint shapes
are unchanged. No optimizer, PT rebuild or training is involved.

Current protein-state semantics (2026-09-08):
`independent-frame-se3-constrained-decode-v4`. Protein FM heads supervise independent
frame-path velocities, not the derivative of the constrained physical decode.
Sampling accumulates raw frames and derives physical frames with joint
translation/rotation correction each step. Weight
shapes are unchanged; older checkpoints are comparison-only under this path,
not exact resumes. No full-data rebuild is required.

## 2026-09-07 Dynamic V2 initial executable contract

The rebuilt denoiser lives in `multiflowdock/dynamic_v2/`; the historical
Dynamic trainer/checkpoints are not resume-compatible. `scripts/check_dynamic_v2_contract.py`
is the mandatory first real-data CUDA gate. `scripts/train_dynamic_v2.py` is a
fresh-optimizer standalone known-pocket trainer using natural DataLoader epochs
unless an explicit positive `--max-steps` smoke budget is supplied. It saves
only denoiser state under the run directory and one final/interruption/emergency
component checkpoint beneath `outputs/ckpt/denoiser/`. It does not load or save
Trunk weights. Formal training is not authorized until the real-batch contract
and small-set free-rollout checks pass.

Follow-up audit: standalone Static adapters are frozen; DDP discovers optional
unused branches; nonfinite gradients abort before update. Six FM terms are
sample-normalized. After the constrained-state repair, coordinate auxiliary is
0 and nonzero requests fail explicitly because the former target-corrected
one-step estimate was not the actual constrained rollout. `peptide_aux` also
remains unimplemented. Training metrics now include per-head prediction/target
amplitude, alignment/sign, gradient norm and parameter-update norm. Current
checkpoints are weights-only, not exact resumes (optimizer/scaler/RNG
restoration is not implemented).

The first fixed64/2,048-update run is a bounded memorization probe, not formal
training.  Its effect must be measured by
`scripts/evaluate_dynamic_v2_fixed_subset.py`.  That evaluator strictly loads
the denoiser-only checkpoint, reconstructs the same first-N PT view, assigns a
stable q0 seed by global sample index, and reports two distinct evidence sets:

```text
teacher-forced t={0,.25,.5,.75,.99}:
  model six-DOF MSE versus explicit zero-velocity MSE

free 16-step rollout from exactly the same q0:
  initial versus final ligand pose/DOF error
  initial versus final protein frame/chi error
  peptide-length deviation from the reachable endpoint
```

Coordinate reports name measured-holo errors separately from reachable-endpoint
errors; all use canonical atom order in the apo frame without best-fit alignment
or symmetry minimization. Every integrated step records peptide lengths and
checks finite state. Zero-supervision sample/time entries are excluded from
per-DOF velocity averages and counted explicitly. COMPLETED means all requested
samples were evaluated; it is not a model-quality threshold or training approval.

The true pocket and holo endpoint are legal evaluation labels only.  The free
rollout receives the true-pocket mask for this memorization gate, but no target
coordinate, target velocity or target-derived trajectory correction.  The
evaluator changes no weights and does not claim blind/Trunk-conditioned
inference.  A fixed64 training-loss decrease alone cannot authorize full-data
training.

## 2026-08-31 Phase-II routing-repair gate

The completed ten-epoch run used `threshold_v1` at runtime because the trainer
did not forward `static_workspace8_selector_protocol` or
`static_workspace8_tau_low_logit` into the integrated model. The maintained
trainer now forwards both and fail-closes on integrated protocol, threshold or
cap drift. Its E9 Trunk checkpoint is a weights-only warm start, not an exact
resume authority for repaired recall-safety semantics.

Before any new training, run the executable contracts and a read-only fixed512
replay from E9 with `recall_safety_v1`, `tau_low=-1.0`, cap 1024. Keep the
existing fixed512 manifest immutable. The replay must show nonzero safety-anchor
and core/boundary provenance before a bounded adaptation run is authorized.
Dynamic and denoiser remain disabled and out of scope.

## Module-separated checkpoint policy (frozen 2026-08-12)

Checkpoint ownership is strict:

```text
trunk    = static_trunk.*
denoiser = every other model key, including static_fusion.*
```

New checkpoints must follow `train who, save who`. A Trunk-only run writes only
Trunk checkpoints named `trunk__trunk-only__...`; a denoiser-only run writes
only denoiser checkpoints named `denoiser__denoiser-only__...`. A genuinely
joint run may write `joint__joint__...`; this is the only circumstance in which
both components may share one training checkpoint.
The run-local layout is module-separated as well. Ordinary step, epoch and
rolling-latest saves remain only in the run output. Exactly one terminal save
is copied into the shared archive after normal completion, graceful manual
stop, or a successfully written emergency checkpoint:

```text
/home/dataset-local/data_local/wuzheyu/outputs/ckpt/
  trunk/<run-name>/...
  denoiser/<run-name>/...
```

No third direct child or loose file is allowed under this shared root. Component
files must carry source hash, component kind, tensor/schema identity and a
fail-closed ownership check. When both are emitted, their disjoint union must
reconstruct the source model bit-for-bit. A weights-only component file is a
warm-start/migration source, not an exact resume. Exact resume requires the
component-scoped optimizer/scaler/RNG/counters declared by that checkpoint; do
not restore state from a different component.

`tools/split_coflowdock_checkpoint.py` is the one-time non-destructive bridge
for historical mixed checkpoints. The historical mixed source is retained
until both component files, hashes, manifests and bitwise reload/union checks
pass. This exception does not authorize creation of another mixed checkpoint.

## 2026-08-12 fixed64 Workspace8 capacity/loss gate

Before Phase-II Sparse training, run the maintained matched diagnostic:

```text
config:   configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_overfit.yaml
launcher: scripts/launch_static_v6c_workspace8_fixed64_ab.py
audit:    scripts/audit_static_v6c_workspace8_fixed64_ab.py
```

The launcher deterministically freezes 64 samples from the completed fixed512
replay: 32 per cache root and eight per within-root cost quartile. A uses GPUs
0,1 and balanced BCE only; B uses GPUs 2,3 and the same BCE plus Workspace8
ranking. Both use stage A1, so `pf_z` is detached and the only trainable
parameters are the existing Workspace8 head. Sparse and denoiser paths are
inactive. Each two-GPU arm uses batch 1, accumulation 2 (effective global batch
4), 2,048 optimizer updates by default, and Trunk-only checkpoint scope.

The rank term compares the lowest-scoring `<8 A` positives with the
highest-scoring `>=10 A` reliable negatives separately at pair and residue
level. It is added only in arm B; no new target, forward input or head parameter
is introduced. Do not implement a larger head until both arms fail the fixed64
memorization audit.

Both A and B failed. The maintained next gate is the single-arm capacity probe:

```text
config:   configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_headc.yaml
launcher: scripts/launch_static_v6c_workspace8_fixed64_headc.py
audit:    scripts/audit_static_v6c_workspace8_fixed64_headc.py
head:     LayerNorm(160) -> 512 -> 256 -> 128 -> 1 (247,105 parameters)
```

It reuses the exact A/B fixed64 manifests, source checkpoint, seed, effective
batch and 2,048-update budget. It permits shape migration only below
`static_trunk.workspace8_pair_head.*`, uses a fresh optimizer/scaler/counters,
and trains BCE only. At that diagnostic stage the default 13,281-parameter Head
was unchanged. The later 2026-08-14 decision below promotes the 247,105-parameter
Head for formal Phase II; PT/cache and Dynamic contracts remain unchanged.

## 2026-08-12 Static V6C Phase-II recall-first Sparse contract

Config: `configs/train_coflowdock_static_trunk_v6c_phase2_sparse.yaml`. Thin launcher:
`scripts/launch_static_v6c_phase2_sparse.py` (initial FRONT -> Phase-II migration only;
it reuses the source `auto_resume_state.json` command and existing OOM wrapper). Objective:
`v6c_phase2_recall_safety_sparse_v1_global_ddp`. The first load from
`ckpt_interrupt_E6_S63228.pt` retains the V6C architecture ID but performs an
explicit Workspace8-Head-only shape migration plus changed routing/objective.
It must use fresh optimizer, scaler, epoch, global
and optimizer counters; exact/intra-epoch resume flags are rejected. Later
Phase-II -> Phase-II same-objective resumes may restore exact state normally.

The formal Workspace8 readout is now
`capacity_upper_bound_v1` (`160->512->256->128->1`, 247,105 parameters).
The E6 source contains `small_v1`; therefore the first migration explicitly
permits missing/shape-changed tensors only under
`static_trunk.workspace8_pair_head.*`.  Non-Head Static tensors remain an exact
key-and-shape contract.  The formal launcher must fail before publication if
the target variant/count is not `capacity_upper_bound_v1`/247,105.  The
superseded `20260814_155440` small-Head run is audit-only and cannot be resumed.

Routing parameters are explicit:

```text
static_workspace8_selector_protocol = recall_safety_v1
static_workspace8_threshold_logit   = tau_core = 0.0
static_workspace8_tau_low_logit     = -1.0 for the bounded smoke
static_workspace8_max_pairs         = 1024 for the bounded smoke
```

`recall_safety_v1` takes the union of Broad-residue best-pair anchors, ligand-atom
best-pair anchors, core pairs and boundary pairs. It does not fill capacity. If
the union exceeds the cap, unique anchors are protected first and the remaining
slots use deterministic descending Workspace8 score. Anchor count > cap fails
closed. No GT/holo quantity is an input to this selector.

Phase II retains Global Distance, PF Distance, Route Retrieval and Workspace8
loss and enables Sparse Distance using the existing warmup/ramp mechanism. The
checked-in overlay uses conservative **provisional** defaults (Sparse Distance
target 0.05, warmup 500 updates, ramp 1000; Sparse LR multiplier 1.0 with more
conservative FRONT multipliers). Fixed512 calibration selected
`tau_low=-1.0, cap=1024`, and the held-out half confirmed that frozen choice
without retuning. Sparse weight and LR remain smoke-gated implementation
defaults rather than formal long-run hyperparameters. Preflight prints the
effective loss weights and Static optimizer-group LRs.

Server order is mandatory: Phase-II contracts/preflight, read-only fixed512
routing replay, calibration-only choice of `tau_low`/cap, held-out evaluation,
one launcher-bounded 200-500 optimizer-update smoke using
`--smoke-optimizer-steps`, smoke audit, then long run. The smoke must not rely
on manual timing to create its step boundary. Do not directly run the old
`B/B_PROBATION` objective as Phase II.

The bounded launcher overrides only the smoke's Sparse Distance schedule to
`warmup=0, ramp=smoke_optimizer_steps`, so the smoke actually exercises
nonzero Sparse gradients and updates. Formal full-epoch runs retain the
overlay's conservative `warmup=500, ramp=1000`. This scheduling distinction
does not change model/state-dict shape or the Sparse loss definition.

Canonical server sequence (all audit/training outputs use fresh timestamped
directories under `/home/dataset-local/data_local/wuzheyu/outputs`):

```bash
PROJECT=/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock
SOURCE=/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v6c_front_phase1_4gpu0123_E3_to_E10_20260811_182236/ckpt_interrupt_E6_S63228.pt
SOURCE_RUN=$(dirname "$SOURCE")
CACHE_APO2MOL=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
CACHE_APOBIND=/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
MANIFEST=/home/dataset-local/data_local/wuzheyu/outputs/static_v6c_phase2_fixed512_manifest_20260812_195548/manifest.jsonl
cd "$PROJECT"
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"

STAMP=$(date +%Y%m%d_%H%M%S)
REPLAY=/home/dataset-local/data_local/wuzheyu/outputs/static_v6c_phase2_routing_replay_fixed512_${STAMP}
python scripts/evaluate_static_v6c_phase2_routing_replay.py \
  --checkpoint "$SOURCE" \
  --cache-root "$CACHE_APO2MOL" \
  --cache-root "$CACHE_APOBIND" \
  --manifest "$MANIFEST" \
  --manifest-size 512 \
  --manifest-strategy cost_stratified \
  --tau-low -0.25 --tau-low -0.50 --tau-low -0.75 \
  --tau-low -1.00 --tau-low -1.50 \
  --caps 768,1024 \
  --devices 0,1,2,3 \
  --output-dir "$REPLAY" \
  --progress-every 16
```

Freeze `TAU_LOW` and `CAP` from calibration only, then report the held-out 256
without retuning. The following is a bounded smoke example; replace the
provisional values with the replay decision:

```bash
TAU_LOW=-1.0
CAP=1024
SPARSE_WEIGHT=0.05
STAMP=$(date +%Y%m%d_%H%M%S)
SMOKE=/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v6c_phase2_sparse_smoke300_${STAMP}
python scripts/launch_static_v6c_phase2_sparse.py \
  --source-checkpoint "$SOURCE" \
  --outdir "$SMOKE" \
  --cuda-visible-devices 0,1,2,3 \
  --world-size 4 --batch-size 1 --grad-accum-steps 1 \
  --smoke-optimizer-steps 300 \
  --tau-low "$TAU_LOW" --cap "$CAP" \
  --sparse-distance-weight "$SPARSE_WEIGHT"
```

Only after the smoke audit passes, start a fresh formal run again from
`$SOURCE`; omitting `--smoke-optimizer-steps` preserves natural full-dataset
epochs (`steps_per_epoch=0`):

```bash
STAMP=$(date +%Y%m%d_%H%M%S)
LONG=/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v6c_phase2_sparse_formal_${STAMP}
python scripts/launch_static_v6c_phase2_sparse.py \
  --source-checkpoint "$SOURCE" \
  --outdir "$LONG" \
  --cuda-visible-devices 0,1,2,3 \
  --world-size 4 --batch-size 1 --grad-accum-steps 1 \
  --formal-epochs 10 \
  --tau-low "$TAU_LOW" --cap "$CAP" \
  --sparse-distance-weight "$SPARSE_WEIGHT"
```

## 2026-08-09 Static V6C Phase-I Front Consolidation contract

`FRONT` is a dedicated training stage, not an alias for A2. It executes
Global/Route/Broad, Pairformer and Workspace8, then stops before legacy
Top-K/Sparse Cross. It preserves the public Static output schema using empty
Sparse edges and empty `Z_lr`; it must not be used as a downstream Dynamic
inference output.

The only active losses are:

```text
L = 0.5 L_GlobalDist
  + 0.125 L_PFDist
  + 0.02 L_RouteRetrieval
  + 0.01 L_Workspace8
```

`L_Workspace8` keeps the existing balanced pair/residue admission definition.
Sparse distance, PF selector rank, local pocket rank and calibration are zero.
The explicit optimizer group `static_trunk_reused_sparse` has LR zero; all
other Static-front groups retain the source run's established LR multipliers.
`ddp_find_unused_parameters=1` is required because Sparse parameters are
intentionally not traversed.

Config: `configs/train_coflowdock_static_trunk_v6c_front_consolidation.yaml`.
Formal launcher: `scripts/launch_static_v6c_front_consolidation_long.py`.
The launcher requires effective global batch 4: either four visible GPUs with
per-rank batch 1 / accumulation 1, or two visible GPUs with per-rank batch 1 /
accumulation 2. It uses natural full-dataset epochs, the RDKit-min-energy Static
seed, and checkpoints every 2,000 optimizer updates. It copies the source OOM
blacklist and refuses a source
whose architecture is not V6C or whose Workspace8 head is absent.

Checkpoint compatibility: V6C model shapes are unchanged. The first prior
Workspace8-objective -> FRONT transition requires exact reuse of all model
tensors but intentionally resets optimizer/scaler/epoch/update counters.
Subsequent FRONT->FRONT resumes require exact optimizer restoration. At an
unchanged world size the intra-epoch offset is exact. When world size changes,
cost-balanced DDP partitioning changes, so the launcher preserves the model,
optimizer and counters but restarts the checkpoint's current epoch from batch
zero and records the abandoned partial-step count. PT/cache schemas are
unchanged and require no rebuild.

## 2026-08-09 Static V6C Workspace8 objective and migration contract

V6C uses objective ID `v6c_workspace8_admission_v1_global_ddp` and loads
`configs/train_coflowdock_static_trunk_v6c_workspace8.yaml` last after the
existing V6B PT-V1/RDKit-min-energy Static overlays. The added head has exactly
13,281 parameters and the balanced objective is:

```text
y_pair = 1[heavy-aware ligand-atom/residue distance < 8 A]
y_res  = 1[min over ligand atoms of the same heavy-aware distance < 8 A]
L_pair = 0.5 BCE_positive + 0.5 BCE_negative
L_res  = 0.5 BCE_positive + 0.5 BCE_negative
L_workspace8 = 0.5 L_pair + 0.5 L_res
w_static_workspace8 = 0.01
```

The four globally normalized components therefore each have coefficient 0.25.
Workspace labels use the shared Gate12 geometry helper and exist only in
loss/evaluation code. C-alpha Global/PF/Sparse distance supervision remains
the continuous geometry objective and is not relabeled as heavy-atom distance.

Stage activation is fixed:

```text
A1: Workspace8 only; pf_z detached; every non-head optimizer group LR = 0
A2: existing distance/pocket/old-selector objectives + Workspace8
B_PROBATION/B: existing distance/pocket + Workspace8; old selector loss = 0
```

A1 has a 500-update minimum. Readiness windows are 200 updates and three
consecutive passing windows are required, so the earliest A1->A2 transition is
600 updates. A2 minimum is 1,000 updates; B probation is 200 updates and one
passing completed window. All readiness statistics are fixed-key global DDP
raw sums rather than averages of rank-local ratios.

The E17 V6B source is a one-shot shape-safe model migration. The source
optimizer cannot be name-safely mapped after adding the head, so optimizer,
scaler and counters restart. The strict optimizer requirement is waived only
while that architecture migration is active. Same-architecture V6C resumes
must restore optimizer state. Formal training keeps `steps_per_epoch=0`, BF16,
gradient clipping 1, effective global batch 4 and
`save_every_optimizer_steps=2000`.

Before a server smoke, run:

```text
python scripts/check_static_anchorfree_training_contract.py
python scripts/check_static_ddp_contract.py
python scripts/check_static_v6c_workspace8_contract.py
```

After the read-only server gate passes, launch the bounded four-GPU A1 smoke
with `scripts/launch_static_v6c_workspace8_smoke.py`.  The launcher requires
GPU `0,1,2,3`, per-rank batch 1, accumulation 1, and exactly 500 optimizer
updates.  It reads the source run's `auto_resume_state.json`, appends the V6C
overlay last, removes inherited explicit CLI values for every V6C-owned config
key (because explicit CLI values otherwise outrank all config files), performs
a parser-level dry-run contract, migrates model weights
shape-safely, and starts fresh optimizer/scaler/counters only for the one-shot
V6B-to-V6C transition.  Use `--dry-run` before the formal invocation; neither
invocation may reuse the source output directory.

Local status is compile-only because the Windows runtime has no PyTorch.

## 2026-08-06 Static V6b PF atom-selector alignment: V2 global-DDP correction

The completed V1 smoke showed that selector rank executes, but it also proved
that Global/PF/Sparse distance and pocket losses still used rank-local
coverage-weighted normalization while selector rank used a global denominator.
The smoke's epoch event averaged per-step ratios, so it cannot be used as a
pooled or fixed-population promotion result.

The current continuation objective is therefore:

```text
v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp
```

Load these overlays in this order:

```text
configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml
configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v2_globalddp.yaml
```

V2 changes only the DDP loss reduction contract.  For each of Global,
Pairformer and Sparse distance, plus retrieval/local-rank/calibration pocket
losses, the trainer now forms a differentiable local weighted numerator,
all-reduces detached numerator/denominator values, and scales each local
gradient by `world_size / global_denominator`. This preserves the true global
coverage-weighted objective even when one rank has no valid endpoint. It does
not change a target, pair set, cap, quota, scalar loss weight, LR, sampler,
model parameter or checkpoint tensor shape.

The objective is nevertheless semantically different from V1. Start a fresh
200-optimizer-step V2 smoke from E9 in a new directory, with restored Static
optimizer state. Only after V2 smoke plus the fixed-manifest evaluator and
isolated selector-gradient probe pass should a new ten-complete-epoch run start
from that smoke checkpoint. `scripts/launch_static_v6b_pf_selector_smoke.py`
uses `--objective-version v2_global_ddp` for this path. Formal epochs always
use `steps_per_epoch=0` and preserve
`save_every_optimizer_steps=2000`.

V2 logs the following without changing training behavior:

```text
static_pooled
    epoch raw sum -> one DDP-safe rate derivation

static_pf_selector_rank_effective_weight
static_pf_selector_rank_loss_weighted
static_pf_selector_rank_static_loss_share
static_distance_loss_weighted
static_pocket_*_loss_weighted

static_sparse_{atomwise_only,route_quota_only,both}_*
    final-edge provenance, recovery contribution and true-far statistics
```

`static_pooled` is the canonical epoch-level pooled result. Historical `mean`
and `step_mean` remain only as unweighted step displays. A scalar contribution
share is not a gradient measurement. Use the read-only fixed-manifest tools
`scripts/evaluate_static_v6b_pf_selector_fixed.py` and
`scripts/probe_static_v6b_pf_selector_gradient.py` for comparison/probe
evidence. The latter reports selector reachability plus the configured weighted
selector/PF-distance/heavy-pocket L2 ratio and cosine over Pairformer shared
parameters; it is still not an AdamW update-ratio measurement.

## Historical V1 selector-loss definition

The V1 smoke objective ID was:

```text
v6b_distance_heavyaux_pf_atom_selector_rank_v1
```

It preserves the V6b model/state-dict and adds one training-only term:

```text
s_pair = logit(sum_b softmax(PF_distogram)_b * exp(-0.5*(center_b/8A)^2))
positive = pair C-alpha distance < 6 A
reliable negative = pair C-alpha distance >= 10 A
                  and residue heavy mapping is valid
                  and residue heavy dmin >= 10 A
L_selector = mean_atom mean_hard_pairs softplus(s_negative - s_positive)
```

Hard mining is per ligand atom: detached scores choose at most four lowest
positive scores and eight highest reliable-negative scores, while gradients use
the original FP32 scores. Mining uses the same shared score implementation and
forward output dtype used by the real Sparse Top-k. There is no margin.
Complexes without both classes have
zero local denominator; the trainer normalizes numerator/denominator over all
DDP ranks so batch-size-one ranks do not bias the objective.

For exact historical V1 reproduction, use
`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml` after the
existing Static overlays. The current V2 path loads the V2 overlay after it.
Both preserve optimizer/scaler and counters for a same-architecture
continuation, but the changed objective requires a new output directory and
must not be described as objective-identical exact resume. The
selector weight is 0.01; its 1000-update ramp origin is initialized from the
restored Static update counter on first activation and persisted in checkpoints.
Formal epochs use `steps_per_epoch=0`; long runs save every 2000 optimizer
steps through `save_every_optimizer_steps=2000`, with optimizer state included.
The overlay fails fast if the source optimizer cannot be restored. BF16 has no
GradScaler state; FP16 would require a separate explicit scaler-state contract.
For the paired control, load
`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_ablation_a.yaml`
last: it sets the selector weight to zero but leaves its diagnostics active.
Weight 0.01 is provisional until the 200-update smoke measures its PF gradient
and geometry/coverage response.

For the current two-GPU `2,3` V2 continuation, use
`scripts/launch_static_v6b_pf_selector_smoke.py --objective-version v2_global_ddp`.
It inherits the frozen
data/cache command and OOM blacklist from the source V6b run, requires an exact
same-architecture checkpoint with optimizer state, preserves counters, and
runs 400 batch steps with `grad_accum_steps=2`, which is exactly 200 optimizer
updates. The current E9 source predates removal of the non-Static low-rank
prefixes, so the launcher explicitly uses the audited Static-only exact
retirement path; that path strips only retired non-Static tensors and requires
an exact audit of all active model tensors plus the Static optimizer state.
The E9 checkpoint also predates persistence of `static_trunk_only` in the
compact checkpoint config. For such a legacy missing-key checkpoint only, the
resume gate accepts the stronger exact optimizer proof: every current optimizer
parameter must belong to `static_trunk`, and checkpoint/current group names,
parameter counts, optional group numel metadata, and all tensor-shaped Adam
states must match. A checkpoint that explicitly declares
`static_trunk_only=0` still fails closed. New checkpoints persist the field.
It must not use the Dynamic weights-only migration mode. This bounded smoke is
not a complete epoch.

No parameter, forward output, PT/cache schema, Dynamic/Fusion/Decoder, or
inference contract changes in this phase.

## 2026-08-02 Static V6 Anchor-Free Loss Contract

The implemented, not-yet-promoted Static V6 objective is:

```text
L = w_distance * (L_global + w_pf * L_pf + w_sparse * L_sparse)
  + pocket_warmup * (
      w_retrieval * L_whole_protein_residue_retrieval
    + w_local_rank * L_broad_local_residue_rank
    + w_calibration * L_broad_local_balanced_calibration)
```

The three distance targets retain the existing ligand-atom to residue
representative-position semantics. The pocket targets are loss-only minimum
holo heavy-atom distances per mapped residue. Retrieval uses low-scoring
positives versus high-scoring far negatives over the whole protein. Local rank
and balanced calibration operate only inside the label-free Broad context and
consume `local_pocket_logits_res`, not the Global-fallback Final score.

The readouts are deterministic and parameter-free:

```text
route_logits_res          = whole-protein Global retrieval
local_pocket_logits_res   = PF/Sparse pooled score inside Broad only
final_pocket_logits_res   = Route outside Broad, Local inside Broad
pocket_logits_res         = compatibility alias of Final
```

This is joint multi-task optimization. Local losses may reach Global through
the PF/Sparse feature graph; Global is not detached in the probe. Detaching is
an ablation only if loss-wise gradients or geometry/recall regressions justify
it.

The migration overlay is
`configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml`. Its initial
weights (`0.50` distance, `0.02` retrieval, `0.02` local rank, `0.01`
calibration, 500-update pocket warmup) are probe values. Promotion requires
fixed-manifest recall/precision/F1/AP and per-loss gradient diagnostics.

V5 checkpoints are weight initialization only: set architecture migration,
load model tensors, reset optimizer/scaler/epoch counters, use a new output
directory, and train complete DataLoader epochs (`steps_per_epoch=0`). Exact
resume from a V5 optimizer into V6 is invalid.

The maintained gated launcher is
`scripts/launch_static_v6_anchorfree_smoke_to_full.py`. Its smoke uses an
explicit step budget and is not called an epoch. After the smoke gate passes,
the formal output starts from the smoke weights with a fresh optimizer/scaler
and zeroed counters, then trains the requested number of complete dataset
passes.
If a stopped source leaves `auto_resume_state.json` marked `running`, the
launcher preserves that historical file, checks the Linux process table, and
continues only when no live trainer/wrapper references the source output.

Removed Static objectives/records: Anchor route, center regression, legacy
Anchor rank, and Top-1 Anchor rank. Historical V5 configs/logs retain their
provenance but must not be loaded as current V6 configs.

## 2026-08-03 PT V2 and no-lowrank runtime contract

The explicit V2 training overlay is
`configs/train_coflowdock_data_v2.yaml`. A V2 command must set
`data_contract_version=pt_v2`; every cache root must carry a PT V2 root
manifest and every root must use the same supervised profile. Supplying a V2
root under `legacy_v1`, or a legacy root under `pt_v2`, is a hard error.

PT V2 stores the canonical RDKit seed in `input_graph`, therefore:

```text
static_ligand_seed_source = graph
legacy RDKit seed/torsion sidecar overlay = forbidden
apo ESM INPUT artifact = required
input_only profile = blind/inference only
static_training or generator_training profile = supervised trainer only
```

Switching legacy PT to PT V2 is not exact resume even when tensor shapes match.
Use a fresh output directory and explicitly choose weights-only warm start or
the phase-specific migration rule. Old Dynamic checkpoints after the lowrank
deletion may load only shape-safe remaining model weights; optimizer, scaler,
epoch and step state restart. A narrow Static-only exact-resume exception may
ignore only the explicitly retired prefixes and must pass the architecture
contract.

The active protein output/loss set contains full-residue translation/rotation,
local chi and all-residue chi. `w_lowrank_res_tr`, `w_lowrank_res_rot`,
`enable_lowrank_domain_motion_head`, mode-count/mix/hidden and associated LR
fields are retired configuration keys. They are recognized only by checkpoint
migration/audit code and are errors in active YAML/CLI.

## 2026-07-27 Current V5 Objective And Optimization Audit

The active run is `static_trunk_only`. Its effective optimization scope is the
Static Trunk V5 apo/seed prior. Dynamic Backbone, Static Fusion/Adapter, Local
Interface Builder, Strict Decoder, Terminal Affinity, and Terminal NCI are not
updating. Generator/full-DOF loss descriptions and commands below are
historical or future-stage references unless a current run config/log proves
otherwise.

The active Static loss family is:

| Objective | Current role |
|---|---|
| global all-pair distogram CE / MAE diagnostics | primary global supervision |
| broad Pairformer distogram CE / MAE diagnostics | primary predicted-broad-pocket refinement |
| final sparse distogram CE / MAE diagnostics | primary selected-edge refinement |
| distogram-derived route / anchor objective | coarse localization |
| center and ranking objectives | explicit all-on targets in the current run |

Holo coordinates and true pocket information are loss-only. No Dynamic
Backbone or decoder/full-DOF objective should be reported as active merely
because its configured field, output head, or historical checkpoint exists.

The following observations are `HYPOTHESIS_REQUIRING_EXPERIMENT`, not reasons
to alter a running V5 checkpoint line:

- `grad_clip_fraction=100%` is an optimization-audit signal. Escalation needs
  per-loss/per-parameter-group pre-clip norms, gradient cosine, and AdamW
  update/weight ratios, followed by a controlled clipping A/B.
- Center and rank losses are intentional. Test semantic competition through
  gradient cosine and ablation against global/PF/sparse/route metrics; do not
  assume they should be disabled.
- Sparse unmatched conditioning is checkpoint-sensitive. Measure
  matched/unmatched `sparse_condition` norms,
  `sparse_pair_adapter(zeros)` norm, canonical-output differences before/after
  masking, downstream belief/DOF differences, and old Fusion checkpoint
  dependence before changing the mask.

No `CURRENT_STATIC_TRAIN_BLOCKER` is confirmed. Current V5 long training should
continue, with candidate checkpoints retained for fixed-manifest promotion.

Last updated: 2026-07-14

## 1. Active Config

Current main config:

```text
configs/train_coflowdock_apo2mol.yaml
```

Important historical config-file defaults. The Stage A command overrode several
of these explicitly, especially CoFlow/CB and resume semantics:

```yaml
coflow_lig_tor_target_mode: current_geom
coflow_res_tr_target_mode: current_geom
enable_fullres_outputs: 1
enable_fm_protein_fullres_path: 1
enable_allres_chi_head: 1
enable_cb_coflow_bridge: 1
resume_reset_epoch_counter: 0
resume_keep_step_counters: 1
epochs_add: 0
steps_per_epoch: 0
```

For formal continued training, use:

```text
--epochs_add N
--steps_per_epoch 0
```

`--steps_per_epoch 0` means use the full DataLoader length. This is a hard
project contract for formal epoch training: unless a request explicitly says
`smoke`, `probe`, a fixed step budget, or a subset run, "train N epochs" means
N complete passes over the entire post-selection training dataset. An
arbitrary positive step cap (for example `--steps_per_epoch 1000`) must not be
described or counted as a formal epoch.

Across a DDP world-size transition, preserve this semantic contract by
recomputing the natural per-rank DataLoader length and adjusting gradient
accumulation to preserve the effective global batch. Do not preserve a stale
manual step cap merely to keep the old numeric epoch length.

## 2. Loss Roles

### Main FM ligand pose losses

| Loss | Role | Current guidance |
|---|---|---|
| `w_trans` | ligand translation velocity | keep moderate |
| `w_rot` | ligand rotation velocity | important for global pose |
| `w_torsion` | ligand torsion velocity | core target for internal conformation |
| `w_torsion_amp` | prevents under-rotation | keep on, but reduce after amplitude has recovered |
| `w_torsion_sign` | direction/margin auxiliary | increase only after valid target semantics are confirmed |

Torsion must be diagnosed as amplitude and direction separately. A low total
loss or a nonzero amplitude does not prove the model knows the correct torsion
sign. The current direction-focused defaults use `w_torsion_amp=0.45`,
`w_torsion_sign=0.60`, a 10-degree auxiliary threshold and a 10-degree sign
margin. They retain the base FM torsion loss and do not alter target semantics.

The active strict `theta_dot` head is `strict_se3_decoder.torsion_head`, with
`strict_se3_decoder.static_torsion_prior_coeff` as its static-prior residual
coefficient. These parameters have a dedicated
`lr_mult_strict_torsion_head` optimizer group; do not assume that the legacy
`lr_mult_torsion_direct` group controls them.

### CoFlow online auxiliary losses

| Loss | Role | Current guidance |
|---|---|---|
| `w_coflow_lig_tr` | CoFlow ligand translation | Stage A off; later weak auxiliary |
| `w_coflow_lig_rot` | CoFlow ligand rotation | Stage A off; later weak auxiliary |
| `w_coflow_lig_tor` | CoFlow ligand torsion | Stage A off; later low weight |
| `w_coflow_lig_tor_amp` | CoFlow torsion amplitude | Stage A off; later low weight |
| `w_coflow_lig_tor_sign` | CoFlow torsion direction | Stage A off; later very low weight |
| `w_coflow_lig_tor_underamp` | prevents CoFlow under-rotation | Stage A off; later low to moderate |
| `w_coflow_res_tr` | residue translation response | Stage A off; later weak auxiliary |
| `w_coflow_res_rot` | residue frame response | Stage A off; later weak auxiliary |
| `w_coflow_chi` | side-chain chi response | Stage A off; later weak auxiliary |

Reason: the current BRSE3/e3nn decoder is cold-starting. After it stabilizes,
CoFlow can be reintroduced with `current_geom`, low weights, and conflict
damping. It remains a different current-state teacher from FM and should not
overpower the main FM torsion direction.

### Full-protein DOF losses

| Loss | Role | Current guidance |
|---|---|---|
| `w_fullres_res_tr` | all-residue receptor frame translation | keep on, low weight while cold-starting |
| `w_fullres_res_rot` | all-residue receptor frame rotation | keep on, low weight |
| `w_fullres_chi` | all-residue K=4 chi target | keep on, monitor valid fallback/noise |

Important defaults:

```bash
--enable_fullres_outputs 1
--enable_fm_protein_fullres_path 1
--enable_allres_chi_head 1
--allres_chi_k 4
--learned_gate_in_main_loss 0
--learned_gate_min_scale 1.0
--lr_mult_full_dof_heads 5.0
--protein_underamp_penalty_scale 0.25
--protein_underamp_min_ratio 0.70
```

`learned_gate_in_main_loss=0` is retained for compatibility. Strict protein DOF
updates are now gate-free, and the public gate fields are neutral placeholders.
The former response channels are signed coefficients rather than update gates.
Nonzero protein targets remain visible through direct losses and the weak
under-amplitude penalty.

### Interaction / physchem / energy auxiliary losses

These losses belong in the training/loss policy, not in the forward-architecture
document. The forward model exposes the required heads and context streams:

```text
inter_pair_logits
inter_pair_dist_pred
inter_pair_geom_dist / angle / angle2 / offset
local_physchem_ctx
local_force_vec
pair_response_gate
```

The training loop can attach two physical-consistency objectives:

| Loss / signal | Role | Current guidance |
|---|---|---|
| `w_inter_pair` | typed ligand-protein candidate-pair supervision | Stage A active at weak weight |
| `w_inter_dist` | candidate-pair distance regression | Stage A active at weak weight |
| `w_inter_geom_dist` / `w_inter_geom_angle*` / `w_inter_geom_offset` | no-leak interaction-instance geometry matching | Stage A active at very weak weights |
| `w_energy_clash` | align predicted ligand motion with simplified clash/repulsion gradient | refinement-stage auxiliary, do not let it dominate FM |
| `w_energy_chi_torque` | side-chain chi torque from local energy signal | optional local-flex refinement auxiliary |

No-leak rule:

```text
strip_interaction_from_forward: 1
allow_label_interaction_forward: 0
```

Interaction labels and PLIP-derived sidecars may supervise losses by matching
online candidate pairs inside the loss function, but they must not be fed into
the forward representation as label features.

In the strict decoder, direct `inter_inst_*` prediction fields are currently
empty compatibility outputs. This does not disable instance geometry
supervision: the trainer maps sidecar interaction instances onto matched
ligand-atom/protein-residue candidate pairs and supervises the
`inter_pair_geom_*` outputs. Pair/instance coverage and ligand-protein atom
micro-edge activity are separate diagnostics.

### Removed affinity prototype and state-semantics boundary

The old in-flow affinity head and its command/config fields have been removed
from the active generator. Old generator commands containing those fields must
be cleaned instead of relying on silent no-op parsing. They no longer
instantiate a head, create an optimizer group, emit `affinity_score`, or add
`affinity_type` / pAffinity losses.

`enable_affinity_labels` and `affinity_index_path` remain valid because label
parsing is preserved for coverage audits and the separate terminal value
scorer. Do not treat experimental affinity as an ordinary dense current-state
loss in Stage A/A3 generator stabilization. The detailed policy is recorded in:

```text
CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md
```

Online matching policy:

```text
no affinity sidecar is generated
complex_id -> inferred 4-character PDB ID
PDBbind-style index or *.pdbbind_match_rows.csv/tsv parsed once in CacheGraphDataset
Kd/Ki label preferred when present
IC50 used only when Kd/Ki is unavailable
no APObind/Apo2Mol root weighting
no ligand-identity match-quality weighting in the default loss
```

Forward no-leak boundary:

```text
affinity_label / affinity_type_id / affinity_type_class_id are batch targets
they are not passed into model.forward
```

Removed prototype:

```text
multiflowdock/models/affinity_head.py deleted
SE3TorsionField no longer builds an AffinityInterfaceHead
SE3TorsionFieldOutput no longer contains affinity_score / affinity_aux
trainer no longer computes affinity_score / affinity_type losses
optimizer no longer has an affinity_head parameter group
```

Separate terminal value scorer design:

| Output / loss | Role |
|---|---|
| `p_affinity` | terminal / near-bound candidate-level pAffinity readout |
| `affinity_sigma` | optional uncertainty from small Gaussian NLL |
| `affinity_type_logits` | binary `Kd/Ki-like` versus `IC50-like` reporting/calibration |
| affinity value loss | terminal / near-bound candidate objective only |

The implemented scorer is
`multiflowdock/models/terminal_affinity_scorer.py` with
`scripts/train_terminal_affinity_scorer.py` and
`configs/train_terminal_affinity_value_pdbbind_v1.yaml`. It trains an
under-30M from-scratch scorer with a frozen Static Trunk context. It is not just
a residue-distance head: the scorer uses Static Trunk `z_lr` pair priors,
route-weighted residue single readout, contact/distance/NCI/uncertainty pair
semantics, chi/resframe relevance priors, protein atom/site top-K attention, a
small local equivariant atom-site direction encoder, ligand seed-to-candidate
conformational deformation proxy encoding, ligand chemistry features, and
residual spatial-chemical pair fusion. Binding Likelihood / bind-vs-nonbind is
reserved for a future separate ~10M module and is not implemented or trained.

Current safety defaults: `dedup_pdb=1`, `init_value_bias_from_labels=1`,
`affinity_nll_warmup_epochs=1`, and
`trust_cold_prot_atom_feature_order=0`. The cold holo-aligned protein atom path
therefore uses cold atom coordinates and residue indices first, but it will not
silently attach `prot_atom_feat` or side-chain/backbone flags unless atom order
has been audited and the trust flag is enabled. Training metrics should monitor
`protein_atom_feat_used`, `sidechain_flag_used`, `backbone_flag_used`,
`ligand_chem_used`, `ligand_deformation_used`, `torsion_quad_used`,
`atom_site_valid_frac`, `local_eq_pool_edge_frac`, and ligand-protein
distance/clash sanity fields. No validation split is added in this branch.

After the first smoke run, selected edge distances were too broad to interpret
directly. The scorer now reports raw geometry metrics (`raw_lig_res_*`,
`raw_lig_prot_atom_*`) before selected-edge construction, then builds selected
edges with pair-level near ligand-residue and ligand-protein atom/site evidence
first, plus capped Static Trunk route/contact/NCI supplements. The active edge
pool controls are `affinity_pair_radius`, `affinity_contact_radius`,
`affinity_static_top_edges`, `affinity_far_context_edges`, and
`affinity_max_pair_edges`. Retired residue-crop knobs have been removed; only
these pair-level controls affect the active edge pool.

Current risk if enabled too early:

```text
same protein-ligand pair + arbitrary sampled x_t -> same assay pAffinity label
```

This can make a head learn a protein/ligand identity prior instead of a
structure-conditioned final-candidate score. Affinity training belongs to the
separate terminal scorer or a
future explicit terminal supervision mode:

```text
off
terminal_only
near_bound
generated_final
```

The near-bound condition must respect the actual project time/noise convention;
do not assume high or low `t` means bound without checking the sampler. The
current implementation uses a separate scorer with frozen Static Trunk context
rather than gradients into the generator.

The energy/clash path is not a full learned physical energy function. It is an
optional auxiliary regularizer that can compute simplified quantities such as:

```text
E_clash / E_rep / E_elec / E_attr / E_dir / E_total
energy force on ligand atoms
translation / rotation / torsion alignment directions
chi torque statistics
```

Implementation boundary:

```text
current E_rep/E_clash = soft near-contact repulsion, not overlap-only clash
current normalization = per ligand atom, still sensitive to protein-site density
passive steric context = softplus of nonnegative overlap, with a nonzero baseline
energy-gradient alignment = first-order repulsion direction, not proof against ligand escape
direct energy coverage = ligand translation/rotation/torsion and local protein chi
no direct energy loss = residue-frame protein motion
```

Before any nonzero energy weight is used, detached diagnostics must distinguish
soft repulsion from true overlap and compare energy teachers with the matching
FM targets under valid masks and stage/noise bins. The first behavior-changing
test must be an isolated low-noise, repulsion-only smoke with pocket retention,
contact recovery, RMSD, and trajectory checks. Do not combine that smoke with
CoFlow/CB, scale, target, or architecture changes.

Use this path for controlled refinement or RL/post-training reward design. Do
not describe broad supervised training as primarily optimized by a physical
energy unless the active command has nonzero energy weights and metrics support
that claim.

## 3. Historical Stage A Full-Data Training Policy

At that stage, the default run was Stage A for the BRSE3/e3nn TP-lite decoder
upgrade rather than the older CoFlow-on continuation:

```text
old weak-NCI checkpoint -> backbone-only load
new strict_se3_decoder.* -> cold start
CoFlow online decoy / CoFlow losses / CB bridge -> off
weak NCI / interaction losses -> on
auto-OOM wrapper discovers outlier samples dynamically
```

The authoritative current data roots, which supersede the roots used by that
historical command, are:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

Current active formal data line:

```text
default formal line:
  Apo2Mol clean + Apo2Mol recovered + APObind clean + APObind recovered

controlled ablation:
  Apo2Mol clean + Apo2Mol recovered
```

Historical Stage A command invariants:

```bash
--config "$PROJECT/configs/train_coflowdock_apo2mol.yaml"
--cache_roots "$CACHE_A" "$CACHE_B" "$CACHE_A_REC" "$CACHE_B_REC"
--steps_per_epoch 0
--batch_size 1
--grad_accum_steps 6
--lr 3.0e-7
--lr_mult_backbone 0.05
--lr_mult_strict_se3_decoder 2.00
--ddp_timeout_sec 60
--resume_shape_safe 1
--resume_load_optimizer 0
--resume_load_scaler 0
--load_backbone_only 1
--resume_force_decoder_cold_start 0
--resume_reset_epoch_counter 1
--resume_keep_step_counters 0
--resume_exact_within_epoch 0
--decoder_impl strict_se3
--strict_se3_hidden_dim 1632
--strict_se3_use_e3nn_tp 1
--use_coflow_online_decoy 0
--coflow_online_decoy_prob 0.0
--coflow_lig_tor_target_mode current_geom
--coflow_res_tr_target_mode current_geom
--enable_fullres_outputs 1
--enable_fm_protein_fullres_path 1
--enable_lowrank_domain_motion_head 1
--lowrank_domain_num_modes 4
--enable_allres_chi_head 1
--allres_chi_k 4
--enable_cb_coflow_bridge 0
--dof_cb_ramp_start_epoch 0.0
--dof_cb_ramp_end_epoch 0.75
--dof_cb_min_scale 0.00
--dof_global_ramp_start_epoch 0.0
--dof_global_ramp_end_epoch 0.50
--dof_global_min_scale 0.50
--dof_local_ramp_start_epoch 0.0
--dof_local_ramp_end_epoch 1.50
--dof_local_min_scale 0.25
--dof_coflow_min_scale 0.00
--dof_refine_min_scale 0.30
--dof_hard_refine_ramp_start_epoch 1.00
--dof_hard_refine_ramp_end_epoch 3.00
--dof_hard_refine_min_scale 0.00
--w_fullres_res_tr 0.025
--w_fullres_res_rot 0.020
--w_fullres_chi 0.020
--w_lowrank_res_tr 0.030
--w_lowrank_res_rot 0.015
--w_coflow_lig_tor 0.0
--w_coflow_lig_tor_amp 0.0
--w_coflow_lig_tor_sign 0.0
--w_coflow_lig_tor_underamp 0.0
--w_coflow_res_tr 0.0
--w_coflow_res_rot 0.0
--w_coflow_chi 0.0
--w_torsion 1.0
--w_torsion_amp 0.50
--w_torsion_sign 0.20
--w_inter_pair 0.03
--w_inter_dist 0.02
--w_inter_geom_dist 0.01
--w_inter_geom_angle 0.005
--w_inter_geom_angle2 0.005
--w_inter_geom_offset 0.005
--enable_affinity_labels 0
--sample_policy all
--sample_strict_dedup 0
--field_k_nearest_anchors 24
--field_k_la_max 64
--field_k_lr_max 64
--current_pose_flex_top_k 16
--flex_context_res_top_k 24
--flex_max_atoms 384
--flex_max_chi 48
--flex_max_flex_atoms 384
--flex_max_candidate_pairs 384
--flex_max_safe_total_local_atoms 640
--inter_candidate_topk_per_lig 3
--skip_oom 1
--oom_max_retries 1
--save_latest_every_steps 1
--save_optimizer_in_step_ckpt 0
--save_scaler_in_step_ckpt 0
```

Stage A starts with an empty `auto_oom_blacklist.txt`; the wrapper appends
outlier sample ids after parseable OOM/native-fault events. For unattended
runs, use
`scripts/train_auto_oom_resume.py` as described in
`05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md`.

When using the auto-OOM wrapper, use a fixed end epoch rather than raw
`epochs_add`, for example `--fixed-end-epoch 10`, so a restart from a newer
checkpoint does not accidentally add another 10 epochs.

## 4. Clean-Only Variant

For a cleaner baseline, use only:

```bash
--cache_roots "$CACHE_A" "$CACHE_B"
```

For an Apo2Mol-only controlled run, use:

```bash
--cache_roots "$CACHE_A" "$CACHE_A_REC"
```

Everything else should stay the same. These variants are ablations, not the
current broad four-root formal line.

## 5. Resume Rules

Use this for N more epochs:

```bash
--resume "$CKPT" \
--epochs_add N \
--resume_reset_epoch_counter 0 \
--resume_keep_step_counters 1
```

Do not use `--resume_reset_epoch_counter 1` for formal continued training. That
option is only for intentionally starting a new warm-start experiment whose
epoch numbering should begin at 0.

## 6. First Things To Inspect After Launch

```bash
grep -E "RESUME|EPOCH_RANGE|DATASET|steps_per_epoch|coflow_lig_tor_target_mode|Traceback|RuntimeError|CUDA out of memory|NaN|nan" \
  "$OUTDIR/run.log" | tail -200
```

Expected:

```text
resume is continuous
coflow_lig_tor_target_mode=current_geom
steps_per_epoch is auto/full-dataloader, not an arbitrary short smoke value
all cache roots contribute samples
no Traceback / OOM / NaN
```

## 7. What Not To Do

- Do not switch formal training back to `coflow_lig_tor_target_mode sidecar`.
- Do not increase CoFlow ligand torsion to full strength until the low-weight
  run is stable.
- Do not judge recovered-cache quality by training loss alone. Track recovered
  subset behavior separately if possible.
- Do not use a short `steps_per_epoch` when the goal is full-data training.
- Do not reset epoch numbering during continued formal training.

## 8. Static Constraint Trunk Configuration

Use the normal base config followed by the route-free Static Trunk overlay:

```bash
--config configs/train_coflowdock_apo2mol.yaml \
--config configs/train_coflowdock_static_trunk.yaml
```

The V5 Trunk has three shared-weight stages, each executed three times in the
migration-safe profile:

```text
protein/ligand intra recycle (3)
-> global distogram/route belief recycle (3; earlier passes detached)
-> distogram-derived pocket route and broad-pocket selection
-> dense Pairformer inside the predicted broad pocket
-> pair-confidence/diversity sparse selection
-> sparse Cross-Block recycle and refined Z_lr (3)
```

The default Trunk objective is intentionally small:

```text
w_static_distance = 1

L_distance =
    balanced all-pair global distogram CE
  + static_distance_pairformer_refine_weight
      * balanced broad-Pairformer distogram CE
  + static_distance_sparse_refine_weight
      * balanced final sparse-refinement distogram CE
```

All terms share the same 2-48 A bins and adjacent-bin soft targets. The global
term covers every ligand atom x residue pair, is normalized per complex, and
uses capped bin and near/mid/far balancing. The two local terms have independent
weights/schedules and raw-loss logs; they train one
distance semantics at progressively finer resolution rather than introducing
extra task heads.

`route_logits_res` is top-m pooling of distogram proximity and
`route_logits_anchor` is normalized residue-route aggregation. Contact,
legacy 8-bin distance, and uncertainty are deterministic distogram views.
Independent broad/refined/uncertainty losses are retired. The old NCI and DOF
relevance heads are removed; their public fields are parameter-free neutral
tensors only, preserving trained terminal scorer input shapes. Nonzero
`w_static_nci` or static DOF-relevance loss weights are rejected.

Default Trunk pretraining also enables a small `w_static_anchor_route=0.08` CE
to supervise coarse pocket localization explicitly. Optional locator
fine-tuning may additionally enable `w_static_center` and `w_static_rank`.
Diagnose all of them through `static_anchor_topK_hit` and
`static_anchor_dcc_*`.

For the checkpoint-compatible V5 Rank-1 Stage-3A calibration, load
`configs/train_coflowdock_static_trunk_rank1_stage3a.yaml` last. Its added loss
is:

```text
good       = anchor DCC < static_anchor_positive_cutoff
non_good   = anchor DCC >= static_anchor_positive_cutoff

L_top1_rank = softplus(
    static_top1_rank_margin
    - max(score[good])
    + max(score[non_good])
)
```

The loss is active only when both sets exist. It is intentionally different
from the legacy `w_static_rank` objective: it uses the best individual good
anchor, and every non-good anchor—including the 6-10 A gray zone—can be the
hardest competitor. `w_static_top1_rank` defaults to zero, so existing runs and
checkpoints retain their old behavior. This is loss-only endpoint supervision;
it does not feed holo coordinates, good masks, or candidate identities into
Static forward.

The maintained first Stage-3A entry is
`scripts/launch_static_trunk_v5_rank1_stage3a.py`. It reuses the source run's
recorded child command and clean-seed/cache contract, but creates a new output
directory and performs a model-only warm start. It must not load the old
optimizer/scaler or preserve old counters because the objective distribution
and learning rates changed. The default budget is 2,000 microsteps per rank at
gradient accumulation 2, i.e. 1,000 optimizer updates on GPUs 2,3. Automatic
OOM restarts within the new run restore that new run's optimizer/scaler and
exact offset.

For isolated training add:

```bash
--config configs/train_coflowdock_static_trunk_only.yaml \
--config configs/train_coflowdock_static_trunk_global_distogram.yaml
```

The Static-only overlay defaults to the dynamic-free fast path and the
`cost_balanced` DDP sampler. Before a two-rank smoke, run
`scripts/check_static_ddp_contract.py` and
`scripts/check_static_only_logging_contract.py`. Then run
`scripts/check_static_trunk_v5_contracts.py --device cuda` and use
`scripts/run_static_trunk_v5_global_belief_recycle_smoke1000_gpu23.sh` as the
maintained 1000-microstep/200-update server entry. Before training, that script
runs a cost-stratified real-cache internal V5 one-pass/three-pass zero-feedback
canonical-output/edge equivalence audit. This proves the current implementation's
zero-feedback identity; it is not a golden-output comparison against a separately
preserved V4 source tree. After smoke completion, run
`scripts/run_static_trunk_v5_fixed_audit256_gpu2.sh`; V5 cannot enter long
training until its matched V4/V5 and pass0/pass1/final promotion thresholds pass.
Also run `scripts/run_static_trunk_v5_memory_stress32_gpu2.sh` on the highest-cost
non-blacklisted cases. Base Static configs remain V4/one-pass; V5 requires its
migration overlay last. Stage
tracing is useful for smoke/debug runs but should
be disabled explicitly for a stable long run when its per-event file I/O is no
longer needed.

The old `train_coflowdock_static_trunk_distance_only_continue.yaml` was
selected-edge-only and has been deleted.

V2 run9 Static checkpoints require `static_arch_migration=1`,
`resume_shape_safe=1`, `resume_load_optimizer=0`, and
`resume_load_scaler=0`. Unchanged Trunk intra/global/sparse blocks,
`static_fusion.*`, and every dynamic Backbone/Strict-Decoder tensor are reused;
only ligand-geometry residuals and the bounded local Pairformer cold-start.
Use the four explicit Static LR groups and verify their printed parameter counts
and actual LR before the first optimizer step.

Current V4->V5 migration instead reuses the complete V4 Trunk and cold-starts
only `global_recycle_{pair,distance,route}_adapter` plus their three scales.
Use `configs/train_coflowdock_static_trunk_v5_migration.yaml`; reset optimizer,
scaler, epoch, global step, optimizer step, and Static architecture step. The
new recycle group uses `lr_mult_static_trunk_new_global_recycle=2.0` with a
200-update linear warmup, while reused V4 groups retain their explicit lower
LRs. The smoke must print parameter counts and actual LR for every group.

Do not set `static_trunk_use_cache=1` while `static_trunk_trainable=1`. Frozen
evaluation caching is supported through `multiflowdock.data.static_trunk_cache`;
joint training always recomputes static outputs.

For an S2-to-joint unfreeze, use separate optimizer multipliers:
`lr_mult_static_trunk` for the pretrained apo/seed Trunk and
`lr_mult_static_fusion` for the zero-last conditioning adapter. The latter
defaults to the former for old commands. A joint run should deliberately set a
smaller Trunk multiplier and a larger adapter multiplier, then reset optimizer
state because the optimizer group layout changes.

## 9. Joint Pocket Locator Configuration

Use this mode when the goal is to train pocket proposal / calibration before
resuming pocket-internal full-DOF refinement:

```bash
--config configs/train_coflowdock_apo2mol.yaml \
--config configs/train_coflowdock_static_trunk.yaml \
--config configs/train_coflowdock_joint_pocket_locator.yaml
```

The mode sets:

```text
pocket_locator_joint=1
pocket_locator_only_forward=1
pocket_locator_freeze_decoder=1
```

and trains `static_trunk.*`, all Backbone-side `static_fusion.*` token/pair/
route adapters, and `backbone.*` by default. Decoder-only pair adapters stay
frozen because locator-only bypasses the Strict Decoder. The
trainer force-zeros FM
pose/torsion/protein DOF losses, interaction losses, energy/clash losses,
CoFlow/CB losses. The strict decoder is
preserved for later refinement and is bypassed by the model forward.

The mixed current-state sampler creates four state families:

```text
true-pocket      ligand center near the true holo pocket
pred-pocket      ligand center near a Static Trunk anchor proposal
wrong-pocket     ligand center near a wrong/far anchor
far-global       ligand center at a global far anchor
```

The loss is still endpoint-supervised:

```text
w_static_anchor_route / w_static_*  -> Static Trunk prior semantics
w_belief_anchor / w_belief_res      -> dynamic p_anchor / p_res belief
w_belief_entropy                    -> optional early multi-pocket entropy
```

Optional `pocket_locator_recenter_multistep_prob` runs a second locator-only
forward after shifting the current ligand center toward the first-step
`p_anchor` center. This supports multi-step pocket-belief contraction in
training without turning the model into an RL controller. In DDP, the trigger is
rank-synchronized: rank 0 samples the optional step2 flag and broadcasts it, so
all ranks either run or skip the extra forward together.

## 10. R0 Pocket-Local Full-DOF Refinement Configuration

Use this mode only after locator/top1 pocket proposal is good enough and the
goal is to test pocket-internal refinement coverage:

```bash
--config configs/train_coflowdock_apo2mol.yaml \
--config configs/train_coflowdock_static_trunk.yaml \
--config configs/train_coflowdock_pocket_refine_R0_oracle.yaml
```

The mode sets:

```text
pocket_refine_joint=1
pocket_refine_mode=oracle
pocket_locator_joint=0
```

This separation is mandatory. `pocket_locator_joint=1` is a locator-only mode
and force-zeros full-DOF, interaction, energy/clash, CoFlow, CB, and affinity
losses. `pocket_refine_joint=1` keeps the strict decoder active and applies the
normal FM/full-DOF losses to oracle-local pocket starts.

R0 uses `c_rdkit_torsion_fullpose_repair`, clipped local translation, random
rotation, and local torsion corruption. CoFlow, ColdBridge, affinity, and
energy/clash are intentionally off in the R0 overlay. Static Trunk/Fusion and
Backbone may still train at low learning-rate multipliers so refinement context
can adapt without destroying locator priors.

R0 adds no model parameters and does not require cache migration. It adds only
config fields, loss weighting, and monitoring:

```text
pref_active
pref_current_center_dcc
pref_res_cover
pref_res_precision
pref_atom_cover
pref_atom_precision
pref_atom_contact_res_cover
pref_inter_pair_coverage
pref_candidate_pairs
pref_full_dof_weight
```

Interpretation:

```text
pref_res_cover              true pocket residues covered by decoder local_res
pref_atom_cover             native protein atom contacts covered by local atom context
pref_atom_contact_res_cover native atom-contact parent residues covered by local_res
pref_inter_pair_coverage    sidecar-positive candidate pairs matched by interaction loss
pref_full_dof_weight        effective scalar applied to dynamic full-DOF losses
```

Historical R0a gate: in oracle mode, `pref_full_dof_weight` was expected to be
1.0 unless explicitly gated by low coverage. The 500-1000-step smoke was used to
diagnose local context budgets, candidate-pair construction, full-DOF losses,
and decoder/head gradients before later refinement. That gate is complete and
must not be rerun as the current project action. The then-planned next stage was
R1 oracle-local warmup followed by good-pred-local / hard-pred-local refinement,
not wrong/far-global relocation training.

### 10.1 R0a correction after code review

Historical configuration note: `configs/train_coflowdock_pocket_refine_R0_oracle.yaml` was corrected into the R0a coverage-smoke profile. It kept `dof_schedule_enable: 0`, `hard_refine_enable=0`, Static Trunk auxiliary losses at zero, Static Trunk frozen, and fullres / low-rank receptor losses at zero. Added diagnostics included `pref_native_contact_res_recall_4p5`, `pref_native_contact_res_recall_6A`, `pref_native_contact_res_recall_8A`, `pref_active_chi_contact_res_coverage_*`, `pref_local_res_cap_hit`, `pref_local_atom_cap_hit`, and `pref_candidate_pair_cap_hit`. `pref_inter_pair_coverage` was a diagnostic rather than a main FM-loss gate. This is historical documentation, not a current launch instruction.

### 10.2 R1a oracle-pocket ligand-first refinement

After R0e atom-rescue failed to improve online interaction coverage beyond the
earlier expanded-context R0d result, the next generator step at that historical
stage was R1a:

```text
oracle-pocket ligand-first full-DOF warmup
```

R1a uses the same base/static/R0 oracle overlays but changes the training
intent:

```text
main active losses:
  w_trans
  w_rot
  w_torsion
  w_torsion_amp
  w_torsion_sign

weak auxiliary losses:
  w_chi
  w_chi_step
  w_inter_pair
  w_inter_dist
  w_inter_geom_dist

intentionally zero:
  w_fullres_res_tr
  w_fullres_res_rot
  w_fullres_chi
  w_lowrank_res_tr
  w_lowrank_res_rot
  w_energy_clash
  w_energy_chi_torque
  all CoFlow / ColdBridge / affinity weights
```

This is not yet the stage for full protein residue-frame or low-rank receptor
motion. Protein side-chain chi is present only as weak local response. The
reason is practical: R0 coverage is sufficient to start ligand pose/torsion
learning inside the pocket, while interaction/local-residue coverage is still
too imperfect to let NCI guidance dominate or to open all receptor DOFs.

Recommended R1a diagnostics:

```text
cos_t / rel_t_err / loss_t
cos_r / rel_r_err / loss_r
cos_th / torsion_sign_acc / torsion_amp_ratio / loss_th
pref_res_cover / pref_atom_cover / pref_atom_contact_res_cover
pref_inter_pair_coverage as weak auxiliary health, not the main success metric
grad_norm_strict_se3_decoder and torsion/allres-chi head gradients
```

Known command pitfall:

```text
--save_latest_every_steps is a 0/1 switch in the current generator trainer.
Do not pass 10, 100, or any interval value. Use --save_latest_every_steps 1
and set checkpoint cadence with --save_every_steps.
```

Formal full-dataset epoch checkpoint policy:

```text
Unless the user explicitly requests another cadence, every long run expressed
in complete epochs must retain one periodic step checkpoint per 2000 successful
optimizer updates. This cadence is independent of the rule that every formal
epoch is one complete pass over the post-selection training dataset.

The current trainer implements --save_every_steps in batch/global-step units,
not optimizer-step units. Therefore launch commands must convert the policy as:

    --save_every_steps = 2000 * grad_accum_steps

Examples:
    grad_accum_steps=1 -> --save_every_steps 2000
    grad_accum_steps=2 -> --save_every_steps 4000

Keep --save_latest_every_steps 1 for the rolling latest alias. The retained
ckpt_step*.pt cadence and the rolling latest/interrupt checkpoints serve
different purposes. Command preflight must report both grad_accum_steps and the
derived batch-step interval, and verify the resulting checkpoint metadata in
optimizer_step units.
```

Command preflight requirement:

```text
Every long training command must make phase-critical objective weights explicit.
Do not rely on config defaults for weights that define the requested phase.
```

For R1b / broadfix / full-DOF refinement, explicitly include and verify:

```text
--w_trans
--w_rot
--w_torsion
--w_torsion_amp
--w_torsion_sign
```

If the run is intended to strengthen torsion, check the final run logs or
`dof_activity` fields for the effective values before interpreting training
effect. A command that omits these weights may quietly run with older
conservative defaults, for example `w_torsion=0.80`,
`w_torsion_amp=0.10`, and `w_torsion_sign=0.05`, even when the intended phase
was strong-torsion R1b.

Before any `b_rdkit_bias` or `c_rdkit_torsion_fullpose_repair` command, the
cache must satisfy the explicit sidecar contract:

```text
sidecar_version = rdkit_torsion_sidecar_v0.2
crystal_theta_convention = rdkit_signed_dihedral
pool_theta_convention = rdkit_signed_dihedral
```

Target construction now fails fast on v0.1, unversioned, or mixed-convention
sidecars. This is intentional; command preflight must point `--cache_roots` at
the migrated clean roots. `resume_shape_safe` and model checkpoint loading do
not migrate data semantics.

### 10.3 Broad interface crop and shell-aware receptor losses

For pocket-local refinement after locator/R0/R1a warmup, the project now has a
checkpoint-compatible overlay:

```text
--config configs/train_coflowdock_broad_interface_crop.yaml
```

It changes no model parameter shapes and does not require cache migration. It
widens the local interface construction from residue-center-heavy selection to
label-free ligand-atom to protein-atom proximity:

```text
pocket_local_broad_crop_enable
pocket_local_broad_res_shell
pocket_local_broad_atom_shell
pocket_local_broad_pair_shell
pocket_local_broad_prior_topk
pocket_local_broad_keep_all_lig
pocket_local_broad_per_lig_pair_min_k
pocket_local_broad_active_chi_from_local_res
pocket_local_broad_ignore_chi_mask
```

The old local builder remains available by leaving
`pocket_local_broad_crop_enable=0`. With broad crop enabled, the key monitoring
fields are:

```text
pref_broad_res_raw_n / pref_broad_res_final_n / pref_broad_res_cap_hit
pref_broad_atom_raw_n / pref_broad_atom_final_n / pref_broad_atom_cap_hit
pref_broad_candidate_pair_raw_n / pref_broad_candidate_pair_final_n
pref_broad_candidate_pair_cap_hit
pref_broad_res_min_dist_mean / pref_broad_res_min_dist_p90
```

Shell-aware receptor loss weighting is controlled by:

```text
receptor_shell_loss_enable
receptor_shell_interface_radius
receptor_shell_near_radius
receptor_shell_outer_radius
fullres_loss_interface_weight
fullres_loss_near_weight
fullres_loss_outer_weight
fullres_loss_far_weight
lowrank_loss_interface_weight
lowrank_loss_near_weight
lowrank_loss_outer_weight
lowrank_loss_far_weight
fullres_chi_loss_interface_weight
fullres_chi_loss_near_weight
fullres_chi_loss_outer_weight
fullres_chi_loss_far_weight
```

Use this to train protein motion hierarchically: strong side-chain/frame
supervision in the ligand-induced interface, weaker supervision in the nearby
shell, light coarse supervision outside, and low far-region weight. This is a
loss/mask policy, not a new protein-motion head.

Implementation note: in broad-crop mode, `local_res_min_dist` is overridden by
the ligand-atom to protein-atom residue minimum distance from the broad
selector. Chi and flexible-atom caps use the same atom-level distance override.
This avoids reintroducing residue-center distance for long side-chain contacts.
Low-rank/domain-like receptor losses have their own shell weights and should
keep more outer/far contribution than fullres frame losses so they remain
global/cooperative rather than becoming a pocket-mean-motion head.

## Torsion StateFlow V3 Overlay

Historical first-run contract: `configs/train_coflowdock_torsion_stateflow_v3.yaml`
was validated with the two clean `_torsion_v02` roots. It activates final
velocity, endpoint circular, endpoint-velocity, balanced sign, log-amplitude,
paired velocity, antisymmetry, and flip-margin objectives, with persistent
V3-only warmup followed by conservative joint unfreezing.

For reproducing a fresh V3 experiment, execute:

```bash
python tools/check_torsion_stateflow_v3_contract.py
```

The first smoke must show `[V3_RESUME]` with no non-V3 mismatch, no synthetic
fallback, finite V3 losses, nonzero `grad_norm_torsion_stateflow_v3`, and zero
or absent retired torsion-head gradients. `save_latest_every_steps` remains a
boolean-like switch; use `save_every_steps` for retained checkpoint cadence.

## Fixed-100 All-DOF Capacity Diagnostic

The July 16 diagnostic overlays are:

```text
configs/train_coflowdock_overfit100_all_dof.yaml
configs/train_coflowdock_overfit100_capacity_optim.yaml
```

Load the optimizer overlay after the all-DOF overlay. This branch uses an
immutable 100-complex clean-two-root manifest, oracle-pocket starts, bf16,
batch/accum `1/1`, no OOM skipping, and corrected v0.2 torsion targets. It
freezes Static Trunk while training Static Fusion, Dynamic Backbone, Strict
Decoder, Torsion V3, local/all-res chi, full-res frame, and low-rank heads.
Locator, interaction/NCI, CoFlow, ColdBridge, energy, and affinity objectives
are explicitly zero.

This is a warm-start capacity diagnostic, not a production continuation and not
a random-initialization memorization claim. Handoff evidence reports 15,000
updates and a matched fixed-state comparison across start/step5000/step15000.
The strongest improvements were torsion, protein frame, and low-rank motion;
local chi stayed flat. At that historical handoff, the proposed next step was a
chi-only controlled audit followed by matched closed-loop evaluation. The
2026-07-27 Static V5 promotion sequence now supersedes that action.

## Timed Stage-3A Pocket-Recovery Continuation

`scripts/launch_static_stage3a_pocketrec_timed.py` is the strict launcher for
resuming a stopped two-GPU Static Rank-1 Stage-3A run on GPUs `0,1,2,3` and
switching to GPUs `2,3` at an absolute timestamp while the pocket-recovery v2
observer is active. It preserves model/optimizer/counters, the RDKit
min-energy seed contract, Stage-3A losses, blacklist, and effective global
batch. It changes no loss, target, PT/cache, model shape, or checkpoint schema.

The cost-balanced sampler is not sample-identity-stable across world-size
changes. This launcher therefore restarts the current epoch from batch zero at
both world-size transitions. The previously consumed partial epoch is recorded
as abandoned in the controller manifest and is not presented as a complete
dataset pass. Formal training remains `--steps_per_epoch 0`.

Before launching, it requires the source wrapper to be stopped and runs the
pocket-recovery v2, DDP aggregation, Static-only logging, and resume-zero
contracts. Both phase output directories and the controller directory must be
new and remain under `/home/dataset-local/data_local/wuzheyu/outputs/`.

An explicit `resume_completed_steps_in_epoch_override=0` means restart the
selected epoch from its first batch. It must not be normalized by truthiness:
`0` is a valid boundary, while `-1` alone means fall back to checkpoint
metadata. The trainer preserves this distinction through
`_normalize_resume_override`.
