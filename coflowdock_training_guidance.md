# CoFlowDock Training Guidance

## 2026-09-12 Dynamic V3 target migration gate

The fixed16 endpoint audit selected the same-seed best-legal reachable policy.
For new training, pass:

```text
--ligand-endpoint-target-policy best_legal_reachable_v1
```

This is a target-semantic migration.  Use a new output directory and a fresh
optimizer/scaler/counter trajectory; a compatible V3 checkpoint may be used
only as weights initialization.  PT V2 is not rebuilt and model tensor shapes
do not change.  Old checkpoints without policy metadata are interpreted as
`measured_holo_minus_seed_v1`.  Before population expansion, run one real-PT
CUDA forward/backward/update/integration smoke and confirm the logged A/B
selection counts and chosen endpoint RMSD are finite. Pass the same
`--ligand-endpoint-target-policy best_legal_reachable_v1` to
`scripts/check_dynamic_v2_contract.py`; without it the checker retains the
historical measured policy. Audit and training share the strict-improvement
selector: ties or invalid B retain A, while a cache missing the B artifact
fails explicitly. Training A/B counters are rank0 local-batch snapshots every
10 updates; do not use them as exact 512/128 population statistics.

## 2026-09-11 Dynamic V3 bounded capability gate (completed)

One final pre-expansion data/target gate is implemented, but it is not another
model diagnostic or training run. Run
`scripts/audit_dynamic_v3_endpoint_targets.py` on the exact fixed16 rows. It
must replay the current measured torsion target and the stored bounded
optimized reachability witness through the same Dynamic Torch decoder, verify
optimized-coordinate parity, and report canonical plus symmetry-aware
reachability/Kabsch RMSD. Optimized candidates must also pass finite geometry,
chirality, bond invariance and identifiable-rotation checks. Read
`execution_status` and `target_decision` separately; execution PASS is not a
recommendation to change the target.
Do not call the optimized witness a global optimum and do not change training
targets from this tool. A target migration requires a separate decision only
if the replay is parity-clean, consistently no worse and materially better.
Otherwise retain the measured target and proceed to controlled population
expansion. This gate requires no checkpoint, GPU, Equiformer or PT rebuild.

First run the real-PT official EquiformerV3 CUDA contract.  If it passes,
initialize V3 from the protected geometric V2 denoiser by rebuilding only
ligand rotation and protein chi.  This is weights-only with fresh optimizer,
counters and output directory, not exact resume.

The completed learning gate used fixed16, two GPUs, batch one per rank, no
accumulation and 300 complete appearances per row: 4,800 sample exposures and
2,400 optimizer updates. Keep all six unit-weight FM losses, `apo_near_v1`,
`startup_mixture_v1`, true-pocket curriculum and no Static context.  Do not
simultaneously change LR, clipping, noise, targets or loss weights.  Promotion
requires matched startup/trajectory evaluation showing rotation and chi gains
without material regression of translation, torsion or protein frame.

This bounded gate is now complete. The matched K=10 evaluation selected 20
steps: Candidate-0 reached <2 A for 3/16 and oracle best-of-10 for 11/16, while
30 steps did not improve coverage. Treat oracle best-of-10 strictly as a
true-pocket memorized sampling upper bound. Do not tune integration steps or
continue fixed16 training by default. After the endpoint-target audit, the next training action is a controlled
population expansion with the same V3 architecture, PT V2, six losses,
source/path semantics and 20-step evaluation protocol; confidence/ranking is
not yet a substitute for generator generalization.

## 2026-09-09 Dynamic geometric-readout V2 promotion gate

The implemented Dynamic architecture V2 is not yet authorized for full-data
training. Run exactly this evidence sequence:

```text
real PT + official EquiformerV3 CUDA contract
  -> fresh fixed64 / 2,048-update memorization run
     initialized weights-only from protected V4 final
  -> matched fixed64 teacher-forced and 16-step rollout evaluation
  -> decide full-data promotion
```

The fixed64 run uses `startup_mixture_v1` with `apo_near_v1`, all six unit-weight FM losses, true
pockets as training curriculum, no Static context, fresh optimizer/counters and
a new output directory. V4 is not an exact resume: unchanged tensors are reused,
four rebuilt head prefixes are freshly initialized, and the expanded frame
input copies seven old columns with four new columns zero initialized. PT V2,
Frozen Static and the constrained V4 state/integrator must not be changed during
this gate. A completed run is not a PASS unless matched evaluation demonstrates
material improvement over zero velocity and the V4 baseline, especially at
startup for ligand rotation, protein frame translation/rotation and protein
chi.

Positive-time protein sources are bounded apo-near noise, while exact t=0
curriculum is the real apo start. Preserve the chosen labelled chi endpoint
without a second symmetry-period wrap. Source policy/noise are part of the
training record. Evaluate exact-apo paths/rollouts against V4 and optionally
nearby-source teacher states with the same evaluator; feature sensitivity alone
does not establish recovery away from the training path.

## Checkpoint component ownership

All new training obeys `train who, save who`. Static Trunk and denoiser weights
are never stored in one new model checkpoint. Filenames must encode module and
scope (`trunk-only`, `denoiser-only`, or a pair-UID-bound `joint`). A joint run
produces a synchronized pair of separate files. Run-local periodic checkpoints remain in their run
directory; the shared `/home/dataset-local/data_local/wuzheyu/outputs/ckpt`
archive receives only the final, graceful-interrupt, or successfully written
emergency component checkpoint. Its only direct module directories are
`trunk/` and `denoiser/`. Weights-only split artifacts cannot be used as exact
resume checkpoints.

The historical E6 split has executed on the server. Its 1,447-tensor Trunk and
466-tensor denoiser files share pair UID
`2a9fbbae723869b7f3c3afe5000abc63b19027cd2043f28b7b1bdb2768714064`,
and their merged state reproduced all 1,913 source tensors bit-for-bit. This
closes only the legacy weights split; it does not close future component-local
optimizer/scaler/RNG/counter serialization and exact resume.

Last updated: 2026-09-01

## 2026-09-01 frozen Static handoff

The cap-2048 recall-safety adaptation completed three full natural epochs from
the protected E9 Trunk with fresh optimizer/scaler/counters. The epoch-2
Trunk-only checkpoint subsequently passed the exact matched fixed512 replay at
the frozen `tau_low=-1`, cap 2048 setting. Conditional/end-to-end pair recall
reached 87.40%/84.30%; all four pair shells and Apo2Mol/APObind/high-cost
subgroups improved slightly over E9, while >=10 A pollution decreased slightly
to 49.71%. The improvement is real but near plateau.

Use the archived checkpoint below as the frozen Static upstream for subsequent
PT V2 compatibility work and the rebuilt Dynamic/denoiser:

```text
/home/dataset-local/data_local/wuzheyu/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt
sha256=50983c7412448d9a4f9141fbb4226b9eb3cf095f480e0b791e6b4e7d34cc2b5e
```

Do not continue Static training or change `tau_low`/cap by default. Preserve
the accepted recall-first limitation: APObind/high-cost pair recall remains
lower, high-cost remains cap-bound and about half of selected pairs are >=10 A.
The downstream module may consume this checkpoint, but must separately prove
load/interface compatibility, nonempty finite final Static context and blind
closed-loop docking behavior.

## 2026-08-31 E9 recall-safety cap-2048 adaptation gate

The repaired fixed512 replay proves that `recall_safety_v1` now executes as
configured. At cap 1024 it preserves every Broad-reachable U8 residue and every
ligand atom, but preserves only 74.16% of Broad-reachable U8 pairs. APObind and
high-cost rows are the active bottleneck; the high-cost quartile is cap-bound on
100% of valid rows. This is sufficient for routing implementation validation,
not for the owner's pair-level high-recall promotion target.

The same-manifest cap sweep has completed and calibration selected 2048. Its
held-out conditional pair recall is 86.96% overall, 93.36% for Apo2Mol, 83.05%
for APObind and 77.44% for high-cost. This materially recovers pair coverage at
the accepted cost of 49.81% >=10 A pair pollution and higher Sparse compute.

The bounded 200-update cap-2048 Phase-II smoke from the E9 Trunk component has
passed. All model tensors loaded exactly, the 247k Head and repaired
recall-safety route were active, Sparse weight reached 0.05, all 200 optimizer
steps completed, no OOM/nonfinite/catastrophic skip occurred, peak allocation
was about 33.8 GiB, and the run-local checkpoint was saved. The smoke used
`--save-component-checkpoints 0` and remains diagnostic-only.

The authorized next run is exactly one complete natural-DataLoader adaptation
epoch (`steps_per_epoch=0`) from the protected E9 component, not from the smoke
checkpoint. Use a new outdir, fresh optimizer/scaler/counters, the original
blacklist, cap 2048, and `--save-component-checkpoints 1`. After that epoch,
evaluate the resulting Trunk on the same fixed512 authority before deciding on
additional epochs. High-cost pair recall remains a recorded limitation, not a
reason to silently raise capacity again.


## 2026-08-12 Phase-II gate: recall-first Workspace8 -> Sparse

The completed C/D decision promotes
`capacity_upper_bound_v1` (247,105 parameters) to the formal Phase-II
Workspace8 Head and jointly trains the complete local Pairformer.  The formal
overlay must set `resume_static_workspace8_head_shape_migration=1`; the E6
`small_v1` source may differ only below
`static_trunk.workspace8_pair_head.*`.  All other Static keys and shapes must
load exactly.  A launcher/contract observation other than
`head_parameter_n=247105` is a hard failure.  Run one bounded 300-update smoke
before any full-epoch launch. The earlier A/B/C/D diagnostic sequence is
historical evidence owned by `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md`, not
an active prerequisite.

FRONT has stopped at the E6 interrupt source `ckpt_interrupt_E6_S63228.pt`. The
next authorized path is the explicit Phase-II objective
`v6c_phase2_recall_safety_sparse_v1_global_ddp`; use the thin
`scripts/launch_static_v6c_phase2_sparse.py` for the initial migration so source
data/sampler/base settings are inherited without rebuilding the training framework. Do not launch the historical
`B/B_PROBATION` path as a substitute.

Phase-II routing uses `static_workspace8_selector_protocol=recall_safety_v1`. For
each valid Broad residue and ligand atom, preserve its highest Workspace8-scoring
pair as a safety anchor; union these with core (`>= tau_core`) and boundary
(`[tau_low,tau_core)`) prediction-only edges. Never use GT/holo U8 to add an edge,
never fill unused pair capacity, and never silently delete anchors to satisfy a
cap. If unique anchors exceed the cap, stop with
`WORKSPACE8_ANCHOR_CAP_INFEASIBLE`. Historical stages retain `threshold_v1`.

Phase II executes Sparse Cross, the existing Sparse recycle semantics, Sparse
Distance and final `Z_lr`. Dynamic remains fully disabled and PT-V1/cache/seed
are unchanged. The first FRONT -> Phase-II load is strict model-tensor reuse with
fresh optimizer/scaler/counters and a new outdir, not an exact resume.

Promotion order is fixed:

```text
local/server contracts
  -> fixed512 read-only routing replay
     -> calibration 256 selects tau_low/cap
     -> held-out 256 reports without retuning
  -> one launcher-bounded 200-500-update Phase-II smoke
  -> verify Sparse gradients, finite non-empty Z_lr, FRONT stability, memory/cap
  -> only then start the long run
```

Use `scripts/launch_static_v6c_phase2_sparse.py --smoke-optimizer-steps N`
with `N` in 200..500 for that smoke; `0` is reserved for natural full-epoch
formal training. The launch manifest immediately binds the source checkpoint
SHA256 and original epoch/global/optimizer/static counters.

The fixed512 replay froze `tau_low=-1.0` and `cap=1024`; Sparse Distance
weight/warmup/ramp and optimizer multipliers remain provisional until the
bounded smoke. Current status is **IMPLEMENTED / LOCAL_TESTED /
SERVER_REPLAY_EXECUTED / PHASE2_SMOKE_NOT_RUN**.

## Current protein-DOF retirement boundary

The compatibility-named lowrank/domain-like coarse response branch is deleted
from the active model, CLI/config, loss and runtime contract. It is not a future
training stage. Old flags, losses and metrics mentioning `lowrank_*` in dated
Stage-A sections below are historical reproduction notes for old source only;
they must not be copied into a command for the current source. Current protein
DOFs are full-residue frame translation/rotation, all-residue chi, local chi/frame
response and Dynamic anchor routing. Their existence as targets/heads/losses
does not prove closed-loop coordinate integration.

## 2026-08-09 Static V6C Phase-I Front Consolidation gate

The current authorized Static run supersedes immediate A1->A2->B takeover.
Use stage `FRONT` to jointly train Global/Route, Pairformer geometry and the
Workspace8 head while ending the forward before legacy Top-K/Sparse Cross.
Do not enable auto transition in this phase.

Active effective objective:

```text
Global distance                 0.5
Pairformer distance             0.5 * 0.25 = 0.125
Route retrieval                 0.02
Workspace8 pair/residue         0.01
Sparse distance                 0
old PF selector rank            0
local pocket rank/calibration   0
Dynamic                         0
```

The Route contract remains heavy-residue retrieval (`<6 A` positive,
`6-10 A` ignored, `>=10 A` reliable negative). Workspace8 remains a
heavy-aware atom-residue U8 admission target and cannot supervise residues
that Broad failed to admit; Global distance and Route therefore remain
necessary for Broad recall.

Start from the completed V6C S1000 checkpoint. This is a same-architecture,
changed-objective weights continuation: every model tensor, including the
trained Workspace8 head, must load; optimizer/scaler/counters start fresh on
the first transition. Natural epochs (`steps_per_epoch=0`) are mandatory. Use
`scripts/launch_static_v6c_front_consolidation_long.py`; it performs all
contract tests automatically. Use four GPUs with batch/accumulation `1/1` or
two GPUs with `1/2`, preserving effective global batch 4. Later restarts at the
same world size are exact. A world-size transition cannot preserve an
intra-epoch sampler offset: retain model/optimizer/counters, explicitly restart
the current epoch from batch zero, and record the abandoned partial work.

## 2026-08-09 Static V6C Workspace8 gate

The next authorized Static run is a four-GPU V6B-E17 to V6C model-weight
migration. Load `configs/train_coflowdock_static_trunk_v6c_workspace8.yaml`
last, reuse every old Static tensor exactly, initialize only the 13,281-
parameter Workspace8 head, and start a fresh optimizer/scaler/counter state.
This is not an exact optimizer continuation. Later V6C-to-V6C resumes must
restore the V6C optimizer.

A1 trains only the Workspace8 head through `pf_z.detach()` for at least 500
optimizer updates. With 200-update readiness windows and three consecutive
passes, its earliest possible promotion is update 600. A2 jointly adapts the
Pairformer while the old selector remains the real Sparse path. Entering
`B_PROBATION` activates the variable-size Workspace8 selector for a real
200-update takeover trial; only a passing trial is promoted to stable `B`.
Time alone never forces a transition and probation failure must stop.

Before smoke, run the Anchor-free, DDP and V6C Workspace8 contract scripts.
The maintained read-only server entry is
`scripts/run_static_v6c_workspace8_server_gate.sh`; it also checks the actual
E17 source checkpoint/seed provenance, exact old-Static tensor reuse, CUDA
A1/A2/B_PROBATION/B forwards, takeover/cap behavior and nonfinite fail-fast.
It writes timestamped evidence under `outputs/` without starting training.
Use a new output directory, GPUs `0,1,2,3`, batch 1 per rank, accumulation 1,
BF16, cost-balanced sampling, `steps_per_epoch=0`, gradient clipping 1 and
2,000-optimizer-step durable checkpoint cadence. PT-V1, RDKit-min-energy seed,
cache roots and the existing OOM exclusion set remain unchanged. Do not start
a complete-epoch long run until the short server smoke proves finite labels,
head-only A1 gradients, DDP-safe metrics and no numerical/runtime failure.

## 2026-08-06 Static V6b continuation gate

The next authorized Static-only experiment changes only the training objective:
load `configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml` last,
restore the current V6b model plus optimizer/scaler/counters into a new output
directory, and run a 200-optimizer-step smoke before any complete-epoch run.
The B overlay requires optimizer-state restoration and stores optimizer state
at every 2000 optimizer steps; BF16 does not create a GradScaler. A paired A
control is available through
`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_ablation_a.yaml`:
it disables the optimized selector term while retaining identical diagnostics.
The maintained `2,3`-GPU smoke entry is
`scripts/launch_static_v6b_pf_selector_smoke.py`; it fails if the source run is
still live or the checkpoint lacks the V6 architecture, counters, or optimizer
state.

The smoke must pass all Static contract scripts and demonstrate finite active
PF selector comparisons, nonzero PF gradient, no NaN/OOM, and stable Global/
PF/Sparse distance and Broad/Sparse interface metrics. Do not adjust LR,
distance/refinement weights, heavy-pocket weights, EMA, sampling, or gradient
clipping in the same experiment. If promoted, an epoch remains a complete
post-selection DataLoader pass (`steps_per_epoch=0`) and checkpoints are saved
every 2000 optimizer steps. Treat selector weight 0.01 as a smoke candidate,
not a frozen long-run value, until its loss-wise PF gradient is measured.

This is a changed-objective, same-architecture continuation—not a V5-to-V6
architecture migration and not an objective-identical exact resume. No
Dynamic/Fusion/Decoder/inference work is included.

## PT V2 and Dynamic migration gate

The two formal AIDocking V2 roots are fully published. Synthetic end-to-end and
real Apo2Mol fixed16 PT/loader gates passed, but no formal training run may use
PT V2 until the current coordinate-carrier, explicit atom-order mapping,
protocol-build-UID and target-shape contracts pass one mixed smoke, both full PT
roots publish, and the full scientific audit is reviewed. V2 roots require the
explicit `configs/train_coflowdock_data_v2.yaml` overlay. A legacy root under
`data_contract_version=pt_v2`, or a V2 root under `legacy_v1`, is a hard error;
implicit contract switching is forbidden.

PT V2 embeds the canonical lowest-energy-under-protocol RDKit seed directly in
the INPUT graph and requires apo ESM as an INPUT artifact. It does not load the
legacy minimum-energy sidecar. Switching an existing checkpoint from legacy PT
or a different seed contract is a data-distribution migration: use a new output
directory and reset optimizer/scaler/counters.

The domain-like coarse response path has been removed from the active Dynamic
model/config/loss/runtime contract. Old Dynamic checkpoints are weights-only,
shape-safe migration sources; optimizer/scaler and exact-resume state are not
reusable. Full-residue frame, all-residue chi and Dynamic anchor remain. The
current V6 Static-only run is unaffected by that removal.

## 2026-08-02 Static V6 Focus

The current source focus has moved from V5 pocket-center Anchor ranking to an
Anchor-free Static-only residue-pocket recovery experiment. Do not continue a
V5 optimizer/scaler exactly into this code path. Start a new output directory,
reuse V5 `static_trunk.*` weights through architecture migration, reset
optimizer/scaler/counters, and load
`configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml` last.

Before any long run, require a server smoke that passes:

```text
python scripts/check_static_anchorfree_training_contract.py
python scripts/check_static_pocket_recovery_diagnostics_contract.py
python scripts/check_static_ddp_contract.py
python scripts/check_static_only_logging_contract.py
```

For the current V5-to-V6 handoff, use
`scripts/launch_static_v6_anchorfree_smoke_to_full.py`. It performs a
weights-only V5-to-V6 migration, runs a fixed optimizer-update smoke, requires
finite/active Route-Local-Final residue metrics, and only then launches the
requested number of complete DataLoader epochs. The smoke is explicitly not a
formal epoch; the formal run resets optimizer/scaler/counters again and uses
`steps_per_epoch=0`.

Then run a short full-data-compatible probe and compare fixed-manifest Global/
PF/Sparse distance metrics plus residue AP and budgeted precision/recall/F1.
Interpret Route, Broad-only Local, and whole-protein Final separately; report
exact and strict shell semantics explicitly, and reject nonfinite-score rows.
Do not launch Fusion, Dynamic Backbone, Decoder, closed-loop evaluation, or
terminal scorers from V6; their Anchor-dependent linkage is deliberately
unmigrated and currently fails closed.

This is the current training guide for the upgraded CoFlowDock v05 full-DOF
line. Old small-subset smoke, Stage6/RDKit-only, and early full-DOF debugging
notes are historical and are not the default training policy.

## 1. Current Training Phase

**Canonical 2026-07-27 update:** the pre-long-run V5 gates described below
have been passed. The graph-seed Static Trunk V5 run was manually stopped on
2026-07-29 and is retained as a matched baseline. There is no confirmed
model/loss `CURRENT_STATIC_TRAIN_BLOCKER`; the current gate is to build and
fully audit the four-root clean seed pair before a new weights-only warm start.
Do not launch Dynamic, Decoder, Affinity/NCI, or all-module joint training from
the stopped run, and do not
change clipping, center/rank targets, or sparse matching from audit hypotheses
alone.

The promotion sequence is:

```text
retain stopped graph-seed V5 checkpoints/metrics
-> build and full-audit clean pool + canonical seed pairs
-> reset optimizer/scaler and warm-start clean-seed V5 in a new output
-> fixed heldout manifest:
   Global/PF/Sparse CE+MAE, Top1/Top5, Top1 DCC, recall20,
   bad-pocket fraction, recycle rescue/harm
-> compare graph-vs-clean and freeze best promoted clean V5
-> fix blind rollout contracts:
   Static ESM delivery, apo-input fail-fast, no holo stable-core,
   canonical model-ranked sampler
-> freeze V5 and train Static Adapter/Fusion + Dynamic Locator
-> validate p_anchor/p_res, bb_* coverage, dynamic rescue/harm
-> choose and implement protein integration design
-> predicted-pocket full-DOF refinement
-> small-LR end-to-end fine-tune
-> recalibrate Terminal Affinity/NCI
-> RL only after generator and scorers are stable
```

New V5 representations preserve tensor interfaces but not necessarily their
distribution. Successful checkpoint loading is therefore not evidence that an
old Fusion/Backbone already understands V5. The first post-promotion learning
stage freezes Trunk, trains Static Adapter/Fusion and Dynamic Locator routing,
and freezes Strict Decoder and terminal scorers.

The blind-evaluation blockers—missing Static ESM in the upper-bound trace
tool, possible holo-derived stable-core, and absence of a canonical
model-ranked sampler—do not enter static-only forward/loss. The full-DOF
promotion blockers—all-residue chi and residue-frame actions not being one
canonical peptide-continuous closed loop—also do not enter the current run.
Do not reintroduce the retired lowrank/domain-like branch as a proposed
solution. Future work must resolve local/all-residue chi de-duplication,
frame/chi order, peptide continuity, Euler/Heun consistency, apo-only action
selection and cumulative caps using only the retained DOFs.

Immediate Static Trunk subproject gate: V5 Global Belief Recycle has been
implemented as a complete-V4 migration plus small cold-start feedback adapters.
Use Intra/Global/Sparse execution counts `3/3/3`; do not substitute the later
efficiency ablation `1/3/2`. Before any V5 long run, execute exactly:

```text
V5 CUDA contract
-> internal V5 one-pass/three-pass zero-feedback canonical-output and edge equivalence audit
-> 1000 microsteps / grad_accum 5 / 200 optimizer updates
-> immutable cost-stratified fixed-256 matched V4-vs-V5 and V5 pass0/pass1/final fail-fast audit
-> high-cost-32 memory stress audit with known OOM IDs excluded when supplied
```

The first equivalence audit is internal to the current V5 implementation and
does not claim comparison against a separately preserved V4 source tree. Only
final-pass canonical outputs are consumed by Fusion, Backbone, Decoder,
Affinity, and NCI. Debug pass tensors are detached BF16 and may exist only on
contract/detail/audit steps; intermediate full pair states are not retained.
Base Static configs remain V4/one-global-pass, while the V5 migration overlay
must be loaded last. Terminal Affinity/NCI infer one-pass V4 versus three-pass
V5 from checkpoint metadata and reject incomplete V5 checkpoints. V4
optimizer/scaler and all training counters must
reset during V4->V5 migration. This was the pre-long-run acceptance phase; the
2026-07-27 update above records that the accepted V5 long run is now active.

Historical pre-long-run policy: the first V3 validation used only the two clean
`_torsion_v02` roots, excluded recovered roots and synthetic fallback, and
required preflight/smoke metrics before long training. That policy explains the
experiment history but is no longer the active next action.

July 16 handoff update: the V3 final checkpoint subsequently warm-started a
fixed-100 oracle-pocket all-DOF capacity test. The branch completed 15,000
updates and a fixed-state matched one-step comparison. Do not schedule more
torsion-only training or continue the same joint fixed-100 run merely because
some losses decreased.

For four-root training, use only the four `_torsion_v02` roots reported in the
handoff. Recount 23,365 / 8,007 / 1,235 / 5,123 and recheck zero ID overlap on
the server. The 141 historical exclusions came from the earlier two-clean-root
context and must be audited by complex ID before reuse with recovered roots.

Historical first-run contract: run `bash tools/run_torsion_v3_preflight.sh`
before the first GPU smoke. The
first old-checkpoint migration must start with fresh optimizer/scaler state,
but an OOM/worker restart from the current V3 output directory must restore the
current optimizer/scaler. During V3-only warmup, require the
`[TORSION_V3_GRAD_MASK]` log and verify zero-LR groups contribute neither
gradients nor global clipping norm.

Historical corrective stage: after the first 500-update V3-only probe, the run used
`configs/train_coflowdock_torsion_stateflow_v3_corrective.yaml` for the next
500-update continuation. Resume the V3 optimizer/scaler, retain the original
schedule origin, and require `phase=v3_only_warmup`; do not reset the schedule
or enter joint training. Probe again at relative update 1000 before unfreezing
shared decoder/backbone/fusion groups. Do not repeat corrective500 as the
current project step.

For reproducing that historical continuation, explicitly require `resume_reset_epoch_counter=0`,
`resume_load_optimizer=1`, and `resume_load_scaler=1`. `epochs_add=1` is safe
for a direct one-shot launch; when using `train_auto_oom_resume.py`, also set a
fixed final epoch so retries cannot extend the requested training interval.

For a same-architecture continuation that changes the configured absolute
learning rates while preserving Adam moments, use
`resume_override_optimizer_lrs_from_config=1`. The trainer captures each
current config group's `lr` and `target_lr`, restores the optimizer state, then
reapplies those absolute values by `group_name`. This is idempotent across
automatic restarts; do not implement multiplicative resume-time LR scaling,
which compounds after every restart. A model-only OOM emergency checkpoint
cannot preserve Adam state; the auto-resume wrapper explicitly disables this
restore-only override for that fallback while keeping the configured absolute
LRs. A world-size transition may use
`resume_epoch_override` and
`resume_completed_steps_in_epoch_override` on its first attempt. The
auto-resume wrapper clears those overrides for checkpoints created by the new
run so later attempts resume their recorded intra-epoch position.

Current decision: first isolate protein chi with a controlled chi-only overfit.
In parallel, turn the existing trace/audit logic into a reproducible closed-loop
inference/evaluation entry. Then compare V3 start, fixed100 step5000, and
fixed100 step15000 on identical initial states and complete docking metrics.

Current phase:

```text
Pocket-guided main line
Static Trunk + dynamic backbone p_anchor/p_res determine the pocket
Ligand starts are placed into the selected predicted pocket
Refinement training should use pocket-local noise rather than global relocation
```

The implemented locator mode, when locator-specific work is resumed, is
supervised pocket-localization training. It is not full-DOF refinement, not
CoLDDT training, not Affinity training, and not RL. The strategic goal is to
stop asking one flow-matching loss to learn long-range blind translation,
pocket discovery, and pocket-internal refinement at the same time. The model
uses an explicit pocket proposal / calibration interface:

```text
Static Trunk global distogram + S/Z representations
    -> distogram-derived residue/anchor route
    -> static anchor/residue pocket proposal
current x_t + dynamic backbone
    -> p_anchor / p_res calibrated pocket belief
```

Training states are mixed:

```text
true-pocket, pred-pocket, wrong-pocket, far-global
```

The label is always the true holo pocket and remains loss-only. Use:

```text
configs/train_coflowdock_static_trunk.yaml
configs/train_coflowdock_joint_pocket_locator.yaml
```

before returning to pocket-internal full-DOF refinement.

The accepted design document is
`CoFlowDock_pocket_guided_inference_and_refinement_training.md`. Its enduring
rule is that Static Trunk + Backbone choose the pocket; ligand starts are placed
inside that pocket; and full-DOF updates are trained only for oracle-local /
good-pred-local / hard-pred-local starts. Bad, wrong, or far starts should have
full-DOF loss weight zero and be reserved for diagnostics or future
rejection/ranking, not for learning global relocation.

### Future denoising/full-DOF curriculum reminder

This reminder applies when Dynamic/Decoder denoising is restored; it does not
apply to the stopped graph-seed baseline or the next clean-seed Static-only
run. A fixed cached
`lig_atom_pos_seed` conditions the Static Trunk, while Dynamic V3 can resample
an RDKit-pool conformer source and independently randomize `t`, torsion
magnitude, ligand rotation, ligand translation, pocket-start quality, and
protein motion. The first restored denoising stage must not make all of these
axes hard at once.

Use this promotion sequence:

```text
fixed/lowest-energy conformer + oracle-local + small ligand torsion
-> multi-conformer local/medium torsion
-> bounded hard-conformer mixture
-> stronger rotation/translation + good-pred/hard-pred starts
-> protein chi
-> residue-frame response under separate diagnostics
```

Before each transition, keep a matched fixed-state comparison and verify
torsion sign/direction/amplitude by torsion-count bucket. Change one major
difficulty axis at a time. Every future denoising/full-DOF command preflight
must state:

```text
conformer sampling mode
torsion curriculum and angle ranges
t/noise range
translation and rotation distributions
pocket-start mode
active ligand and protein DOFs
the matched evidence that permits the next difficulty level
```

Multi-conformer sampling remains a desired robustness curriculum, but it is not
an initial capacity test and must not be combined immediately with hard
torsion, broad random pose noise, and all protein DOFs.

The historical transition into refinement was:

```text
configs/train_coflowdock_pocket_refine_R0_oracle.yaml
```

This was the R0a oracle-pocket coverage-first refinement smoke, not another
locator run. It set `pocket_refine_joint=1`, `pocket_refine_mode=oracle`,
`dof_schedule_enable=0`, and kept `pocket_locator_joint=0`, so the strict decoder
path remained active while starts stayed 100% oracle-local. R0a was run as a
short historical gate to test whether a correct pocket-local start had enough
local context for refinement; it must not be rerun as the current next action:

```text
pref_res_cover
pref_native_contact_res_recall_4p5 / 6A / 8A
pref_atom_cover
pref_atom_contact_res_cover
pref_active_chi_contact_res_coverage_4p5 / 6A / 8A
pref_inter_pair_coverage
pref_inter_pair_coverage_atom_nearest / pref_inter_pair_coverage_res_center
pref_inter_pair_coverage_raw / pref_inter_pair_coverage_before_cap
pref_inter_pair_local_res_coverage / pref_inter_pair_local_lig_coverage
pref_candidate_pairs_atom_nearest / pref_candidate_pairs_res_center
pref_local_res_cap_hit / pref_local_atom_cap_hit / pref_candidate_pair_cap_hit
pref_current_center_dcc
pref_full_dof_weight
grad_norm_strict_se3_decoder / allres_chi / lowrank heads
```

Do not proceed to long predicted-pocket full-DOF refinement until these coverage
and gradient diagnostics are healthy. As of 2026-07-06, online local interaction
candidates are constructed as a no-leak union of residue-center candidates and
protein-atom-nearest candidates mapped back to residues, followed by a balanced
cap. This keeps the public interaction head at ligand atom x protein residue
granularity while better matching atom/site-level sidecar positives. If
`pref_inter_pair_coverage` is still low, inspect the staged breakdown first:
`pref_inter_pair_local_res_coverage` / `pref_inter_pair_local_lig_coverage`
show whether positive pairs were dropped before candidate construction,
`pref_inter_pair_coverage_raw` shows branch reach before dedup/cap,
`pref_inter_pair_coverage_before_cap` shows deduped reach before the budget,
and final `*_atom_nearest` / `*_res_center` shows what survived the balanced
cap. Low final coverage with high before-cap coverage means a pair-budget issue;
low raw coverage means local context or branch selection is still missing the
positive pairs. If coverage is high but losses/gradients are poor, adjust DOF
weights or decoder learning rates.

R0c/R0d diagnostics showed that simply increasing local budgets can improve
coverage, but the main remaining miss point can be upstream of candidate-pair
construction: positive pairs are impossible to predict if the protein residue
is absent from `local_res_index`. The current code therefore includes an
optional atom-aware `local_res` rescue path for R0e-style smoke runs. It is
label-free and uses current ligand atom to protein atom proximity, maps rescued
protein atoms back to residues, and merges them with active residues plus
residue-center context before local protein atom, active chi, and interaction
candidate selection. Enable it explicitly with:

```text
--flex_atom_rescue_enable 1
--flex_local_res_source_cap_enable 1
```

Then inspect:

```text
pref_local_res_rescue_n / pref_local_rescue_raw_n
pref_local_res_rescue_cap_hit / pref_local_res_center_cap_hit
pref_atom_rescue_res_min_dist_mean / p90
pref_inter_pair_local_res_coverage_rescue_only
pref_inter_pair_local_res_coverage_center_only
pref_inter_pair_local_res_coverage_center_plus_rescue
pref_inter_pair_coverage_raw / before_cap / final
```

This rescue changes selection, masks, and monitoring only. It adds no model
parameters, requires no PT/cache migration, and keeps old generator checkpoints
loadable. If rescue improves local-residue coverage but final inter coverage
remains low, inspect pair branch/cap diagnostics. If rescue does not improve
local-residue coverage, the issue is likely labels, protein atom availability,
or current-pose geometry rather than the interaction head.

Historical R0e result and the action selected at that stage:

```text
R0e atom-rescue smoke completed 1000 steps, but final positive-only
interaction coverage stayed around 0.33 and local-residue coverage around
0.56. It did not improve over the earlier expanded-context R0d smoke.
The issue is not an interaction-head training failure; it is mostly local_res
selection/merge budget. Fixing it fully would require active/rescue/center
bucket quota changes.
```

At that stage, the training decision was to stop spending the main refinement
path on perfecting online NCI/inter coverage and to enter R1a:

```text
R1a = oracle-pocket ligand-first full-DOF warmup

main:
  ligand translation / rotation / torsion

weak:
  protein local chi
  candidate-pair interaction/distance/geometry guidance

off:
  residue-frame fullres losses
  lowrank/domain-like receptor motion
  energy/clash losses
  CoFlow / ColdBridge
  affinity / terminal NCI scorers
```

At that stage, the guidance was to use R0d-style expanded local context rather
than the R0e atom-rescue settings unless the active/rescue/center local_res merge
policy was fixed. R1a was intended to test ligand pose and torsion inside the
correct pocket, not to prove perfect NCI prediction. This is historical context.

Historical 2026-07-07 update: the next refinement overlay at that stage became
broad interface crop rather than another narrow local-rescue variant:

```text
configs/train_coflowdock_broad_interface_crop.yaml
```

This overlay is checkpoint-compatible and adds no model tensors. It changes
selection, masks, loss weighting, and monitoring. The local interface is built
from ligand atom to protein atom proximity, then protein atoms are mapped back
to residues. All ligand atoms can remain active, local protein atoms are
selected from a broad atom shell, and candidate pairs are built from the broad
ligand atom x local residue universe. This is meant to model ligand-pocket
co-adaptation at atom resolution while avoiding brittle residue-center crops.

The same overlay introduced shell-aware receptor supervision and was intended
for opening protein DOFs beyond ligand-first warmup:

```text
receptor_shell_loss_enable: 1
fullres_loss_interface_weight > fullres_loss_near_weight
fullres_loss_near_weight > fullres_loss_outer_weight
fullres_loss_far_weight small
lowrank_loss_* weights keep more outer/far mass than fullres weights
```

This does not mean the protein can only move in the pocket. It means the
high-resolution supervised region is the ligand-induced interface, while
whole-protein context and correlated motion remain represented by Static Trunk,
Dynamic Backbone, all-residue proposal paths, and low-rank/domain-like motion.
The broad-crop shell distance is ligand-atom to protein-atom residue minimum
distance, not residue-center distance. Chi and flexible-atom caps use the same
atom-level distance override, so long side-chain terminal contacts are not
demoted merely because the residue center is far from the ligand.
The broadfix update also makes the legacy non-broad fallback path accept the
same distance override arguments, preventing fallback-time `TypeError`. Monitor
`broad_fallback_used`, `broad_fallback_reason_code`, and
`broad_min_res_threshold` to catch silent fallback. Strict decoder action
bounds are now separated into ligand rigid, protein residue-frame, and
lowrank/domain scales; leave the new ligand/lowrank scale fields at `0` to
inherit `protein_frame_*`, or set them explicitly when diagnosing
DOF-specific under-amplitude.
Dynamic denoising logs now include a `dof_activity` table and flat `dof_*`
fields. Use these before interpreting a loss curve: each ligand/protein DOF
reports config weight, effective weight, valid and target-nonzero fractions,
pred/target amplitude, selected/effective coverage where applicable, and the
corresponding head gradient norm. Lowrank/domain rows additionally report
target cancellation (`target_cancellation_ratio`,
`target_cancellation_severity`, and low-ratio fractions), which is the key
check for whether weighted mean domain targets are being averaged away.
Locator mode is also strict now: `pocket_locator_joint=1` fails if the final
config still has active generator/full-DOF objectives. Do not rely on the
trainer to silently zero them; keep locator overlays explicit, and use
`pocket_refine_joint=1` for strict-decoder refinement.
For smoke tests, inspect:

```text
pref_broad_crop_enable
pref_broad_res_raw_n / pref_broad_res_final_n / pref_broad_res_cap_hit
pref_broad_atom_raw_n / pref_broad_atom_final_n / pref_broad_atom_cap_hit
pref_broad_candidate_pair_raw_n / pref_broad_candidate_pair_final_n
pref_broad_candidate_pair_cap_hit
receptor_shell_fullres_weight_mean
receptor_shell_fullres_chi_weight_mean
```

When analyzing training, classify the phase first:

```text
base/full-DOF supervised       -> focus on pose/torsion/protein DOF stability
Stage A3 gate-free continuation   -> inspect direction, amplitude, underamp, basis and weak-NCI active windows
Joint Pocket Locator          -> inspect static anchor DCC/topK, belief p_anchor/p_res recall, and bb_* backbone context coverage
R0a oracle-pocket refinement   -> inspect strict pref_* contact coverage/cap hits, full-DOF losses, and decoder/protein-head gradients
full-DOF + weak NCI auxiliary  -> older pre-BRSE3 continuation line; no longer default
CoLDDT confidence              -> future stage, not current unless logs prove it
terminal-candidate affinity ranking -> future stage, not current unless logs prove it
RL post-training               -> future stage, not current unless an RL loop is active
```

Implemented locator overlays keep static pocket information visible when the
current ligand state is wrong or far from the pocket. `field_static_route_*`
forces a bounded number of static top anchors/residues into the backbone
context, `static_trunk_route_bias_high_noise/low_noise` makes static routing
stronger at high noise and weaker near refinement, and
`w_belief_static_consistency` lightly prevents wrong/far dynamic `p_anchor`
from drifting far below the Static Trunk prior. Check `bb_anchor_cover6`,
`bb_res_cover`, and `bb_contact_res_cover` before concluding that the backbone
failed to learn localization; low `bb_*` means the true pocket was not in the
message context, while high `bb_*` with poor `belief_*` points to learning or
loss calibration. These `bb_*` metrics refer to the final Backbone
cross-context selection returned by the forward pass; they are not a union
coverage metric across all message-passing layers.

Do not treat weak wrong/far pullback as a reason to continue locator training
indefinitely. Once Static Trunk + Backbone define a usable pocket range, the
intended progression is pocket-local refinement instead of trying to make
the decoder solve arbitrary far-global search.

For the historical P3 locator continuation, the overlay was:

```text
configs/train_coflowdock_top1_pred_locator.yaml
```

This overlay keeps the strict decoder frozen, shifts the state distribution
toward pred-pocket, replaces topK-uniform pred-pocket starts with a top1-biased
sampler, and enables checkpoint-compatible top1 center/ranking losses for
Static Trunk and Backbone belief. Judge this phase by top1 DCC/good/bad
fractions, score margin, static-vs-dynamic agreement, and pred-mode `bb_*`
coverage rather than by total loss or full-DOF metrics.
The current top1-sharpening overlay also adds dynamic Backbone loss-only
objectives `w_belief_top1_ce`, `w_belief_bad_anchor`, and
`w_belief_pairwise_top1_margin`. These do not add model parameters or change
checkpoint loadability; they sharpen the nearest-anchor top1 target, suppress
probability mass on anchors farther than `belief_bad_anchor_min_dist`, and
increase hardest-positive versus hardest-negative separation. Inspect raw and
weighted `bce`, `bbad`, and `bpair` together with `belief_anchor_top1_bad_frac`
and `belief_anchor_top1_score_margin`.

## 2. Checkpoint Provenance And Historical Resume Semantics

Any strict generator or Static Trunk checkpoint used for a new launch must be
confirmed from its output directory before issuing a command. For historical
locator reproduction, resume from the selected Static S2/S2C checkpoint only
after verifying that
`static_trunk.*`, `static_fusion.*`, `backbone.*`, and `strict_se3_decoder.*`
load shape-safely. Locator mode freezes/bypasses the decoder by default, so the
decoder is preserved for later refinement rather than retrained.

Historical Stage A3 reference:

Historical Stage A3 continuation source:

```text
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA2_noCoFlow_noCB_protein_inter_glocal_10ep_4gpu0123/ckpt_step95200.pt
```

Historical Stage A3 output directory:

```text
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA3_gatefree_noCoFlow_noCB_protein_amp_10ep_4gpu0123
```

Historical Stage A resume semantics:

```text
--load_backbone_only 1
--resume_force_decoder_cold_start 0
--resume_reset_epoch_counter 1
--resume_keep_step_counters 1
--resume_exact_within_epoch 0
```

The Stage A2 source already contains `strict_se3_decoder.*`. Trainer strict
checkpoint detection must load compatible strict tensors, while
`resume_force_decoder_cold_start=0` ensures wrapper restarts do not discard the
trained decoder.

## 3. Current Data Line

Current formal four-root training:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

Training can still be restricted to Apo2Mol clean+recovered for controlled
ablation, but the current broad-data line is four roots. Keep recovered caches
explicit and separate.

## 4. Stage A Active Model Features

These features were kept on for the historical Stage A run:

```text
--decoder_impl strict_se3
--load_backbone_only 1
--resume_force_decoder_cold_start 0
--resume_shape_safe 1
--ddp_timeout_sec 60
--strict_se3_use_backbone_vectors 1
--strict_se3_backbone_vector_scale 0.35
--strict_se3_use_global_to_local_residual 1
--strict_se3_global_to_local_residual_scale 0.25
--field_belief_use_ligand 1
--field_ligand_to_anchor_k 8
--field_ligand_to_residue_k 4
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
--dof_schedule_enable <explicit per-run choice>
--w_inter_pair 0.03
--w_inter_dist 0.02
--w_inter_geom_dist 0.01
--w_inter_geom_angle 0.005
--w_inter_geom_angle2 0.005
--w_inter_geom_offset 0.005
--inter_candidate_topk_per_lig 6
--enable_affinity_labels 0
```

`dof_schedule_enable` is a command-level curriculum choice, not evidence that
the strict decoder has different search and refine heads. The baseline
continuation may set it to `0` while keeping all main FM/full-DOF heads active;
always inspect the actual `run_config_detailed.json` before describing an epoch
ramp as active.

At each forward step, the model still dynamically recomputes broad
belief-guided routing (`p_anchor`, `p_res`) and the current-pose local candidate
interface. The latter can be wrong in search and is not a ground-truth binding
interface. Weak interaction pair/geometry losses are target-contact recovery
guidance: they shape shared representations during training but do not turn
`inter_pair_*` outputs into direct same-forward coordinate updates.

Model DOF meaning:

```text
ligand:
  translation
  rotation
  rotatable-bond torsion

protein:
  full-residue frame translation/rotation
  K=4 low-rank/domain-like receptor motion
  all-residue side-chain chi
  local active chi/frame pocket refinement

auxiliary:
  weak NCI auxiliary supervision when explicitly enabled
  interaction pair and geometry losses active in Stage A
  CoFlow current-state correction and CB bridge are Stage B+
```

Strict decoder branch:

```text
old decoder checkpoints reuse backbone.* only
strict_se3_decoder.* is newly initialized and trained
old decoder/head tensors are not loaded into the new model
keep a clean Stage A OUTDIR before first launch
keep --resume_force_decoder_cold_start 0 so auto-resume preserves the new
strict decoder after the first Stage A checkpoint exists
for Stage A strict checkpoints created before the 2026-06-18 protein-vector
bridge, keep --resume_shape_safe 1 so old same-shape tensors load and only new
vector-bridge / global-to-local bridge tensors cold-start
```

This changes the model decoder/head state_dict surface, but does not change
the dataset schema, cache roots, formal FM/CoFlow targets, or active loss
definitions.

Protein-vector bridge defaults:

```text
backbone exposes v_lig / v_res / v_anchor
strict decoder consumes v_res / v_anchor as learned equivariant bases
global-to-local scalar residual writes global pocket/search context back into
local ligand/residue/anchor tokens before local DOF heads
ligand-conditioned pocket belief is enabled
late ligand-to-anchor and ligand-to-residue feedback are enabled
prot_res_edge_attr / prot_res_edge_type are consumed by residue graph messages
```

## 5. Non-Negotiable Target Rules

Use:

```text
--coflow_lig_tor_target_mode current_geom
--coflow_res_tr_target_mode current_geom
```

Do not use legacy sidecar CoFlow ligand torsion as a formal training target.
It was diagnosed as target-state mismatched.

FM and CoFlow can still disagree after `current_geom` because they are different
current-state teachers. This is expected. Keep CoFlow ligand torsion low-weight
and conflict-damped.

## 6. Weighting Policy

Ligand FM torsion remains the main torsion teacher:

```text
--w_torsion 1.0
--w_torsion_amp 0.45
--w_torsion_sign 0.60
--torsion_aux_min_abs_deg 10
--torsion_sign_margin_deg 10
--lr_mult_strict_torsion_head 4.0
--rdkit_conf_sample_mode mixed_hard_delta
--rdkit_hard_frac 0.50
--rdkit_hard_topk 3
--rdkit_hard_min_delta_deg 20
```

`lr_mult_strict_torsion_head` targets the active
`strict_se3_decoder.torsion_head` and its static-prior coefficient. It is
distinct from the legacy direct/refiner multiplier. Continue with
`--resume_load_optimizer 0` whenever the optimizer group layout changes.
Keep the base torsion loss as Huber for hard conformer outliers; do not switch
to MSE solely because sign accuracy is weak.

CoFlow is intentionally off in Stage A:

```text
--use_coflow_online_decoy 0
--coflow_online_decoy_prob 0.0
--enable_cb_coflow_bridge 0
--w_coflow_lig_tor 0.0
--w_coflow_lig_tor_amp 0.0
--w_coflow_lig_tor_sign 0.0
--w_coflow_lig_tor_underamp 0.0
--w_coflow_res_tr 0.0
--w_coflow_res_rot 0.0
--w_coflow_chi 0.0
```

Protein full-DOF branches should be active and gently strengthened:

```text
--w_fullres_res_tr 0.025
--w_fullres_res_rot 0.020
--w_fullres_chi 0.020
--w_lowrank_res_tr 0.030
--w_lowrank_res_rot 0.015
--lr_mult_full_dof_heads 5.0
--protein_underamp_penalty_scale 0.25
--protein_underamp_min_ratio 0.70
```

Weak interaction supervision is active in Stage A:

```text
--w_inter_pair 0.03
--w_inter_dist 0.02
--w_inter_geom_dist 0.01
--w_inter_geom_angle 0.005
--w_inter_geom_angle2 0.005
--w_inter_geom_offset 0.005
```

Stage B may re-enable CoFlow only after decoder output norms, torsion
sign/amplitude, residue-frame/lowrank outputs, and weak-NCI coverage are stable.
Start Stage B with small CoFlow weights and `coflow_online_decoy_prob <= 0.25`.

## 6.1 Planned Full-DOF And Local-Physics Audit

The historical Stage A3 baseline was not modified from early pred/target ratios alone.
Continue for at least 2-3 complete epochs and require adequate active counts.
Then follow:

```text
CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md
```

The first future change is Phase 0 detached diagnostics only. Require agreement
between direction, `alpha_opt`, basis reachability, lowrank target cancellation,
and frozen-checkpoint counterfactual rollout before changing amplitude losses,
scales, targets, or architecture. The same Phase 0 must separate weak-NCI pair
coverage from ligand-protein atom micro-edge activity and separate passive
physchem context, soft repulsion, and overlap-only clash. Before any energy
loss is enabled, record teacher-versus-FM-target alignment and verify that clash
reduction does not come from ligand escape or contact loss. Do not reconnect old
torsionflow/torsion refiner paths to the strict decoder.

Do not infer from one metric that:

```text
low interaction coverage -> poor interaction accuracy
low interaction coverage -> DOF under-amplitude
empty direct inter_inst outputs -> no instance geometry supervision
missing atom-pair output head -> no atom-level local representation
energy-gradient alignment -> no pocket-escape risk
```

## 6.2 Affinity / Interaction State-Semantics Boundary

Follow:

```text
CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md
```

The historical Stage A run was not an affinity run. The old in-flow affinity
head/loss prototype and its generator flags have been removed. Do not add
experimental affinity back as a dense loss over
arbitrary sampled `x_t` states. Affinity labels from PDBbind-style indexes
describe bound or near-bound complexes, not every intermediate search/refine
state seen by flow matching.

Historical Stage A policy:

```text
intermediate x_t:
  train multi-DOF updates
  optionally train weak target-contact recovery / local geometry auxiliaries
  monitor clash / physchem diagnostics

final or near-bound generated candidates:
  future confidence / CoLDDT
  separate terminal affinity value scoring
  future reward / RL components
```

Interaction sidecar losses should be interpreted as target-contact recovery or
native-compatible contact guidance. Do not describe them as factual current
interaction labels unless the labels are computed from the current geometry.

The implemented affinity path is now separate from Stage A/full-DOF training:
`scripts/train_terminal_affinity_scorer.py` trains a terminal PDBbind value
scorer with a frozen Static Trunk context. The current scorer is an under-30M
from-scratch affinity module, not an old scorer-checkpoint-compatible head. It
predicts a `p_affinity` scalar, optional uncertainty, and binary `Kd/Ki-like`
versus `IC50-like` type logits. It uses interface-local pair selection,
Static-Trunk pair/single/semantic/relevance priors, ligand-protein atom/site
near-contact evidence, and a small local equivariant atom-site encoder whose
directional features are converted back to invariant embeddings for scalar
readout. It should be trained only on terminal / near-bound candidate geometry,
never as a dense loss for arbitrary sampled `x_t`.
Binding Likelihood is reserved for a future separate ~10M module and is not
implemented in the current training path.

The implemented terminal NCI path is also separate from Stage A/full-DOF
training: `scripts/train_terminal_nci_interaction_scorer.py` trains
`multiflowdock/models/terminal_nci_interaction_scorer.py` with frozen Static
Trunk context and saves independent
`coflowdock_terminal_equivariant_nci_scorer_v1` checkpoints. It should be
trained on terminal / near-bound candidate geometry with interaction sidecar
labels used only in the loss. Its default contract includes pair existence,
14-way interaction type logits, geometry auxiliaries, ligand atom site/type
logits, and protein residue site/type logits. Protein atoms are still used as
local geometry / directional context, but the default formal site supervision is
only ligand atom plus protein residue. The key monitoring fields are candidate
pair/res/type recall, positive edge fraction, hard-negative fraction,
protein-atom-context valid fraction, protein atom feature/side-chain/backbone usage, and
raw versus selected ligand-protein distance/contact summaries.

The later recognition controller should first learn routing/exploration,
global/local context budget, refinement budget, and accept/stop decisions. Do
not re-enable learned multiplicative gates on raw protein or ligand DOF updates
as a shortcut for dynamic behavior.

## 7. Recommended Runtime Policy

Historical Stage A 4-GPU policy:

```text
CUDA_VISIBLE_DEVICES=0,1,2,3
--nproc_per_node=4
--batch_size 1
--grad_accum_steps 6
--num_workers 4
--amp --amp_dtype bf16
--cpu_offload_cold_batch_fields 1
--optimizer_state_cpu_offload 1
--lr 2.5e-7
--lr_mult_backbone 0.05
--lr_mult_strict_se3_decoder 2.00
```

For every formal epoch-training run:

```text
--steps_per_epoch 0
```

This is mandatory unless the user explicitly requests a smoke/probe run, a
fixed step budget, or a subset. By default, "train N epochs" always means N
complete passes over the full post-selection training set. Fixed positive
`steps_per_epoch` values are diagnostic step budgets and must not be presented
as formal epochs. A GPU world-size change must recompute the natural DataLoader
length while preserving the effective global batch via gradient accumulation.

For unattended training, use:

```text
scripts/train_auto_oom_resume.py
```

For interactive long runs, add `--graceful-stop-on-signal 1`. The first Ctrl+C
requests a full checkpoint at the next optimizer boundary and exits only after
`ckpt_interrupt_E*_S*.pt` plus the latest aliases are complete. The second
Ctrl+C is the force-stop fallback. Auto-resume prefers the newest regular
optimizer-bearing checkpoint; model-only OOM/signal emergency checkpoints are
fallbacks only.

Keep:

```text
--skip_oom 1
--oom_max_retries 1
--ddp_timeout_sec 60
--save_latest_every_steps 1
--save_optimizer_in_step_ckpt 0
--save_scaler_in_step_ckpt 0
```

Do not use invalid values such as `--save_latest_every_steps 10`; that flag is
boolean-like in the current script and should be `0` or `1`.
The same applies to values such as `--save_latest_every_steps 100`: use
`--save_latest_every_steps 1` and control large step-checkpoint cadence with
`--save_every_steps`.

For every formal long run measured in complete full-dataset epochs, the default
retained-checkpoint policy is one checkpoint per 2000 successful optimizer
updates unless the user explicitly overrides it. The current trainer's
`--save_every_steps` counter is in batch/global steps, so commands must set:

```text
--save_every_steps = 2000 * grad_accum_steps
```

Thus accumulation 1 uses `--save_every_steps 2000`, accumulation 2 uses
`--save_every_steps 4000`, and so on. Preflight must state the optimizer-update
target and its translated batch-step value. This checkpoint cadence does not
change the definition of an epoch: `--steps_per_epoch 0` remains required for
complete-dataset epoch training.

Command preflight rule:

```text
Before issuing a long training command, verify that the command itself contains
the phase-defining loss weights. Do not assume the YAML/defaults encode the
intended phase.
```

For R1b / broadfix / full-DOF refinement, always write and verify the ligand
pose/torsion weights explicitly:

```text
--w_trans
--w_rot
--w_torsion
--w_torsion_amp
--w_torsion_sign
```

If the phase is meant to be strong-torsion refinement, the command response must
state the intended values and explain that the run should be checked by
`dof_activity` / weighted-loss logs. A command that omits these phase-critical
weights can silently fall back to conservative defaults, as happened in the
R1b broadfix pair1536 continuation from `ckpt_step770000.pt`.

Auto-OOM restart timing is now:

```text
DDP/NCCL collective timeout: 60 seconds
wrapper sleep after failed process exits: 20 seconds
```

## 8. How To Judge Whether It Is Learning

Do not judge by total loss alone. Track by DOF.

### FM ligand

```text
loss_t, cos_t, rel_t_err
loss_r, cos_r, rel_r_err
torsion_target_abs, torsion_pred_abs
torsion_amp_ratio, torsion_sign_acc, cos_th, rel_th_err
```

### CoFlow

```text
coflow_lig_tor_target_mode=current_geom
sidecar_geom_mae diagnostic only
fm_cf_tor_conflict_frac
coflow_lig_tor_teacher_scale
eff_w_coflow_lig_tor_adjusted
```

### Protein full DOF

```text
fullres_res_tr target_abs / pred_abs
fullres_res_rot target_abs / pred_abs
fullres_chi target_abs / pred_abs
lowrank target_abs / pred_abs
grad_norm_lowrank_domain_motion_head
grad_norm_allres_chi_head
```

### ColdBridge-CoFlow

```text
cb_coflow_bridge_enabled
cb_coflow_bridge_path_available
cb_coflow_bridge_res_n
cb_coflow_bridge_shift_abs
cb_coflow_bridge_alpha
```

### Interaction / physchem / clash auxiliaries

These are training diagnostics and optional refinement signals. They should not
be confused with the forward architecture itself.

```text
inter_pair, inter_dist
inter_geom_dist, inter_geom_angle, inter_geom_angle2, inter_geom_offset
n_inter_pairs, n_candidate_pairs, n_hardneg_pairs
inter_pos_pair_coverage, inter_inst_coverage
E_clash, E_rep, E_elec, E_attr, E_total
le, le_align, le_chi_torque
ge, gm, ge_tr, ge_tor, ge_phys
n_active_chi_energy, n_local_pairs_energy
chi_torque_abs_mean, chi_torque_nonzero_frac
```

For the historical Stage A3 gate-free strict continuation phase, inspect:

```text
inter_pos_pair_total
inter_pos_pair_matched
inter_pos_pair_coverage
inter_inst_coverage
ip, id, igd, iga, iga2, igo
backbone_v_lig_norm, backbone_v_res_norm, backbone_v_anchor_norm
global_lig_residual_norm, global_res_residual_norm, global_anchor_residual_norm
global_lig_residual_coeff, global_res_residual_coeff, global_anchor_residual_coeff
res_response_coeff, lowrank_response_coeff
chi_response_coeff, res_chi_response_coeff
fullres_res_tr_underamp_frac, fullres_res_rot_underamp_frac
fullres_chi_underamp_frac, lowrank_res_tr_underamp_frac
```

Sparse zero windows are expected when a batch has no matched local interaction
pairs. A real failure is persistent zero coverage together with zero NCI
loss/gradients across active windows.

Interpretation:

```text
Forward support exists through local interaction heads, local_physchem_ctx,
local_force_vec, and pair gates.

The historical Stage A objective kept the interaction pair/geometry losses active
at weak weights. Future broad runs may schedule them differently, but that is a
training choice, not proof that the forward module is absent.

If these losses are enabled for refinement, watch that they reduce clash/contact
pathologies without overpowering FM pose/torsion or destabilizing protein DOFs.
```

### Runtime and data

```text
OOM events
auto_oom_blacklist.txt
dataset_events.csv
sample_exclude.events.csv
all four roots contributing samples
checkpoints written at planned cadence
```

Expected early full-DOF behavior:

```text
targets nonzero
gradients finite
predictions smaller than targets
```

That is a learning-progress issue. A wiring bug is:

```text
targets nonzero but effective weights, counts, or gradients are permanently zero
```

### Terminal NCI / Interaction Scorer Checks

For standalone terminal NCI training, use
`configs/train_terminal_nci_interaction_v1.yaml`. It is a terminal /
near-bound scorer with its own checkpoint schema, not a generator head.
Interaction sidecar labels are loss-only.

Current default safety rules:

```text
require_terminal_holo_ligand=1
require_terminal_holo_residue=1
require_terminal_holo_protein_atoms=1
require_terminal_positive_holo_res_valid=1
mask_invalid_terminal_positive_pairs=1
skip_bad_terminal_geometry=1
nci_type_negative_weight=0.10
nci_type_hardneg_negative_weight=0.10
nci_role_quota_enable=1
nci_role_quota_core/shell/static/hardneg/far=0.45/0.30/0.10/0.10/0.05
nci_atom_shell_radius=12.0
nci_chem_source_enable=1
nci_candidate_mode=sparse by default; use full_ligres_compact for dense NCI training smoke
```

The positive-residue holo-valid check is local to the PLIP/NCI labels. If a
positive pair references a residue without valid holo coordinates, that pair is
masked from NCI supervision instead of being trained against apo fallback
geometry. Check `terminal_positive_holo_res_*`, `label_pair_n_raw`,
`label_pair_filtered_invalid_holo_res_n`, `positive_holo_res_valid_frac`,
candidate recall, edge role fractions, and `type_negative_weight_effective_mean`
before trusting loss curves. Do not judge the scorer by total loss alone.
In single-GPU terminal NCI runs, `skip_bad_terminal_geometry=1` skips samples
whose required terminal/holo geometry fails global checks and writes
`bad_geometry_skip` events. This is safer than disabling terminal geometry
requirements: skipped samples do not contribute gradients. For DDP terminal NCI
training, prefilter bad samples instead of relying on rank-local skips.
Role quota is a sparse-mode candidate-construction control, not a loss weight.
After the 12A/16A/20A shell diagnostics and pure full-ligres OOM, do not keep
trying to solve NCI by hand-tuning sparse candidate radii or by sending all
full-universe edges through the heavy scorer. The preferred dense smoke is
`--nci_candidate_mode full_ligres_compact`: build all ligand atom x residue
edges as a full universe for audit and valid-positive matching, then send only
a label-free compact selector plus all valid positives through the scorer.
Labels are used only to preserve supervised positive edges and compute loss,
not as model features. In compact mode, `train_positive_pair_recall` should be
1.0; if it is not, stop and debug label/global-index alignment or
valid-positive masking.
Known unrepresentable sidecar rows with out-of-bounds ligand/residue indices
are masked before loss and reported by `label_pair_filtered_oob_lig_n`,
`label_pair_filtered_oob_res_n`, `label_pair_filtered_cross_batch_n`,
`label_pair_filtered_unrepresentable_n`, and
`terminal_label_representable_frac`.
Judge the compact-mode smoke by `full_universe_edge_n`, `selector_edge_n`,
`compact_edge_n`, `edge_compression_ratio`,
`selector_pair_recall_before_positive_union`, `train_positive_pair_recall`,
`train_positive_missing_n`, `dense_exist_neg_sampled_n`,
`dense_type_neg_sampled_n`, `top20_pair_precision_batch`,
`top50_pair_recall_batch`, `mean_positive_rank_batch`, `dense_rank_gap`, and
`static_matched_frac`.

The 2026-07-07 terminal NCI scoring fix is now in the main project. It is for
the case where compact mode preserves positives but the scorer still learns
near-zero positive logits. Use
`configs/train_terminal_nci_interaction_scoring_warmup.yaml` or pass the same
CLI fields explicitly:

```text
nci_dense_exist_neg_loss_weight=0.25
nci_dense_type_neg_loss_weight=0.10
nci_dense_rank_score_mode=logit_sum
nci_dense_rank_allpos_enable=1
nci_pos_score_pull_enable=1
w_nci_pos_score=0.5
```

During scoring warmup, require finite loss and watch positive-specific metrics:
`loss_exist_pos`, `loss_exist_neg`, `loss_type_pos`, `loss_type_neg`,
`loss_pos_score`, `dense_logit_rank_gap`, `rank_pair_n`,
`grad_norm_exist_head`, and `grad_norm_type_head`. This fix changes loss,
monitoring, command/config defaults, and warmup policy; it does not make
terminal NCI a generator head and does not change generator checkpoints.
The 2026-07-07 safety patch also removes train-time silent finite cleanup of
raw Terminal NCI scoring outputs. Raw exist/type/geometry/site logits are
checked first and a non-finite tensor raises immediately; eval/inference can
still sanitize outputs. Warmup logs include `raw_exist_finite`,
`raw_type_finite`, `raw_geom_pred_finite`, `raw_lig_site_finite`,
`raw_res_site_finite`, `edge_final_finite`, and raw/edge absmax diagnostics.
If `score_pos_mean`, `score_neg_mean`, rank gap, and exist-logit std stay at
the exact zero-logit baseline after warmup, `[NCI_ZERO_LOGIT_STALL]` aborts the
run. For current from-0 Terminal NCI training, load only frozen Static Trunk
context through `--static_ckpt`; use `--reset_scoring_heads_on_resume 1` only
for deliberate scorer-resume experiments where old scoring heads should be
discarded.
The from-0 nonfinite stability patch additionally adds `edge_final_norm`,
`lig_site_norm`, and `res_site_norm` before the scorer heads, tracks
`raw_edge_final_finite`, `raw_edge_final_absmax`, and
`edge_final_head_absmax`, and checks gradients/parameters around each
optimizer step with `[NCI_NONFINITE_GRAD]` and
`[NCI_NONFINITE_PARAM_AFTER_STEP]`. For smoke testing this path, start without
AMP, use small `batch_size`, low `lr`, and tight `grad_clip`; only scale back
up after 20-step and 200-step stability smokes pass.
If a smoke reports `[NCI_NONFINITE_GRAD]` immediately after a finite forward,
first inspect geometry auxiliary loss. The fixed path no longer evaluates
SmoothL1 on NaN-filled `geom_target`; it selects valid prediction/target
entries before loss computation and raises
`[NCI_GEOM_PRED_VALID_NONFINITE]` or
`[NCI_GEOM_TARGET_VALID_NONFINITE]` if the selected values are bad.

## 9. RL Relationship

The paper abstract now frames CoFlowDock as RL-guided recognition-path learning.
Engineering policy:

```text
supervised full-DOF flow training remains the active base model training
RL should be introduced as a later post-training controller
first RL implementation should freeze the base generator
RL actions scale/schedule existing branches and stop/refine decisions
RL must not directly output coordinates or change current_geom targets
```

For details, see:

```text
PAPER_RL_Posttraining_Mainline.md
```

## 10. What Not To Do

Do not:

```text
return to sidecar CoFlow torsion target for formal training
raise CoFlow ligand torsion to full strength just because current_geom is fixed
merge recovered caches into clean roots
re-enable legacy protein DOF gates or gate-weighted main losses
interpret full-res protein under-amplification as proof that architecture is dead
claim MD-level protein dynamics before validation
let RL replace the pretrained flow generator
```

## 11. Static Constraint Trunk Migration

The complete Static Constraint Trunk code is present as of 2026-06-23, but the
historical Stage A3 base configuration kept `static_trunk_enabled=0`. It was not
part of that Stage A3 claim or run unless the actual command loaded both:

```text
configs/train_coflowdock_apo2mol.yaml
configs/train_coflowdock_static_trunk.yaml
```

The first complete Static Trunk migration resumes the trained strict generator:

```text
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA3_cont3_noCoFlow_noCB_baseline_10ep_4gpu0123/ckpt_step363200.pt
```

The Static Trunk consumes only apo protein plus `lig_atom_pos_seed`; it is
independently protein/seed-frame invariant. The current architecture is
route-free before global prediction:

```text
protein/ligand intra recycling
-> full ligand-atom x residue pair initialization
-> 4-block sparse-axis Global Factorized Pair Mixer (ligand graph + apo residue 24-NN)
-> full ligand-atom x residue distogram
-> distogram-derived residue/anchor pocket route
-> label-free predicted broad pocket
-> 6-block dense Pairformer over all ligand atoms x 96-192 broad residues
-> pair-confidence/diversity sparse interface
-> sparse Cross-Block recycling and precise Z_lr
```

Forward edges are selected only from predicted distance/proximity and never
from endpoint labels. The default Trunk loss is one hierarchical distance
objective: per-complex balanced all-pair soft-bin CE plus independently
weighted same-semantics broad-Pairformer and final-sparse refinement CEs. Their
raw losses and effective weights must be logged separately. Independent broad/contact/uncertainty
heads and selected-edge-only distance CE have been removed.

The Trunk never inspects current `x_t` and never projects a force or direct DOF
update. A lightweight zero-last adapter maps `S_lig/S_res/S_anchor`, the full
global distogram, and sparse `Z_lr` into Backbone/Decoder channel widths.
Backbone injects scalar token conditions at initialization and after every
message layer; every dynamic ligand-residue pair queries the full distogram,
with sparse `Z_lr` as an extra refinement where available. Static route bias
uses a configured bridge scale and may be reweighted downstream by current
noise/state.

When moving from frozen Trunk pretraining to joint training, train the Trunk
without cache reuse. Use `lr_mult_static_trunk` for conservative Trunk
unfreezing and `lr_mult_static_fusion` for faster conditioning-adapter
adaptation. Static information changes dynamic representations and decoder
coefficients through conditioning; there are no static force bases or direct
translation/rotation/torsion/chi/residue-frame/low-rank residual heads.

Before a formal static run, execute:

```bash
python tools/check_static_trunk_contract.py --device cuda
python tools/inspect_static_trunk_params.py
python tools/check_static_resume_checkpoint.py --checkpoint CKPT
```

V4 adds about 3.1M Global Pair Mixer parameters and about 2.9M parameters in
Pairformer blocks 4-5 over V3; use the CUDA V4 contract/startup parameter report
for exact materialized totals. V3 is a partial migration source: reuse its
intra/global/sparse/geometry tensors and Pairformer blocks 0-3, cold-start the
mixer and blocks 4-5, and reset optimizer/scaler. New capacity uses 2e-5 target
LR with a 200-update linear warmup; reused intra uses 5e-6 and other reused
Trunk modules use 1e-5.
The accepted source is the immutable step checkpoint
`/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v3_pairformer_migration_smoke500_from_run9_2gpu23_20260721_194137/ckpt_step500.pt`,
not `ckpt_latest.pt`. Preflight must verify source architecture ID
`global_distogram_v3_broad_pairformer_endpoint_contract_v3` and
`global_step=500` before migration.
Backbone, Strict Decoder, and terminal scorer trained tensor shapes are
preserved.

For a V2 run9 Static Trunk checkpoint, use shape-safe partial migration
(`static_arch_migration=1`) and reset optimizer/scaler. Shared intra/global/
sparse tensors and the current conditioning adapter load; new geometry and
Pairformer tensors cold-start. A route-first source has a smaller reuse set.
Do not call either a same-architecture continuation. Terminal
Affinity/NCI scorers may resume their own trained weights only after a trained
new Static Trunk checkpoint exists.

For isolated S1 Trunk pretraining, add the third overlay
`configs/train_coflowdock_static_trunk_only.yaml` and
`configs/train_coflowdock_static_trunk_global_distogram.yaml`, or pass
`--static_trunk_only 1`. It performs one no-grad Static-only startup forward to
materialize Static Trunk lazy shapes, then freezes Backbone, Strict Decoder,
and the conditioning adapter before optimizer/DDP creation. It must report
`startup_dynamic_materialize=0`; neither startup nor training executes their
forward paths. It is not equivalent to setting their learning-rate multipliers to zero.
The mode forces all non-static objective weights to zero, keeps only
`static_trunk.*` trainable, and retains the shared endpoint-label/collate path.
For DDP it pairs adjacent-cost samples across ranks and uses fail-fast local
errors rather than per-microstep health collectives. Run the Static DDP and
logging contract checks before the maintained 500-step smoke entry. Resume
behavior and checkpoint tensor shapes are unchanged.

## Historical 2026-07-05 R0a refinement correction

At that stage, the R0 oracle-pocket config was corrected into a coverage-first
R0a smoke rather than a mixed R0/R1 warmup. It set `dof_schedule_enable: 0`,
disabled `hard_refine_*`, froze Static Trunk and zeroed `w_static_*`, and kept
`w_fullres_*` / `w_lowrank_*` at zero. The 500-1000-step smoke was completed as
a historical coverage gate. Do not rerun it as the current action.

## Historical 2026-07-10 torsion failure audit gate

At that stage, the strong-torsion R1b continuation was paused because direction
and sign metrics plateaued near chance and 7+ torsion ligands dominated the
aggregate. The two fixed-sample audits below were required then. They were
subsequently completed, led to the v0.2/V3 work, and are retained only as
historical command records; do not run them again as the current project step:

```bash
python scripts/audit_torsion_failure.py --mode target_audit \
  --cache_roots <roots...> \
  --reference_checkpoint <ckpt_step862000.pt> \
  --reference_run_config <run_config_detailed.json> \
  --expect_train_mode c_rdkit_torsion_fullpose_repair \
  --outdir <target-audit-out>

python scripts/audit_torsion_failure.py --mode sign_probe \
  --cache_roots <clean-roots...> \
  --checkpoints <baseline.pt> <last-complete-epoch.pt> \
  --reference_run_config <run_config_detailed.json> \
  --expect_train_mode c_rdkit_torsion_fullpose_repair \
  --outdir <sign-probe-out>
```

Interpretation order:

```text
1. single-torsion replay target agreement fails
   -> fix axis/group/quad/target/fallback semantics; do not change the head

2. target replay passes, single-bond sign probe fails
   -> add explicit fragment-aware, sign-sensitive current geometry

3. single-bond probe passes but simultaneous multi-torsion states fail
   -> use a staged multi-torsion curriculum and reduce global-pool mixing
```

The probe must use measured current-dihedral response to define the expected
sign. The full multi-torsion residual is not a schema equality test. The old
`torsionflow_v2` / `torsion_refiner` flags and pseudo-monitoring paths have been
physically removed. Formal `theta_dot` comes from Torsion StateFlow V3 in the
current generator; do not restore a parallel legacy torsion stack.

The full run config is authoritative for target semantics. Compact checkpoint
metadata is cross-checked but is not sufficient to reconstruct `train_mode`,
RDKit sampling, clipping, recentering, and fallback policy. `delta_deg` in the
sign probe denotes full FM displacement; the current-state angle is
`(1-fixed_t)*delta_deg`. Sign metrics exclude records whose measured geometric
response is missing, near-zero when a nonzero response was requested, or has
the wrong magnitude.

### Historical confirmed v0.1 sidecar convention bug and completed v0.2 gate

The completed clean-root audit found the target path geometrically self-
consistent but the sidecar subtraction semantically wrong. Legacy crystal theta
used `project_custom_pi_minus_rdkit`; normal pool theta used
`rdkit_signed_dihedral`. The migration command below is retained as historical
provenance only. The four formal roots are already v0.2; do not rerun migration
or recreate the deleted legacy roots:

```bash
python scripts/migrate_rdkit_torsion_sidecar_v01_to_v02.py \
  --input_roots \
  <HISTORICAL_DELETED_LEGACY_CLEAN_ROOT_A> \
  <HISTORICAL_DELETED_LEGACY_CLEAN_ROOT_B> \
  --workers 32 \
  --progress_every 200 \
  --report_csv /home/dataset-local/data_local/wuzheyu/outputs/torsion_v02_migration_clean.csv
```

`HISTORICAL PATH — DELETED — DO NOT RUN`: the placeholders above replace the
deleted v0.1 clean roots. This command documents the completed offline migration
only and is not a current executable command.

With no `--output_roots`, the script writes sibling roots ending in
`_torsion_v02`. Unchanged cache files are hard-linked when possible; input roots
are not modified. Normal RDKit pool rows remain unchanged. Old crystal-fallback
pool rows are converted because they were copied from old crystal theta.

Historical pre-long-run gate: the two clean roots were migrated successfully on
2026-07-11. The migration should not be rerun unless the source cache itself
changes. These were the active audit roots at that stage:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
```

The migration report contains 31,372 successful rows and zero failures. The
follow-up v0.2 audit passed crystal, pool, capped reconstruction, and target
application contracts at 1.0 with zero invalid/non-finite torsions. Legacy
bad/fixed sign agreement was only 0.5386, so the convention bug substantially
corrupted direction supervision. At that stage, policy allowed only a
1000-5000 optimizer-step clean-v0.2 diagnostic from a pre-strong-torsion
checkpoint and excluded recovered roots or raised torsion weights during the
causal test. This is historical policy, not the current four-root policy.

At that stage, `target_audit` was rerun on only those two output roots. A fixed
cache passed only when all of the following held:

```text
target_sign_agreement_replay >= 0.995
geometry_response_valid_frac >= 0.995
crystal_theta_match_rate >= 0.995
pool_reconstruction_match_rate >= 0.995
capped_reconstruction_match_rate >= 0.995
sidecar_requires_migration_frac == 0
invalid_quad_n == 0
nonfinite_n == 0
```

The expanded audit also reports `delta_bad_raw`, `delta_fixed_raw`, both capped
variants, cap fractions, bad/fixed sign agreement, and wrapped MAE. These values
quantify the bug's effect. They do not by themselves prove that the fixed target
is learnable. Only after that audit passed was a short clean-root diagnostic
allowed to compare 1, 2-3, and 7+ torsion sign/cosine metrics. At that
historical stage, the latest strong-torsion checkpoint was not resumed unchanged
and recovered roots were not yet added. The July 16 handoff instead recorded a
completed fixed-100 capacity test and proposed a chi-only controlled audit
followed by a standard matched closed-loop rollout. The 2026-07-27 Static V5
promotion sequence supersedes that proposal; neither state calls for another
migration audit, corrective run, or torsion-only diagnostic.
