# MultiFlowDock / CoFlowDock Current Project Notes

Last updated: 2026-09-12

## Current handoff: PT V2 accepted; new Dynamic is the active milestone

Dynamic V3 angular readouts are implemented and have completed the bounded
first16/300-use capability run plus matched rollout. Protein chi improved
.393 -> .229 rad (15/16) and ligand rotation 2.449 -> 2.121 rad (12/16).
The subsequent matched K=10 evaluation found 20-step Candidate-0 success 3/16
and oracle best-of-10 success 11/16 at <2 A; all 16 had an oracle candidate
below 5 A. Thirty steps did not improve those rates and slightly worsened most
matched candidates. This is useful true-pocket fixed-subset sampling evidence,
not deployable Top-1, blind docking, or generalization. The read-only
rotation-semantics audit completed 16/16: the SO(3) teacher/integrator is
closed, while rigid
symmetry explains only a minority of the aggregate rotation residual. The
fixed16 model diagnostics are now closed; 20 steps is the selected bounded
inference protocol. The fixed16 endpoint audit completed 16/16 and selected
same-seed best-legal reachable targets. Training now supports explicit
`best_legal_reachable_v1`: it uses the stored PT witness only when current
Torch replay is legal, parity-clean, identifiable and strictly better, then
derives torsion/rotation/translation from the same endpoint. PT and model
shapes are unchanged; legacy commands remain measured-target by default. The
next milestone is one real-PT CUDA target-policy smoke followed by controlled
512-train / 128-validation population expansion,
with confidence/ranking deferred until the generator has distribution-level
evidence. Model, PT V2, Static and EquiformerV3 are unchanged. Local target
plumbing verification is 193 PASS / one external-backend skip; audit and
training use one strict-improvement selector. The CUDA checker accepts the
explicit target-policy option; its server execution remains pending.

The corrected real-PT official EquiformerV3 CUDA gate is PASS. The subsequent
73.2M Dynamic geometric-readout fixed32 run completed 2,048 updates and its
matched exact-apo 16-step evaluation completed 32/32 without execution failure.
Ligand translation and torsion learned strongly on the memorized rows, while
ligand rotation remained nearly flat, protein chi regressed, and protein-frame
mean gains were concentrated in 11 large-displacement rows. Final measured-holo
ligand RMSD averaged 5.628 A; no row reached 2 A. Thus the current model is
`TRAINED_ON_FIXED_SUBSET / CLOSED_LOOP_EVALUATED`, but not accepted for
full-data training or six-DOF refinement.

The teacher-ligand oracle completed without meaningful aggregate protein
improvement. Next is the implemented `--ligand-sensitivity` paired FP32
forward diagnostic with protein state/time held fixed; see `00` for scope.

The per-step fixed32 attribution pass is complete. Its preceding bounded
follow-up is the implemented `teacher_path_oracle_v1` ligand intervention on
the same checkpoint and rows: ligand follows the fixed-q0 target-derived FM
path while protein remains freely integrated. This tests whether accumulated
ligand-state error materially limits chi refinement. It is oracle diagnosis,
not blind inference. Do not add training, rebuild PT, change Static or revise
the architecture until that evidence is read.

Latest 2026-09-09 review repair supersedes the fixed-apo training-path wording
below: positive-time protein training now uses bounded target-independent
apo-near sources (`apo_near_v1`); exact t=0 retains exact apo. Translation and
rotation teachers follow source-to-original-endpoint paths, and chi uses an
unwrapped difference to the already chosen labelled endpoint. The constrained
decoder stays V4; source policy/noise are separately recorded in run/checkpoint
metadata. New diagnostics remove raw-frame or chi-phase progress features.
The chi width config is now effective; stale coordinate-aux tests and missing
warm-start provenance checks are repaired. At that implementation point local
verification was 72 PASS with one unavailable official-backend module; the
later real-PT/CUDA and fixed32 results above supersede that pending status.

2026-09-09 current Dynamic boundary: the V4 fixed64/evaluation evidence proved
useful ligand translation learning but weak ligand rotation, protein frame and
protein chi refinement. The bounded source/diagnostic review did not identify
a missing loss or integrator branch; it identified insufficient startup
training mass and readout information as the actionable bottlenecks. Dynamic
architecture V2 is now implemented as
`coflowdock-dynamic-v2-equiformerv3-pocket-joint-fm-sixdof-v2-geometric-readout`.
It adds raw independent frame state to the existing physical frame features,
scalar-conditioned equivariant frame heads, a centered-position equivariant
ligand rotation head, and canonical identity/directional geometry for protein
chi. Default training time is an explicit 25% exact-start, 25% near-start and
50% full-path mixture. PT V2, Frozen Static, the six DOF definitions, targets,
loss weights and constrained integrator are unchanged.

The V4 denoiser checkpoint is accepted only as controlled weights
initialization: unchanged tensors load exactly, the first seven frame-input
columns are copied and the four new columns are zero initialized, while the
four rebuilt readout prefixes are freshly initialized. Optimizer, counters and
output directory must be fresh. Local status is 60 Dynamic tests PASS and one
official-backend integration test skipped because the desktop lacks that
external checkout. The next action is one real-PT CUDA contract followed by a
fresh fixed64/2,048-update diagnostic from the protected V4 checkpoint; no
full-data Dynamic training is authorized yet.

Historical V4 geometry and fixed64 details follow below.

Dynamic's confirmed protein endpoint/integrator defect has been repaired
locally without changing the model, PT or Trunk. Protected crosslink/disulfide
residues remain non-independent outputs but can follow current covalently
connected frames; both training path and sampling step use the same INPUT-only
peptide/inter-residue bond-length correction. The former target-corrected
coordinate auxiliary is disabled pending a genuine constrained-rollout form.
Independent frame variables are now integrated separately from decoded physical
frames, avoiding projection/follower feedback. Bond correction uses a coupled
solve with explicit residual convergence, not an unchecked fixed sweep count.
Local status is 50 tests PASS / one external-backend skip. Before a fresh
fixed64 retrain, run the real-PT CUDA geometry gate on 1a99/1avd and the bounded
contract smoke; do not resume the old checkpoint as the same vector field.

The first new-Dynamic fixed64 probe has now completed 2,048 updates and saved a
denoiser-only final checkpoint.  Its sampled training metrics show substantial
translation-loss reduction, but they do not establish six-DOF memorization or
closed-loop refinement.  The immediate gate is the implemented fixed-q0
model-versus-zero and 16-step free-rollout evaluation on those same 64 rows;
formal full-data Dynamic training remains pending that result.

The user-reported final server acceptance on 2026-09-07 completed both durable
production PT V2 roots: APObind 10,339/10,339 and Apo2Mol 24,486/24,486.
Both scientific summaries report `PASS`; training-view and INPUT_ONLY strict
loads covered every published sample, strict collate completed, and
`input_only_target_open_count=0`. Total accepted training rows: 34,825. The
build processes have exited. The full PT build/audit is closed and must not be
rerun by default.

One population-accounting item remains: earlier planning documents recorded
34,881 frozen candidates, whereas the two accepted roots contain 34,825 rows
(difference 56). This does not negate either root's PASS, but the two durable
production manifests/exclusion ledgers must be read-only reconciled before a
formal Dynamic training population is declared. Do not rebuild PT to answer it.

The next milestone is the rebuilt pocket-conditioned Dynamic denoiser. Its
first implementation now exists under `multiflowdock/dynamic_v2/`: a 72.87M
parameter adapter over the pinned official EquiformerV3 blocks, a unique PT V2
six-DOF state/decoder/integrator, local atom plus all-residue/communication-
anchor graph, six independent heads, optional canonical Static context, and a
standalone training/checkpoint entry. Local synthetic official-backend tests
cover teacher replay, chi sign, six-head forward/backward and common-rigid-
transform equivariance and the frozen-Trunk adapter. The follow-up audit has
21 passing targeted tests, including CPU DDP two-update, bf16 and coordinate
gradient tests; see `00` for corrected paths and remaining implementation gaps.
This is
`IMPLEMENTED / LOCAL_SYNTHETIC_TESTED`,
not `TRAINED` or `CLOSED_LOOP_USED`; one real PT server batch and CUDA memory/
throughput remain the immediate gate.
The subsequent external-audit patch fixes singleton-anchor communication and
contextual chi readout, and strengthens the real-PT checker to six-head/backbone
two-update coverage. Its new numerical tests have not run in the cleaned local
environment (torch/upstream absent); the earlier 21 PASS is not re-claimed for
this patch. See `00` for the exact verification boundary.
The server real-PT gate now passes the pinned official backend, an FP32
reference and two A100 bf16 updates with all six heads and backbone changing.
The follow-up diagnostic attributed the 5.84 A peptide outlier to a missing-
target frame boundary and the 78.17 GB peak to bf16 training activations. A
checkpoint-compatible repair now interpolates only the unsupervised q_t frame
context across authoritative peptide paths, while keeping its loss mask off;
the official block-checkpointing policy and optional CPU activation offload are
implemented. The repaired real-PT memory/geometry gate is pending; see `00`.

The target is a 70--80M parameter EquiformerV3-based SE(3)-equivariant joint
Flow Matching model over ligand translation/rotation/torsions and all
action-valid protein residue frames/canonical chi. The implementation is not a
training or closed-loop result. It
must first run independently with an externally supplied pocket; the frozen
Static E2 context is optional conditioning added later.

## Historical PT task: selected full publication with bounded parallel workers

The approved fixes are implemented: authoritative apo protein connectivity
replaces generic proximity crosslinks, ARG chi4 is 2*pi-periodic, and ligand
torsion target validity reflects action/seed/target geometry. Protocol IDs and
strict validation/reuse checks are updated; old PT evidence is not relabelled.
The production selection stays frozen at 34,881 candidates. Static E2, seed,
AIDocking and future FM/RL direction are unchanged. Local checks pass; the user
reported the server standalone CPU contract PASS on 2026-09-04. Corrected
real16 build/replay is verified PASS; full publication remains unverified.
The parallel execution path and one-command server launcher are implemented;
the launcher checks serial/parallel artifact equivalence before full builds
and reuses exactly bound PASS evidence on interruption recovery. Final strict
loading, collate and scientific acceptance share one training-view read,
while INPUT_ONLY is independently verified; duplicate full acceptance passes
are removed.
No schema, seed, supervision or selection change is introduced by parallelism.
Current status is in
`00_PROJECT_NAV_AUDIT_CURRENT_STATE.md`; protocols and the short server check
are in `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`.

## 2026-09-01 Static Trunk E2 frozen for downstream use

The cap-2048 three-epoch Phase-II adaptation completed all 23,373 optimizer
updates, and its epoch-2 Trunk passed the matched fixed512 held-out gate using
the exact historical manifest, fixed split, `recall_safety_v1`, `tau_low=-1`
and cap 2048 without retuning. Relative to the pre-adaptation E9 baseline,
held-out Sparse-given-Broad pair recall improved from 86.96% to 87.40%,
end-to-end U8 pair recall from 83.89% to 84.30%, Apo2Mol/APObind/high-cost
conditional recall from 93.36%/83.05%/77.44% to
93.91%/83.41%/78.11%, and >=10 A pair pollution decreased from 49.81% to
49.71%. Conditional residue recall and ligand-atom coverage are 100%.

The current frozen Static authority is the archived Trunk-only checkpoint
`outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt`,
whose server-verified SHA256 is
`50983c7412448d9a4f9141fbb4226b9eb3cf095f480e0b791e6b4e7d34cc2b5e`.
Static is `TRAINED / FIXED512_VALIDATED / FROZEN / DOWNSTREAM_READY`; do not
continue Static epochs by default. High-cost recall remains cap-bound and
far-pair pollution remains an accepted recall-first cost. No new Dynamic
closed-loop docking claim is made; that gate belongs to the rebuilt downstream
model.

## 2026-08-31 Static E9 recall-safety cap selection

The repaired `recall_safety_v1` route has executed on the exact fixed512
manifest and passed the server contracts. Broad remains a high-recall locator
(94.42% U8 residue and 96.49% U8 pair ceiling). The repaired selector preserves
100% of Broad-reachable residues, but only 74.16% of Broad-reachable pairs at
cap 1024; APObind/high-cost rows remain substantially worse and cap-bound.
The frozen-weight 1024/1536/2048 sweep has now selected cap 2048 on calibration
and confirmed 86.96% conditional pair recall on held-out, versus 74.22% at cap
1024. APObind reached 83.05%; high-cost reached 77.44% and remains cap-bound.
The price is 49.81% >=10 A pair pollution and larger Sparse graphs, consistent
with the owner's recall-first priority. The maintained launcher/config now
support an E9 247k-Head weights-only cap-2048 migration. The bounded 200-update
server smoke has passed: all 200 optimizer updates completed, recall-safety was
active on every evaluable row, Sparse supervision ramped from zero to 0.05,
there were no OOM/nonfinite/catastrophic skips, peak allocation was about
33.8 GiB on an 80-GiB A100, and a run-local Trunk checkpoint was written.
This authorizes one complete natural-DataLoader adaptation epoch from the
protected E9 source; the smoke checkpoint is not the formal source.

## 2026-08-14 Static Phase-II formal Head promotion

The matched fixed64 C/D decision promotes the 247,105-parameter
`capacity_upper_bound_v1` Workspace8 readout to the formal Phase-II objective,
with Pairformer and the Head jointly trainable.  The earlier formal launch that
printed `head_parameter_n=13281` used a superseded configuration and must not be
resumed.  E6 remains the protected source: every non-Workspace8-Head Static
tensor must load exactly, while only
`static_trunk.workspace8_pair_head.*` may undergo the intentional
`small_v1 -> capacity_upper_bound_v1` shape migration.  The formal launcher now
fails before creating an output directory unless the target variant is
`capacity_upper_bound_v1`, its integrated parameter count is 247,105, and the
Head-only migration flag is enabled.  A bounded 300-update engineering smoke
is required before restarting the ten-epoch formal run.

## 2026-08-13 Static fixed64 A/B handoff (historical, superseded)

This section records the state before the completed C/D promotion above.

The matched dropout-free Workspace8 fixed64 A/B completed 2,048 optimizer
updates per arm and post-replay on all 64 rows. Both arms changed only the six
existing Workspace8-head tensors. BCE improved the frozen E6 readout, while
adding the current hard-ranking loss increased residue recall at the cost of
lower pair recall, substantially higher far-pair pollution and much higher
cap-hit. Neither arm passed the strict memorization gate. Phase-II Sparse
training remains paused. The next bounded diagnostic is now implemented as one
247,105-parameter, BCE-only, pointwise Head C on the identical frozen fixed64
protocol; it is an opt-in capacity upper-bound probe and not the production
default. A matched optional `pairformer_joint` arm is also implemented for the
same large Head, fixed64 manifest, seed, BCE and update budget: it updates only
the complete local Pairformer plus Workspace8 Head and keeps every other
Trunk/Sparse/Dynamic family frozen. This arm exists solely to distinguish
frozen-`pf_z` readout capacity from representation adaptability. The
final-audit failure was a
checkpoint-metadata omission, not a training failure; future compact
checkpoints and the legacy audit path are hardened. See
`00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` and
`04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md`.

## 2026-08-12 checkpoint separation handoff

All new checkpoint model states follow `train who, save who`: Trunk and
denoiser are never mixed in one new file, including joint training (which emits
a UID-bound pair). Run-local intermediate checkpoints stay in the run; only an
exit checkpoint is archived under `outputs/ckpt/{trunk,denoiser}`. The legacy
E6 mixed interrupt file is retained only as a one-time split source. The split
executed on the server and passed a 1,913-tensor bitwise reload/union check:
1,447 `static_trunk.*` tensors were written to the Trunk component and the
466-tensor complement (including `static_fusion.*`) to the denoiser component.
These historical outputs are weights-only; module-scoped exact-resume save/load
remains the required gate before the next training launch. See
`00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` and
`03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md`.

## 2026-08-12 Static V6C Phase-II recall-first Sparse implementation (historical gate)

FRONT stopped at the E6 interrupt source `ckpt_interrupt_E6_S63228.pt`.
Phase II is implemented under objective
`v6c_phase2_recall_safety_sparse_v1_global_ddp`: Workspace8 prediction-only
residue/ligand anchors plus core/boundary proposals feed Sparse Cross, recycle,
Sparse Distance and non-empty `Z_lr`; Dynamic remains disabled. Historical
`threshold_v1` remains available, while Phase II explicitly uses
`recall_safety_v1` and fails closed when protected anchors exceed capacity.

The first FRONT -> Phase-II transition reuses every model tensor but starts a
fresh optimizer/scaler/counter trajectory in a new output directory. The
fixed512 server replay has now executed against the E6 interrupt checkpoint:
256 calibration rows selected `tau_low=-1.0, cap=1024`, and the frozen choice
was evaluated once on the held-out 256 without retuning. Held-out
Sparse-given-Broad residue recall was 1.0, pair recall was 0.7345, and
end-to-end U8 residue/pair recall was 0.9418/0.7087. The next gate is exactly
one launcher-bounded 200-500-update smoke followed by its audit. Current state
is `IMPLEMENTED / LOCAL_TESTED / SERVER_REPLAY_EXECUTED /
PHASE2_SMOKE_NOT_RUN`.

## 2026-08-09 current Static Phase-I handoff

The active training mode is now V6C `FRONT` consolidation, not the earlier
automatic A1->A2->B takeover curriculum. It trains the existing V6C model on
four objectives only: Global distance (0.5), Pairformer distance (effective
0.125), Route retrieval (0.02), and Workspace8 pair/residue admission (0.01).
The forward ends at Workspace8; legacy Top-K Sparse selection, Sparse Cross,
Sparse distance and Dynamic are not executed or trained in this phase.

Use `configs/train_coflowdock_static_trunk_v6c_front_consolidation.yaml` and
`scripts/launch_static_v6c_front_consolidation_long.py`. The launcher runs the
compile/Anchor-free/DDP/V6C/FRONT contracts automatically, preserves the
source PT-V1 cache roots, RDKit-min-energy seed and OOM blacklist, then starts
complete-dataset epochs with effective global batch 4. It supports either four
GPUs with accumulation 1 or two GPUs with accumulation 2. A mid-epoch world-size
transition preserves model/optimizer/counters but explicitly restarts the current
epoch because cost-balanced DDP sample partitioning changes. The first old-V6C-objective -> FRONT
load reuses every model tensor but starts fresh optimizer/scaler/counters;
later FRONT restarts are exact.

## 2026-09-02 Data V2 handoff: production selection frozen; full PT build next

Verified 182427_308649 evidence closes the native V2 endpoint repair on the real
Frozen Trunk: scientific64 remains hash-bound PASS and all 64 samples pass CUDA
forward/loss/backward with canonical seeds, native endpoints and nonempty Z_lr;
no optimizer step occurred. The mixed gate is complete. The subsequent server
terminal output reports both production manifests frozen with verifier/hash
checks PASS: APObind 10,358 and Apo2Mol 24,523 admitted, 34,881 total. The 223
exclusions contain 219 profile blockers plus four unsupported seed cases.
Store those manifests, exclusion/provenance records, full PT payloads and later
full-data audit evidence inside the corresponding formal roots under
`/datasets/cache`; `/outputs` is disposable except for `outputs/ckpt` and must
not be a production-data dependency. Then build two formal PT roots and run the
full read-only scientific audit. Do not rerun completed mixed stages or rebuild
AIDocking. New Dynamic remains unimplemented.

The completed selection used
`tools/freeze_pt_v2_production_manifests.py`; its exact server command and
fail-closed `35,104 = 34,881 + 223` closure are owned by
`06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`. The freezer and PT-only
`datasets/cache` publication contract are implemented and locally tested; the
next step is full PT construction from those exact manifests, not another
freeze or mixed smoke. Selection success is not full PT publication evidence.

Historical repair sequence (not instructions to rerun completed stages):

The first real manifest-5 mixed build stopped after 31/68 positive publications
and exposed seed fallback, protein observed-order and heavy-target-index issues.
The source now keeps historical ETKDG first, adds deterministic bounded
fallbacks, accepts finite non-converged ordinary-organic refinements as valid
with provenance, preserves observed protein order and binds heavy input/target
atom spaces. Four metal-coordination controls remain immutable AIDocking data
but are explicitly unsupported by the current trainable PT seed profile.

The active server gate remains
`scripts/run_pt_v2_schema_v5_mixed132_smoke.sh`: it now builds positive64,
requires negative64 to fail closed, records fixed4 as unsupported evidence, and
then runs scientific replay plus Frozen-Trunk forward/loss/backward. Full PT is
not authorized until that evidence is reviewed. See the current-state and PT
owner documents for exact boundaries.

The first repaired rerun reached 63/64 positive publications. The remaining
`3uph` failure exposed one authority violation in PT target loading: target SDF
stereo was independently reinterpreted although AIDocking defines that artifact
as a coordinate carrier. The builder now binds target XYZ to identity chemistry
through the published artifact-to-canonical mapping. The subsequent report
reached 41/41 APObind positive publications (Apo2Mol had reached 23/23), then
exposed a post-build Loader collision on shared protein order UIDs. The loader
now verifies exact equality of those two endpoint/input metadata keys and
keeps the merged INPUT/TARGET views disjoint. That read-only verification then
exposed a genuine producer error: canonical atom residue names were mistaken
for raw PDB names, losing modification flags and potentially enabling invalid
chi actions. The producer now reuses the apo parser and checks shared INPUT
fields before publication. Protein geometry protocol v4 requires a fresh
same-selection mixed PT run; old affected artifacts cannot be repaired by a
Loader exception. AIDocking, seed and frozen Trunk are unchanged.

The latest rawfix run reached negative controls; root0 rejected all 49 samples,
but `5hlm` hit seed embedding failure before its expected mapping gate. Mapping
admission now runs before seed/ESM with the same mapper, 0.80/20 thresholds and
strict negative-reason checks. The runner accepts `MFD_REUSE_POSITIVE_RUN` to
verify and read-link the existing v4 positive64 roots into a fresh audit run;
it reruns negative controls and continues oracle/Trunk audits without rebuilding
positive seeds or ESM. See `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`.
The uploaded 161803 continuation now confirms positive64 and negative64 PASS.
Its scientific audit stopped on three frame/mapping semantic false alarms; a
producer-based reproduction also exposed opposite PT-dihedral/Rodrigues signs
in audit replay. The audit-only repair changes neither PT targets nor caches.
Use `scripts/run_pt_v2_scientific_continue.sh` to recheck existing positive64 and
then frozen Trunk, packaging evidence even on failure. No seed/ESM or negative
rebuild is needed. Corrected server geometry/Trunk results remain pending; full
PT is not yet authorized. See current-state and PT command documents.

The two formal AIDocking V2 production roots are complete and immutable:

```text
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105
```

APObind published 10,514/10,514 selected samples after selection revision 2;
Apo2Mol published 24,590/24,590 selected samples. The active data milestone is
therefore **AIDocking V2 -> PT V2**, not another RAW/CCD/mmCIF discovery or
AIDocking rebuild. Earlier dated paragraphs that say a full AIDocking build is
pending are historical snapshots and are superseded by this handoff.

The formal V7 lightweight preflight has now traversed all 35,104 published
samples with 24 workers: 35,104/35,104 sample audits passed, with zero timeout
and zero worker crash. Torsion protocol v3 passed its full topology contract for
all rows and closes the four historical non-separating coordination-graph cases.
The frozen lightweight admission result is 34,885 positive candidates and 219
current full-flex builder blockers. The blocker set is a capability/admission
boundary, not permission to delete or mutate AIDocking samples: 139 rows have
apo/holo mapping ratio below 0.80, 83 are C-alpha-only and have no residue-frame
feasibility, and one has too few common residues; these reason counts overlap.
The evidence archive SHA256 is
`51c1bae5ede5d90831638c2e9e7516199ccba8755b577540f8b95260ac94a59f`
and the deterministic semantic tree SHA256 is
`c42ec4d4ac7923edabc4e2286976bd9ff5325c6d1ff1b50e2fa9ecd38e186662`.

PT V2 remains unpromoted. The current source now implements these contracts as
`coflowdock-pt-v2-manifest-5`: strict identity-artifact chemistry authority,
explicit artifact-to-canonical-heavy mappings, fully bound seed/torsion/protein
endpoint protocols, apo-only frame/chi action topology, target-only alignment
gauge, authoritative peptide adjacency, and fail-closed endpoint shapes/masks.
This is implementation evidence, not completed server promotion evidence. The
active gate uses 64 positive builds, 64 negative fail-closed controls and four
fixed Torsion-v3/unsupported-seed evidence rows. Only after its build, oracle
replay and Frozen-Trunk forward/loss/backward evidence pass may a reviewed,
root-bound production manifest proceed to two separate full PT roots under
`datasets/cache`, followed by one full scientific audit. Existing PT-V1 roots,
AIDocking roots and final Static checkpoint remain unchanged.

The three external reviewers are research/audit assistants only; they do not
write candidate code. The current Chinese dispatch prompts and return-file
contract are owned by `CoFlowDock_V2_External_GPT_Dispatch_Prompts_20260803.md`
(content updated 2026-08-09). Main Codex reconciles their reports and performs
the single integrated PT implementation.

## 2026-08-06 current Static training handoff

The historical V1 200-update selector smoke completed, but it mixed rank-local
distance/coverage statistics with DDP-global selector/Sparse statistics and
averaged per-step epoch ratios. It proves the selector path runs; it does not
prove Sparse improved. Do not continue that V1 smoke as the promotion run.

The current `IMPLEMENTED`, not-yet-`TRAINED` objective is
`v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp`. It keeps the
trained V6b architecture/state-dict, parameter count, weights/LR, Sparse cap,
Route quota, PT/cache and downstream paths unchanged. It corrects only the
coverage-weighted DDP reduction for all Static distance/pocket losses and adds
DDP-safe raw-pooled logging plus label-free Sparse provenance diagnostics. Load
`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml` then
`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v2_globalddp.yaml`;
use `scripts/launch_static_v6b_pf_selector_smoke.py --objective-version
v2_global_ddp` in a fresh directory from E9. After its 200-update smoke, run
the fixed-manifest evaluator and the isolated selector/PF-distance/heavy-pocket
gradient probe. Only then start ten complete natural-DataLoader epochs from
the V2 smoke checkpoint.

Every formal continuation saves full optimizer-state checkpoints every 2000
optimizer updates. V2 is same-architecture with restored optimizer state, but
it is not objective-identical exact resume. Torch is absent from this Windows
workspace; compile passed locally, while the updated torch/DDP checks require
the server environment.

The source E9 checkpoint uses an older compact config that does not store
`static_trunk_only`. Its Static-only exact retirement path now validates that
legacy omission through the exact Static optimizer audit, while preserving a
hard failure for a checkpoint that explicitly declares non-Static training.

## 2026-08-05 self-contained AIDocking V2 production workspaces

Formal Data V2 publication no longer depends on `/outputs` or `/tmp`.
`tools/prepare_data_v2_production_workspace.py` compiles the complete
post-selection sample manifest, freezes every recovered-ligand SDF, official
entry mmCIF and CCD component referenced by the authority manifest, and can
transactionally move explicitly named historical evidence directories into
the dataset provenance tree. Every moved tree is inventoried and SHA256-bound;
the operation rolls back on failure and refuses broad moves of the `outputs`
or `tmp` roots themselves.

Formal roots are one direct child per dataset under:

```text
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/
```

and contain `provenance/`, `aidocking_v2/` and later `pt_v2/`. The normal
builder now requires `--publication-scope production`, the frozen selection
manifest and the frozen in-root authority manifest. Bounded disposable audits
remain `--publication-scope audit` under `/outputs`. Promotion smokes that
must survive cleanup use `--publication-scope dataset-validation` below the
matching frozen workspace and may select only a subset of its production IDs.
Dataset-specific server
paths and the one-time historical evidence move list are launch inputs, not
hard-coded project policy.

The historical selection/provenance workspaces are frozen and hash-verified.
After the shared single-heavy-fragment admission gate was applied, the first
Apo2Mol production workspace selected 24,598/24,601 RAW ligands and explicitly
excluded one strict-invalid plus two strict-valid multi-fragment candidates.
The fresh APObind server workspace selects 7,651 RAW-strict-valid plus 2,883
officially recovered ligands (10,534 total); the shared admission gate therefore
excluded two additional RAW-strict-valid candidates relative to the historical
pre-gate count. The first manifest-5 mixed smoke
exposed mapped explicit H retained by RDKit `RemoveHs`. Manifest-6 repairs the
already-intended heavy-only contract with `RemoveAllHs`. Its fresh 59-sample
server smoke then published 59/59 across RAW-preserved, unique recovery,
stereo recovery and repair11, with zero failures and no published explicit H.
The mixed-source AIDocking gate is therefore passed. The first Apo2Mol full
publication attempt completed all 24,598 tasks but the v1 bounded supervisor
misclassified eight normal worker retirements as crashes at the exact
`24 workers × 250 tasks` recycle boundaries. This was an IPC acknowledgement
race, not evidence of eight invalid samples: every reported worker had
`exitcode=0`, and the 88 recorded recycles plus eight false crashes account for
96 clean retirements observed by the supervisor. Supervisor v2 now keeps a
retiring worker alive until the parent consumes its final result. The guarded
wrapper can reuse the frozen APObind workspace and recover the existing
unpublished Apo2Mol root without overwriting published sample artifacts.

The server continuation then confirmed 24,598/24,598 task completion with zero
timeouts, zero crashes and 96 clean worker retirements. Its first strict root
verification exposed one distinct serialization-bound metadata defect: one
sample's manifest stored the pre-MolBlock in-memory physical-order UID, while
re-reading the exact published SDF produced a different ordered-graph UID even
though identity/target chemistry agreement still passed. Publication now
recomputes identity/order UIDs from the exact serialized artifacts, verifies the
pending root before exposing `root_manifest.json`, and explicit recovery archives
an invalid root manifest plus sample directory before rebuilding only invalid
semantics. The corrected Apo2Mol workspace has now formally published
24,590/24,590 samples with zero worker timeout/crash.

The follow-up fixed-eight serialization matrix established a separate format
boundary. Under RDKit 2025.09.4, V2000 and V3000 preserved the complete stereo
identity for none of the eight rare identities; canonical CXSMILES preserved
identity 8/8 but did not carry the explicit RAW coordinate-index mapping required
by the current artifact schema. The matrix's original order-UID column was later
found to be overly sensitive to harmless RDKit bond endpoint reversal and is not
used as the codec gate. The current SDF artifact contract therefore does not weaken stereo or
replace ordered SDF with a canonical string. Production selection now runs the
exact identity-SDF writer/parser round trip before freezing a manifest and
excludes an unsupported row as
`IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED`. The fresh Apo2Mol workspace
selected and published 24,590/24,601 and retains all 11 exclusions with
machine-readable reasons. The older 24,598 workspace remains immutable failure
evidence.

The first APObind full attempt used a workspace frozen before that roundtrip
gate. It produced 10,514 valid sample directories but withheld formal root
publication after 20 serialization-identity failures. The current repair does
not mutate chemistry or rebuild successful samples:
`tools/revise_data_v2_production_selection.py` appends a strict-subset selection
revision only when no AIDocking root has been published, archives the parent
workspace manifest and failed report, and records every removed sample ID. The
server gate has now passed: selection revision 2 published all 10,514 selected
samples, retained 7,138 exclusions,
reported zero failed samples/timeouts/crashes, and bound root manifest SHA256
`31d143f9ebb2385c00c02e2a771a76308112302b147a902bd349ac7649f81006`.

The first full-workspace launch also exposed a provenance relocation defect in
the historical repair11 authority JSONL: its row identities and hashes were
valid, but four artifact fields still named old `/outputs/...` paths after the
evidence tree had been moved under the APObind dataset workspace. The strict
loader correctly failed closed. `tools/materialize_data_v2_authority_bundle.py`
is now the sole repair entry: it accepts an exact source-manifest SHA256 and
explicit preserved roots, resolves only exact path suffixes, copies the four
authority artifacts into an atomic bundle, recomputes every evidence UID, and
publishes a new trust chain. It never edits the historical manifest.

## 2026-08-05 AIDocking V2 manifest-6 heavy-only repair

`coflowdock-aidocking-v2-manifest-6` makes explicit-H removal match the
existing heavy-atom artifact contract. Both source-order and canonical ligand
identity now use `Chem.RemoveAllHs`; temporary conformer hydrogens use the same
removal rule. RAW coordinate indices remain reversible through the preserved
private source-index map. Torsion V2 and canonical-conformer protocol versions
are bumped because identity/action UIDs can change for ligands whose mapped or
otherwise protected H were retained by `RemoveHs`. Manifest-5 roots remain
immutable historical evidence and are not upgraded in place.

## 2026-08-05 APObind full authority revalidation and repair gate

The official-CCD run covered all 2,936 historically evidenced APObind recovery
candidates and published 2,872 rows, with 36 stereo conflicts, 12 unresolved
stereo rows and 16 other failures. Evidence review found 11 of the latter were
contract artifacts: six compared legacy PDB bytes with current official mmCIF
bytes, and five compared representation-local CCD integer positions. Compiler
v5 instead binds both sources to the same entry identity and independently
rebuilds the official `atom_id`/coordinate mapping while retaining historical
indices as provenance. The repair11 server evidence passed 11/11 and the
deterministic merge now contains 2,883 authority-PASS rows plus 53 explicit
failures (36 stereo conflicts and 17 unresolved). Five non-unique/missing
entry-instance mappings remain fail-closed. After the shared ligand-admission
gate, the frozen production selection contains 10,534 rows rather than the
historical pre-gate 10,536 candidates. The manifest-6 mixed-source AIDocking
smoke passed 59/59. At that date the next gate was full APObind publication.
That gate later passed as recorded in the current Data V2 handoff above; full
APObind PT publication is still pending.

## 2026-08-04 AIDocking V2 manifest-5 RAW contract

The opt-in RAW publisher now implements the frozen ligand/protein authority
contract as `coflowdock-aidocking-v2-manifest-5`. Built-in Apo2Mol/APObind
layouts and future registered adapters share one publisher: strict-valid RAW
ligand chemistry is retained in RAW heavy-atom order; strict-invalid chemistry
requires a verified recovery authority row; default protein artifacts remove
water and unrelated hetero components; sample directories remain the validated
V1-compatible `raw_sample_id`. The command defaults to 24 CPU sample workers.

APObind now has an opt-in official-CCD authority compiler for that recovery
row. It independently revalidates the entry instance, CCD graph/charge/stereo,
historical atom mapping and RAW target coordinates, then publishes the strict
authority JSONL last. The implementation is locally syntax-checked; its fixed16
RDKit/Gemmi server gate is the immediate next action and full APObind V2
publication remains unauthorized until that run passes.

Adapters may declare either flexible apo-to-holo samples or rigid holo-only
samples. Holo-only samples are supported through AIDocking but are explicitly
rejected by the current apo-to-holo PT V2 profile. PT V2 remains manifest-4,
and full-data promotion still waits for the official-CCD APObind recovery
manifest plus server bounded validation. Existing legacy/PT roots and model
state dicts are unchanged.

## 2026-08-03 Data V2 implementation and promotion boundary

The project now contains one opt-in executable chain for
`RAW -> AIDocking V2 -> PT V2 -> strict loader`. It physically separates
INPUT from TARGET data, builds the canonical RDKit seed and Torsion V2 action
contract once, produces apo protein/ESM inputs and target-only CoFlow
supervision, and publishes immutable manifests last. APObind requires an
explicit component/source authority manifest; filename, first-file and protein
HETATM guessing are forbidden.

The 2026-08-04 independent reaudit first hardened this boundary to manifest-v3,
then manifest-v4 replaced opaque SHA256 sample-directory names with the exact
validated `raw_sample_id` used by V1 caches and exclusion lists:
identity and holo target now share the same physical atom order; root indexes
bind sample-manifest hashes plus recomputable root build semantics; input-only
loading is target-name-free; PT edge
rotor features, reachability and masks use one Torsion V2 contract; apo/holo
mapping is injective; residue-level altloc, symmetric atom names and explicit
protein loss masks are fail-closed. APObind publication selects only explicit
authority-PASS samples, and fixed manifests are first-class build/audit inputs.
These changes require fresh pre-v4 experimental V2 roots but do not alter model
parameter shapes or legacy PT roots.

The current source also provides one read-only PT V2 scientific audit covering
ligand canonical-seed-to-holo torsion reachability, residue-frame and chi
target coverage, full-atom frame-then-chi oracle replay, peptide C-N
continuity, missing segments, stable-core fallback modes, and INPUT/TARGET
atom-order/mask consistency. These are diagnostics and promotion gates; high
reachability error is not an automatic keep/exclude decision.

This is `IMPLEMENTED`, not yet full-data promoted. Synthetic end-to-end and
real Apo2Mol fixed16 PT/loader gates later passed on the server. Full PT
production still requires the current PT hardening, one mixed-dataset smoke,
both full builds and a full scientific audit. Existing PT roots remain
immutable and must not be swapped into a running experiment. See
`06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` and
`CoFlowDock_V2_Prebuild_Audit_Ledger.md`.

## 2026-08-02 Anchor-Free Static Trunk V6

The current source implements a new Static-only V6 contract focused directly
on pocket-residue recovery. Static pocket-center Anchor outputs and their
route/center/rank/Top-1 losses were removed. Global, Broad Pairformer, and
Sparse representative-distance learning remain; Sparse-selected logits are
merged back into the complete Broad map and deterministically pooled into a
Broad-local residue score. The whole-protein Final score retains Global Route
outside Broad and overwrites it with the Local score inside Broad;
`pocket_logits_res` is only a compatibility alias of that Final score. Runtime
metrics distinguish Route, Broad-only Local, and end-to-end Final AP, and emit
both exact (shell penalized) and strict (shell excluded) views.

Use `configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml` only for
a new weights-only migration run. V5 `static_trunk.*` weights are reusable,
but optimizer/scaler/counters must reset. V6 currently supports
`static_trunk_only=1` only. Fusion/Dynamic/Decoder and terminal consumers still
depend on the retired Static Anchor contract and are intentionally left for a
later migration; non-static use fails explicitly. See
`00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` for the full boundary.

## 2026-07-29 RDKit Canonical Static Seed Contract

The graph-seed V5 run was manually stopped and is now a retained baseline, not
an active exact-resume job. Its last usable checkpoint must be selected from
the server output before launching the next run.

A four-root source audit covered 37,730/37,730 complexes. Every original ligand
SDF still exists, while the intermediate cache SDFs are absent. The sampled
graph/SDF atom order and torsion topology matched in all 512 sampled complexes;
the two old-pool contract failures (`2y2n`, `3m1s`) were non-finite historical
MMFF energies, not atom-order failures. The two recovered roots are mostly
crystal-fallback historical torsion pools (1,232/1,235 and 5,117/5,123), so
their existing `rdkit_torsion_sidecar.pt` files are immutable history and must
not define a clean Static minimum.

For these four existing roots, build
`rdkit_min_energy_seed_pool_v1.pt` and
`ligand_rdkit_min_energy_sidecar.pt` together from one in-memory, ligand-only
ETKDGv3 pool. The Static sibling stores the finite-energy pool minimum on one
explicit per-molecule MMFF94s or UFF scale; input SDF conformers are removed
before embedding. The pair records its companion filename, protocol signature,
RDKit version, graph atom identity, and cross-file hashes.
The builder refuses to replace any existing target pair unless
`--overwrite` is explicit. Never use the historical
`rdkit_torsion_sidecar.pt` as the clean build target on these roots.
`graph.pt["lig_atom_pos_seed"]` remains the legacy Dynamic/Decoder/StateFlow
seed and is not overwritten.

This capability does **not** retroactively change the stopped V5 baseline.
`configs/train_coflowdock_static_trunk.yaml` stays on `graph` for matched
baseline evaluation. After the four-root clean pair passes full audit, a new
clean-seed run must load
`configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml` after the
base Static config and use a new output directory. Old Static checkpoints are
shape-loadable, but graph-seed to min-energy-seed continuation is a distribution
migration: load model weights, reset optimizer/scaler, and do not preserve
within-epoch exact-resume offsets.

## 2026-07-27 Graph-Seed Baseline Training And Promotion Boundary

The now-stopped baseline was **Static Trunk V5 static-only pretraining**. It
trained
the apo/seed-only global distogram, distogram-derived route, broad-pocket
Pairformer, sparse refinement, and final canonical Static outputs. Dynamic
Backbone, Static Fusion/Adapter, Local Interface Builder, Strict Decoder,
Terminal Affinity, and Terminal NCI were not optimized by this run. It was
not Dynamic/Decoder/full-DOF joint training.

No `CURRENT_STATIC_TRAIN_BLOCKER` was confirmed by the 2026-07-27 read-only
audit. The later manual stop was a seed-migration decision, not evidence that
the model/loss was unable to train. Preserve its checkpoints and metrics as the
graph-seed matched baseline.

The canonical V5 dataflow is:

```text
apo protein + ligand graph / seed internal geometry
-> shared-weight intra recycle x3
-> full ligand-atom x apo-residue global distogram
-> Global Factorized Pair Mixer
-> Global Belief Recycle x3
-> distogram-derived residue/anchor route
-> predicted broad pocket
-> pocket-local dense Pairformer x6
-> confidence/diversity sparse interface refinement
-> final canonical S_lig / S_res / S_anchor / Z_lr / distogram
```

Only the final recycle pass is canonical downstream state. Static forward must
not read holo coordinates, true-pocket labels, `x_t`, time, or the seed
ligand's relative apo-frame placement/orientation.

Use four independent state tags: `IMPLEMENTED`, `TRAINED`,
`CLOSED_LOOP_USED`, and `PLANNED_ONLY`. A head or loss does not prove
coordinate integration. In particular, current inference integrates ligand
translation/rotation/torsion, local `chi_dot`, and residue-frame
translation/rotation; it does not integrate `res_chi_update_all`. The former
compatibility-named lowrank/domain-like branch has been deleted from the active
model/config/loss/runtime contract and must not be restored.

Current issue scopes:

| Scope | Confirmed current conclusion |
|---|---|
| `CURRENT_STATIC_TRAIN_BLOCKER` | No model/loss blocker confirmed. A data-admission gate remains: all new clean seed pairs must build and pass full PT/graph/protocol preflight before training. |
| `CLOSED_LOOP_EVAL_BLOCKER` | Static ESM is not passed by the upper-bound trace tool's temporary forward config; blind stable-core can use holo-derived masks; no canonical blind model-ranked sampler is established. These do not affect static-only forward/loss. |
| `FULL_DOF_PROMOTION_BLOCKER` | All-residue chi and residue-frame actions are not yet a canonical peptide-continuous closed loop; overlap, ordering, continuity, and integrator contracts are unresolved. |
| `CONTRACT_HARDENING` | Static-enabled inference must fail fast when apo residue coordinates are absent; `high_gate` scope must be implemented honestly or renamed/removed. |
| `HYPOTHESIS_REQUIRING_EXPERIMENT` | Sparse unmatched conditioning, 100% clipping, and center/rank gradient competition require controlled measurements before intervention. |

The unique current action chain is:

```text
retain stopped graph-seed V5 checkpoints/metrics as baseline
-> build and full-audit four-root clean pool + canonical seed pairs
-> weights-only warm-start clean-seed V5 in a new output with reset optimizer/scaler
-> fixed heldout-manifest graph-vs-clean metrics and recycle rescue/harm
-> select and freeze the promoted clean V5 checkpoint
-> repair Static ESM inference, disable holo stable-core in blind mode,
   enforce missing-apo fail-fast, and establish a blind model-ranked sampler
-> freeze Trunk and train Static Adapter/Fusion + Dynamic Locator
-> validate p_anchor/p_res, context coverage, and dynamic rescue/harm
-> choose the coarse/fullres/chi integration design
-> implement protein coordinate integration and peptide-continuity safeguards
-> predicted-pocket full-DOF refinement
-> small-LR end-to-end fine-tuning
-> recalibrate Terminal Affinity and Terminal NCI
-> consider RL only after generator and scorers are stable
```

Do not immediately unfreeze every module, change Static loss semantics, or
change gradient clipping from the audit signals alone.

This repository is currently centered on the CoFlowDock v05 full-DOF line:

```text
input  = ligand SMILES or ligand graph + apo protein
output = holo-like ligand pose + hierarchical flexible protein response
task   = blind flexible docking learned as a state-dependent joint protein-ligand flow field
```

Torsion update: the clean-v0.2 correction was necessary but did not by itself
remove the multi-torsion architecture plateau. `Torsion StateFlow V3` is now
implemented as a checkpoint-compatible experiment branch with explicit current
signed phase, two-sided fragment state, torsion coupling, and endpoint phase.
The initial preflight, GPU smoke, corrective500, and long5000 are historical
stages that the July 13 server handoff reports as completed. Read
`CoFlowDock_Torsion_StateFlow_V3_Implementation.md` for their contracts and
evidence; do not restart them as the current default action.

The 2026-07-12 P0 hardening is merged: V3 fragment-axis features are genuinely
rotation invariant, strict input/schema checks fail fast, zero-LR groups are
gradient-masked during V3-only warmup, and current-run auto-resume restores its
optimizer/scaler while first migration intentionally does not. The preflight
command remains a reproducibility tool for a fresh V3 experiment, not the
current project promotion gate.

Packaging note: the Python package directory is lowercase `multiflowdock/`.
Do not case-rename it to `MultiFlowDock/`; Windows may hide that error while a
Linux deployment fails at `import multiflowdock`.

July 16 handoff note: the V3 final checkpoint subsequently warm-started a
fixed-100 oracle-pocket all-DOF capacity test. That branch completed 15,000
optimizer updates and a strict fixed-state one-step comparison at
`t=0.2/0.4/0.6/0.8`. The local source archive contains the diagnostic overlays,
but not the server checkpoints or evaluation tables, so numeric results below
remain handoff/run evidence rather than locally re-derived evidence.

Historical migration block: the July 10 torsion target audit confirmed a cache
semantic bug in `c_rdkit_torsion_fullpose_repair`. Legacy v0.1 sidecars store
the crystal angle in the project-custom `pi - RDKit` convention while normal
pool conformers use RDKit signed dihedrals, and the trainer subtracted them
directly. Do not resume strong-torsion training on legacy sidecars. The code now
defines an explicit v0.2 sidecar contract, provides a non-destructive migration
script, and fails fast if target construction receives an old or unknown
convention. This bug is confirmed; it was not established as the sole cause of
the torsion plateau.

Migration status as of 2026-07-11: both clean roots were migrated
non-destructively to sibling roots ending in `_torsion_v02`. All 31,372
complexes succeeded (`23,365` Apo2Mol + `8,007` APObind), with zero migration
failures and complete `graph.pt`/sidecar coverage. All new sidecars declare
v0.2 and RDKit signed-dihedral conventions; 141 legacy crystal-fallback pools
were included in the migration. The v0.2 target/reconstruction audit has now
passed all hard contracts. Historical targets agreed with fixed direction only
53.86% of the time and had a 1.93-rad wrapped target error, confirming severe
supervision corruption. At that historical stage, the next allowed step was a
1000-5000 optimizer-step clean-v0.2 fixed-target diagnostic. That gate was
subsequently superseded by the reported corrective and long5000 runs.

For figures and method text, distinguish the task input from one iterative
forward input:

```text
task input:
  apo receptor structure + ligand identity/graph
  -> construct or sample a seed ligand conformer

forward input:
  current joint recognition state x_t + time/noise + apo-safe context

terminal generated output:
  predicted holo-like protein-ligand complex
```

`holo-like` is intentional: an inferred complex is not the experimental holo
reference. `Ligand-bound structures` is acceptable only for a plural candidate
set and is too narrow when the protein response is also part of the output.

The historical generator architecture is no longer the old local-pocket-only
or RDKit-only debug route. The upgraded branch keeps the trained backbone reusable and
replaces the old decoder/head stack with an interface-preserving
BRSE3/e3nn TP-lite strict SE(3) decoder. Earlier generator training kept the
base multi-DOF objectives and weak interaction supervision active while the
new decoder learned a stable geometry field:

```text
ligand translation / rotation / rotatable-bond torsion
protein full-residue frame translation / rotation
K=4 compatibility-named lowrank/domain-like coarse response
all-residue side-chain chi
local active pocket chi/frame refinement
weak NCI / interaction pair and geometry auxiliaries
CoFlow current-state correction and ColdBridge bridge are staged for later
```

That list describes the historical generator branch. The lowrank/domain-like
coarse response item was subsequently retired; it is not a current or planned
protein degree of freedom. Old Dynamic checkpoints are weights-only migration
sources with retired keys stripped and fresh optimizer/scaler state.

As of 2026-06-18, the BRSE3/e3nn branch also exposes backbone equivariant
vector channels for ligand, protein residues, and pocket anchors (`v_lig`,
`v_res`, `v_anchor`). The strict decoder consumes the protein-side vector
channels as learned SE(3)-equivariant bases, ligand-conditioned pocket belief
is on by default, ligand-to-anchor and ligand-to-residue feedback are active,
residue graph `prot_res_edge_attr` / `prot_res_edge_type` are consumed, and
an invariant global-to-local residual bridge writes global pocket/search
context back into local ligand/residue/anchor scalar tokens before the local
DOF heads. This bridge does not directly generate xyz vectors; downstream
vector outputs still use equivariant geometric bases.
Existing Stage A checkpoints remain reusable through shape-safe resume: old
same-shape tensors load and newly added vector-bridge / global-to-local bridge
tensors cold-start.

The forward system is already dynamically state-conditioned, but it is not yet
a learned high-level recognition controller. At every integration step it
recomputes pocket/residue belief (`p_anchor`, `p_res`), broad routing, and a
current-pose local candidate interface. The latter is a provisional interface
hypothesis derived from `x_t`, not a known binding interface, and can be wrong
in blind-search states. Global anchor/residue routing remains available so the
local context is not the only pocket signal.

The strict decoder uses gate-free protein DOF modulation. Residue-frame and
all-residue/local chi updates are predicted directly as state-conditioned
signed coefficients or bounded velocities, matching the ligand pose/torsion
design. Legacy frame/chi gate-named fields remain neutral compatibility
placeholders. Retired lowrank keys are handled only by explicit checkpoint
migration; exact Dynamic resume across that deletion is forbidden. Training
also applies the full-DOF LR
multiplier to the actual strict protein heads and includes a weak default
under-amplitude penalty for nonzero protein targets.

As of 2026-06-24, the active strict torsion output path has its own optimizer
group: `strict_se3_decoder.torsion_head.*` and
`strict_se3_decoder.static_torsion_prior_coeff.*` use
`lr_mult_strict_torsion_head`. This corrects an optimizer-routing mismatch
without changing model tensors or checkpoint contents. The default project
configuration now prioritizes torsion direction after amplitude recovery,
uses mixed hard RDKit conformer sampling, and records sign quality by target
magnitude (`5-10`, `10-30`, `>=30` degrees). CoFlow remains off for this
continuation.

As of 2026-06-25, the old in-flow complex-level affinity prototype has been
removed from the generator. The previous `affinity_head.*` tensors, forward
readout, optimizer group, and `affinity_score` / `affinity_type` losses are no
longer part of the active model. Affinity label parsing is intentionally
preserved: labels can still be matched online from a PDBbind-style index by
inferred PDB ID, with Kd/Ki preferred over IC50 when both are available, and no
affinity sidecar is generated. Future affinity work should be redesigned as a
terminal / near-bound candidate-bank scorer, not as a dense loss for arbitrary
flow-matching intermediate states. See
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`.

As of 2026-06-29, the replacement affinity code surface is an independent
terminal / near-bound PDBbind value scorer, not a generator head:
`multiflowdock/models/terminal_affinity_scorer.py` plus
`scripts/train_terminal_affinity_scorer.py` and
`configs/train_terminal_affinity_value_pdbbind_v1.yaml`. It freezes a
pretrained Static Trunk, reads terminal candidate geometry, and trains about
26-27M scorer parameters, with a hard design budget below 30M. It is intended
to be trained from scratch; old terminal-affinity scorer checkpoints are not a
compatibility target. The current scorer is structure/space/chemistry aware and
locally direction-aware: it fuses Static Trunk `z_lr` pair priors,
route-weighted residue singles, contact/distance/NCI/uncertainty semantics,
chi/resframe relevance priors, residue-point geometry, ligand atom to protein
atom/site contact features, side-chain/backbone atom-site evidence, ligand
chemistry flags, and a ligand seed-to-candidate conformational deformation
proxy. A small local equivariant atom-site encoder uses near-interface
ligand-protein atom relative directions internally and returns invariant
embeddings for the scalar value head. Outputs are
`p_affinity`, optional `affinity_sigma`, and binary `affinity_type_logits` for
`Kd/Ki-like` versus `IC50-like`. The future Binding Likelihood /
bind-vs-nonbind module is reserved as a separate later ~10M scorer and is
intentionally not implemented or trained in this version.

The scorer logs coverage/sanity fields such as `protein_atom_feat_used`,
`protein_atom_feat_valid_frac`, `protein_atom_feat_source_cold_frac`,
`sidechain_flag_used`, `backbone_flag_used`, `ligand_chem_used`,
`ligand_deformation_used`, `torsion_quad_used`, `atom_site_valid_frac`, and
ligand-protein distance/clash summaries. Repaired/new ColdBridge sidecars carry
same-order `cold_protein_atom_feat` plus cold side-chain/backbone flags for the
holo-aligned cold atom list. `trust_cold_prot_atom_feature_order=1` is now only
a legacy fallback for reusing `protein_atom_static.pt` by index when cold self
features are absent. Existing caches can be repaired in place with
`tools/repair_cold_prot_atom_features.py` and audited with
`tools/audit_affinity_prot_atom_feature_coverage.py`; after repair, prefer
`cold_self_all_ok` / `protein_atom_feat_valid_frac` over the legacy
static-vs-cold count match. Validation split support is intentionally not added
in this branch.
After the first smoke run, the scorer's edge selection was reworked to be
interface-local at pair level: raw holo/near-bound ligand-protein geometry is
audited separately from selected scorer edges, ligand-residue edges can be
formed from direct ligand-to-protein-atom proximity rather than residue-center
distance alone, Static Trunk route/contact/NCI edges supplement the near
terminal geometry, far static context is tightly budgeted, and edge caps prefer
near/contact pairs before shell/static/far context.

As of 2026-07-06, terminal NCI / interaction scoring has its own independent
code surface, separate from both the generator and the terminal affinity value
scorer:

```text
model file: multiflowdock/models/terminal_nci_interaction_scorer.py
train script: scripts/train_terminal_nci_interaction_scorer.py
config: configs/train_terminal_nci_interaction_v1.yaml
tools: tools/inspect_terminal_nci_params.py
       tools/check_terminal_nci_contract.py
       tools/test_terminal_nci_equivariance.py
       tools/audit_nci_candidate_recall.py
checkpoint schema: coflowdock_terminal_equivariant_nci_scorer_v1
```

This scorer freezes Static Trunk context and trains an under-30M terminal /
near-bound interaction scorer from scratch. It predicts pair-level interaction
existence / type / geometry plus ligand-atom and protein-residue site/type
logits. Protein atoms provide local geometry and directional context, but they
are not a formal supervised site output in the default branch. Terminal NCI
training now requires terminal/holo ligand, residue, and cold holo-aligned
protein-atom geometry by default, filters empty interaction sidecars by
default, and no longer exposes the unsupervised `interaction_quality_logit`
readout. Sidecar labels are loss-only. The preferred NCI training path is now
`nci_candidate_mode=full_ligres_compact`: build the full ligand atom x protein
residue universe for audit/label matching, use a label-free compact selector
from terminal geometry plus Static Trunk role/static-prior signals, then union
all valid positive labels before the heavy pair blocks. This keeps training
positive recall at 1.0 without sending 50k-100k full-universe edges through the
28M scorer. Pure `full_lig_res` remains available only for audit/debug because
it can OOM on large complexes. The legacy sparse role-quota builder remains
available as `candidate_mode=sparse` for low-cost comparison. Static-prior-high
but terminal-geometry-far edges are treated as hard negatives so the scorer
learns not to trust apo/seed prior without terminal structural support.
In compact full-ligres mode, monitor both the full universe and the compact
training set: `full_universe_edge_n`, `selector_edge_n`, `compact_edge_n`,
`edge_compression_ratio`, selector recall before positive union, and
`train_positive_pair_recall` / `train_positive_missing_n`. Rows with
out-of-bounds ligand or residue indices are filtered before loss/matching and
logged as `label_pair_filtered_oob_lig_n`,
`label_pair_filtered_oob_res_n`, and `label_pair_filtered_unrepresentable_n`;
they are data/schema defects, not candidate-builder misses.

As of 2026-07-07, Terminal NCI scorer warmup also has explicit scoring-safety
guards. During training, raw existence/type/geometry/site logits are checked
before any finite cleanup; NaN/Inf now fails fast instead of being silently
converted into zero logits. The trainer logs raw finite/absmax diagnostics and
head gradient norms on every step, and can abort a run if positives and
negatives remain stuck at the 0-logit `0.25` baseline after warmup. If a bad
Terminal NCI scorer checkpoint must be reused only for its trunk/pair encoder
state, use `--reset_scoring_heads_on_resume 1`; otherwise prefer from-0 scorer
training with `--static_ckpt` pointing at the latest pocket-locator Static
Trunk checkpoint.
The from-0 stability patch also normalizes scorer-head inputs with
`edge_final_norm`, `lig_site_norm`, and `res_site_norm`, checks
`raw_edge_final` before scoring, clamps head inputs to a conservative range,
and aborts before/after optimizer updates on non-finite gradients or
parameters. This changes the standalone Terminal NCI scorer state_dict, not the
generator or Static Trunk; treat older Terminal NCI scorer checkpoints as
debug-only unless loaded shape-safely for a deliberate experiment.
The same stability line fixed the first-backward NaN source in geometry
auxiliary loss: `geom_target` may still use NaN as a missing-value sentinel, but
`smooth_l1_loss` is now computed only after valid prediction/target elements
are sliced out. If `w_nci_geom=0`, geometry loss graph construction is skipped.
This prevents masked NaN targets from poisoning upstream gradients.

The confirmed paper abstract and claim boundaries are maintained in
`PAPER_Core_Ideas_Claim_Boundaries.md`. The paper thesis is that CoFlowDock
models flexible blind docking as a state-aware multi-DOF generative flow, with
NCI/CoLDDT/Affinity confidence signals and a later reinforcement-learning
post-training plan for recognition-path control.

## Historical July 16 Generator Handoff

The fixed-100 capacity branch finished before the current Static V5 long run.
It showed real one-step learning in
ligand torsion, protein residue-frame motion, and low-rank motion, but local chi
did not improve and full-res chi improved only weakly. Its action chain at that
historical handoff was:

```text
chi-only controlled overfit/audit
-> standard reproducible closed-loop inference/evaluation entry
-> matched small-scale rollout across V3 start / step5000 / step15000
-> checkpoint promotion or rejection from complete docking metrics
-> return to predicted-pocket full-DOF training
```

This chain is superseded by the 2026-07-27 canonical action chain above. Do not
continue the fixed-100 joint run unchanged, and do not promote
`ckpt_step15000.pt` from one-step losses alone. The following remains the
governing modeling strategy:

```text
Adopt pocket-guided inference and training as the main line.
Static Trunk + backbone p_anchor/p_res determine the candidate pocket/range.
Then ligand starts are placed inside the predicted pocket and trained/refined
with pocket-local noise.
Do not keep optimizing the generator to pull wrong/far-global ligand states
back into the pocket as the main objective.
```

The Static Trunk that serves this strategy is now the checkpoint-migratable V5
Global Belief Recycle model built on the trained V4 route-free global-distogram
base. Protein and seed-ligand intra encoders recycle first;
a four-block Global Factorized Pair Mixer then propagates the full ligand-atom x
protein-residue pair table only along ligand covalent/trusted-spatial edges and
an apo residue 24-NN graph. The final global distogram is produced before any
cross Top-K. Distogram proximity defines coarse residue/
anchor pocket belief and a label-free broad pocket. Full triangle
multiplication, triangle attention, pair transition, and pair-biased single
updates run in six Pairformer blocks only on all ligand atoms x those predicted broad-pocket residues
(default 96-192 residues). Pair-specific confidence then selects the bounded
sparse interface; recycled sparse Cross Blocks produce final `Z_lr`. V5 adds
three global belief passes between intra encoding and broad-pocket selection.
Pass 0 predicts a global distogram/route; detached pair, distogram, route, and
route-uncertainty feedback are projected and fused inside bounded chunks into
one feedback tensor for passes 1 and 2. Full pair states from intermediate
passes are never retained as diagnostics. Only the final pass drives the canonical broad pocket,
Pairformer, sparse edges, and downstream output.

Its canonical outputs are:

```text
S_lig / S_res / S_anchor
Z_lr
full global ligand-atom x residue distogram
```

The existing route/contact/8-bin-distance/uncertainty fields are derived
compatibility views for dynamic and terminal consumers; they are not separate
competing Trunk heads. Default Trunk training uses one hierarchical distance
semantics: balanced all-pair global CE plus independently weighted broad-
Pairformer and final sparse-refinement CEs, followed by small
anchor-route CE for explicit coarse pocket localization. Holo/crystal geometry
is loss-only and never participates in route, broad selection, edge selection,
or recycling.
Old parameterized Static NCI/DOF-relevance heads are removed; neutral public
tensors preserve terminal scorer shapes until those scorers are recalibrated.
Use `configs/train_coflowdock_static_trunk_global_distogram.yaml`; the old
selected-edge-only distance continuation config has been removed.

V4 preserved V3 parameter names and shapes wherever semantics were unchanged.
V3 Pairformer blocks 0-3, intra/global/sparse modules, geometry residuals, and
the conditioning adapter migrate; the Global Pair Mixer and Pairformer blocks
4-5 cold-start under separate LR groups and a 200-update linear warmup. The
accepted fixed migration source is
`/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v3_pairformer_migration_smoke500_from_run9_2gpu23_20260721_194137/ckpt_step500.pt`;
do not substitute the mutable `ckpt_latest.pt` alias. Its required source
architecture is `global_distogram_v3_broad_pairformer_endpoint_contract_v3`.
V4 subsequently passed its CUDA contract/smoke and was trained to the reported
`ckpt_step15000.pt`; it is the immutable baseline/source for V5 acceptance.
V5 preserves the canonical output API and reuses the complete V4 Trunk. Only
the feedback adapters/scales cold-start; optimizer, scaler, epoch, global-step,
optimizer-step, and Static architecture counters reset for the one-shot
migration. Backward-safe base configs remain V4/one-global-pass; the V5
migration overlay must be loaded last to opt into three global passes. Terminal
Affinity/NCI derive one-pass V4 versus three-pass V5 behavior from the frozen
Static checkpoint and reject unversioned or incomplete V5 checkpoints. The
current Static action is: V5 CUDA contract -> internal V5 one-pass/three-pass
zero-feedback equivalence audit -> 1000-microstep/200-update GPU2/3 smoke ->
cost-stratified fixed-256 matched V4 versus V5/pass0-pass1-final audit, plus a
high-cost-32 memory stress audit. The fixed audit enforces CE/DCC/top1 and
conditional rescue-versus-harm thresholds and exits nonzero on failure. Do not start a V5 long
run before these gates pass.

The reason is methodological: asking a velocity-field decoder to learn
long-range blind translation, pocket discovery, and pocket-internal refinement
from the same loss makes training hard to diagnose. The implemented locator
phase used `configs/train_coflowdock_joint_pocket_locator.yaml`. It constructs mixed
current states (`true-pocket`, Static-Trunk `pred-pocket`, `wrong-pocket`, and
`far-global`) and supervises dynamic `p_anchor` / `p_res` against the true holo
pocket. This trains the model to propose and recalibrate the pocket first; a
later full-DOF refinement phase can start ligand poses near the proposed pocket.
Wrong/far states are kept as diagnostics, safeguards, or future rejection/ranking
cases; they are not the target distribution for full-DOF pose/torsion/protein
refinement.

The default anchor-level route loss is `w_static_anchor_route=0.08`; optional
locator fine-tuning may additionally enable center/rank losses. Training metrics
include `static_anchor_topK_hit`,
`static_anchor_dcc_mean`, and dynamic `belief_anchor_*` / `belief_res_*`
localization metrics. These are the primary training-time signals for pocket
localization. Do not infer pocket-finding ability from total loss or translation
loss alone.

As of 2026-06-27, Joint Pocket Locator also protects the dynamic backbone from
losing the true pocket when current `x_t` is wrong or far away. The backbone
keeps a bounded static top-K anchor/residue route visible independent of current
pose distance, scales static route bias more strongly at high noise than low
noise, and can apply a wrong/far-state KL consistency loss from static anchor
prior to dynamic `p_anchor`. New `bb_*` diagnostics report the actual backbone
context coverage of true-pocket anchors, residues, and sidecar contact residues,
including high/mid/low-noise and true/pred/wrong/far state buckets. These
metrics answer whether the model had the pocket neighborhood in its message
graph before judging whether `p_anchor` learned the right belief.

Historical locator stage (2026-06-27): the next continuation at that time was P3 top1-pred-pocket
strengthening. Use `configs/train_coflowdock_top1_pred_locator.yaml` after the
joint locator overlay. It changes the state mix toward pred-pocket, uses a
top1-biased pred-pocket sampler with small top2/top3 and hard-negative
exposure, and adds loss-only top1 center/ranking objectives for both Static
Trunk anchor logits and dynamic Backbone `p_anchor`. This remains checkpoint
compatible: no model tensors or cache schema change. The intended capability is
not merely top-K coverage; top1 pocket center/rank and predicted-pocket
context coverage must become reliable enough to place ligand starts into the
selected pocket before local full-DOF refinement.

The accepted pocket-guided design reference is
`CoFlowDock_pocket_guided_inference_and_refinement_training.md`. Its governing
rule is: infer pockets with Static Trunk + Backbone, place ligand starts into
the selected pocket, then train/refine inside that pocket. Its staged
refinement policy called for oracle-local / good-pred-local / hard-pred-local starts,
apply clipped pocket-local translation, use `c_rdkit_torsion_fullpose_repair`
for internal conformer repair, and set full-DOF loss weight to zero for
bad/wrong/far starts.

Historical refinement transition (2026-07-05): the implemented next step at
that stage was the R0a oracle-pocket coverage-first refinement smoke via
`configs/train_coflowdock_pocket_refine_R0_oracle.yaml`.
This path uses `pocket_refine_joint=1`, `pocket_refine_mode=oracle`,
`dof_schedule_enable=0`, and `pocket_locator_joint=0`, so it avoids locator-only
forced-zero logic and keeps starts 100% oracle-local. It keeps hard-refine,
Static auxiliary losses, and fullres / low-rank receptor losses off while it
logs `pref_*` coverage diagnostics: selected local residues, native contact
residue recall at 4.5/6/8A, local protein atoms, native atom-contact residue
coverage, active-chi contact-residue coverage, candidate interaction-pair
coverage, cap-hit flags, and the effective `pref_full_dof_weight`. At that
historical gate, 500-1000 steps were run before proceeding to R1 /
good-pred-local refinement. This is not a current command.

The historical Stage A3 full-DOF continuation remains valid provenance:
ligand pose/torsion, protein full-residue frame, low-rank/domain motion,
all-residue chi, and weak NCI / interaction geometry supervision were active.
CoFlow targets must remain `current_geom` whenever CoFlow is re-enabled, but
online CoFlow decoys, CoFlow losses, and ColdBridge-CoFlow bridge were not part
of that locator phase. The old affinity head/loss path and its generator CLI/YAML
fields have been removed, while `enable_affinity_labels` remains available for
label coverage audits. New
affinity training uses the separate terminal value-scorer script/config only.
CoLDDT, Binding Likelihood, and RL remain paper/method designs and future
engineering stages unless current code/logs prove otherwise.

When analyzing a locator-era run, identify that phase first. Do not judge it as
a pure FM/full-DOF run or as an RL run.

The registered future engineering audit is broader than amplitude alone:

```text
DOF direction / amplitude / basis reachability
weak-NCI candidate and instance-geometry coverage
ligand-protein atom micro-edge activity
passive physicochemical context
optional energy/clash teacher safety and FM-target agreement
```

Current code-grounded boundaries are recorded in
`CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md`.
Interaction pair coverage must not be confused with atom micro-edge coverage or
DOF quality. The active repulsion implementation is a soft near-contact field,
not a strict overlap-only clash score; active energy losses remain off until
detached diagnostics and an isolated pocket-retention smoke justify them.
The separate state-semantics audit
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` records the
terminal-candidate boundary for affinity, the target-recovery interpretation for
interaction sidecar supervision, and the requirement to build candidate /
trajectory banks before serious confidence, affinity, reward, or RL training.

The intended long-term recognition loop is layered rather than a single
overloaded loss: current-state routing and multi-DOF generation form the inner
loop; confidence/CoLDDT and terminal affinity score generated candidates in an
outer loop; only then may a separate offline RL controller learn bounded routing,
context-budget, accept/stop, and refinement decisions. It must not directly
replace the molecular velocity field or reintroduce learned multiplicative gates
on raw protein DOF outputs.

## Current Handoff State

The V3 checkpoint used to initialize the completed capacity test was:

```text
/home/dataset-local/data_local/wuzheyu/outputs/
pocket_refine_torsionV3_long5000_from_step808700_2gpu23_run1/ckpt_epoch0.pt
```

The July 16 handoff additionally reports fixed-100 checkpoints at step 5000 and
step 15000 plus `[FIXED_STATE_MATCH_PASS]` for 400 identical states per
checkpoint. Start-to-step15000 changes include total loss -13.47%, torsion loss
-18.15%, full-res frame translation -16.36%, full-res frame rotation -10.66%,
low-rank translation -28.90%, and low-rank rotation -10.10%. Local chi changed
+0.27%, identifying it as the clearest current failure. These results establish
capacity on fixed states, not closed-loop docking quality or checkpoint
promotion. Historical Stage A3 checkpoints remain ancestry/provenance only.

## Current Data Roots

Formal four-root training currently uses:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

The server handoff reports counts 23,365 / 8,007 / 1,235 / 5,123, total 37,730,
with zero complex-ID overlap. These counts and deletion of the old roots are
locally unverified; recheck them and the applicability of the historical 141-ID
blacklist before generating a formal four-root command.

## Documentation Families

The repository has two documentation families. Keep them separate.

### Project / engineering state

These files may contain current checkpoints, active cache roots, commands,
unfinished issues, OOM state, and engineering progress:

| File | Purpose |
|---|---|
| `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` | Current status, active checkpoints, data roots, and hard rules |
| `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md` | Architecture, degrees of freedom, forward/no-leak boundaries |
| `02_TRAINING_MODES_CORRUPTION_REPAIR.md` | Training curriculum, corruption/decoy design, overfit strategy |
| `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md` | Loss roles, stable full training command, resume semantics |
| `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` | Only durable decisions from old experiments; obsolete run diaries removed |
| `05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md` | Monitoring, dashboard, logs, failure checks |
| `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` | Full PT/cache production and recovered-data workflow |
| `08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md` | Forward framework, interpolation schedules, target construction, losses |
| `CoFlowDock_FM_Torsion_Target_and_Noise_Semantics.md` | Code-grounded semantics for `c_rdkit_torsion_fullpose_repair`, RDKit torsion sidecars, seed/proj/crystal fields, and current FM noise schedule |
| `coflowdock_training_guidance.md` | Current training policy and monitoring thresholds |
| `CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md` | Evidence-gated audit of DOF behavior, weak-NCI/local atom paths, and energy/clash safety |
| `CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` | State-semantics boundary for affinity, interaction recovery, confidence, candidate scoring, and RL rewards |
| `CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md` | Implemented apo/seed-only Static Constraint Trunk migration; current S2 uses a widened ~5M Static Fusion adapter |

### Paper / method

These files are paper-facing and should not be used as run diaries or
checkpoint trackers:

| File | Purpose |
|---|---|
| `PAPER_Core_Ideas_Claim_Boundaries.md` | Final abstract, core ideas, paper-safe contributions and claim boundaries |
| `PAPER_Forward_Network_Architecture_Methods.md` | Paper-facing forward architecture and Methods text |
| `PAPER_Output_Taxonomy_NCI_Energy_Clash.md` | Paper-facing output taxonomy, NCI heads, energy/clash boundaries |
| `PAPER_NCI_CoLDDT_Affinity_Method_Design.md` | NCI/CoLDDT/Affinity method design and claim boundaries |
| `PAPER_Confidence_Reward_RL_Integration_Design.md` | Confidence, ranking, reward, and RL integration design |
| `PAPER_RL_Posttraining_Mainline.md` | RL post-training method plan for recognition control |

## Non-Negotiable Rules

1. Use `coflow_lig_tor_target_mode=current_geom` for CoFlow ligand torsion.
2. Use `coflow_res_tr_target_mode=current_geom` for CoFlow protein frame targets.
3. Treat FM and CoFlow as different current-state teachers; do not interpret
   residual disagreement as a global sign bug.
4. During Stage A, keep CoFlow online decoy, CoFlow losses, and CB bridge off;
   turn them back on only in a later staged continuation after decoder metrics
   are stable.
5. Keep full-DOF heads and weak interaction losses on, but strengthen difficult
   paths gradually.
6. The historical Stage A3 baseline was not changed merely from early amplitude
   ratios. Accumulate 2-3 complete epochs, then follow the registered Phase 0
   audit before changing loss, scale, target, or architecture.
7. Do not enable affinity loss as a dense current-state training objective.
   Affinity belongs to terminal / near-bound candidate scoring after confidence
   and candidate-bank validation.
8. Use auto-OOM resume for unattended full-data training, and keep blacklist
   files as part of the training state.
9. Do not claim MD-level dynamics. The validated claim is hierarchical flexible
   docking with receptor frame, low-rank/domain-like, side-chain chi, and local
   refinement degrees of freedom.

### 2026-07-05 R0a code-review follow-up

The R0 refinement entry has been tightened into an oracle-local coverage-first smoke. `configs/train_coflowdock_pocket_refine_R0_oracle.yaml` now sets `dof_schedule_enable: 0`, keeps `p_refine: 1.0`, disables hard local corruption, disables Static Trunk auxiliary losses, freezes Static Trunk weights, and keeps fullres / low-rank receptor losses at zero. Its purpose is to verify local residue / protein-atom / interaction-candidate coverage and basic ligand DOF gradients before R1 receptor-light refinement. New diagnostics include native contact residue recall at 4.5/6/8A, active-chi contact-residue coverage, and cap-hit flags for local residue, local atom, and candidate-pair budgets.

2026-07-06 follow-up: the local interaction candidate builder now uses a
no-leak union of residue-center candidates and protein-atom-nearest candidates
mapped back to residues, then applies a balanced cap. The public interaction
head remains ligand atom x protein residue. R0/R0b diagnostics now include
source-level candidate/coverage breakdown so low `pref_inter_pair_coverage` can
be traced to residue-center selection, atom-nearest selection, local context
coverage, or pair caps. The detailed R0 diagnostics now separate local-residue
/ local-ligand retention, raw branch reach, before-cap reach, and final
after-cap coverage.

2026-07-06 R0d/R0e follow-up: R0c/R0d diagnostics showed that candidate-pair
caps were no longer the main bottleneck; positive interaction pairs were mostly
lost earlier because their protein residues never entered `local_res_index`.
The local-flex selector now supports a checkpoint-compatible, label-free
atom-aware `local_res` rescue path. It uses current ligand atoms to find nearby
protein atoms, maps those atoms back to residues, and unions those rescued
residues with active residues and residue-center context before local ligand,
protein-atom, active-chi, and interaction candidate construction. New
configuration switches are default-off:
`flex_atom_rescue_enable`, `flex_local_res_source_cap_enable`, and companion
top-k/radius/quota controls. New `pref_*` diagnostics report rescue counts,
source-cap hits, rescue distance summaries, and local-residue positive coverage
split into center-only / rescue-only / active-only / center-plus-rescue. This
changes selection, masking, and monitoring only; it adds no model parameters,
does not change cache schema, and keeps existing generator checkpoints loadable.

2026-07-07 broad-interface follow-up: the project now has a larger
checkpoint-compatible local interface path for refinement:
`configs/train_coflowdock_broad_interface_crop.yaml`. This overlay does not add
new model parameters or change cache tensors. It replaces the overly narrow
current-pose local crop with a label-free ligand-atom to protein-atom broad
interface crop, then maps protein atoms back to residues before selecting local
protein atoms, active chi, and ligand-residue candidate pairs. The intent is to
give the strict decoder enough atom-resolution interface context for
ligand-pocket co-adaptation while retaining whole-protein coarse context through
Static Trunk, Dynamic Backbone, all-residue proposals, and low-rank/domain-like
protein motion. New `pref_broad_*` diagnostics report broad residue, atom, and
candidate-pair raw/final counts, cap hits, and residue-distance summaries.
The same overlay can enable shell-aware receptor loss weights: interface,
near, outer, and far protein residues get different fullres/chi weights so
pocket residues are trained strongly, neighboring residues weakly, and distant
protein motion remains coarse/regularized instead of being forced as dense
atom-level refinement. In broad mode, shell distance and chi/flex caps use the
ligand-atom to protein-atom residue minimum distance rather than residue-center
distance, which is important for long side-chain contacts. Low-rank/domain-like
losses have separate, less local shell weights so correlated receptor motion
does not collapse into a pocket-only mean-motion objective.
