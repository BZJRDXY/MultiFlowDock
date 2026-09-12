# 00 Project Navigation And Current State

Last updated: 2026-09-12

The production fixed16 endpoint audit completed 16/16 with no failures.  The
stored same-seed optimized witness was legal, identifiable, parity-clean and
no worse on all 16 rows; canonical mean endpoint RMSD improved .7746 -> .5354
A and 9/16 rows improved by at least .05 A.  This closes the target-selection
decision, not Dynamic generalization or the theoretical reachable floor.

The training path now implements an explicit
`best_legal_reachable_v1` ligand endpoint policy.  Collate exposes the existing
PT witness without changing the measured target field.  State construction
replays A and B through the current Torch decoder, checks stored-coordinate
parity, legality and identifiable rigid fits, selects B only when it is more
than 1e-4 A better, and otherwise retains A.  The chosen torsion conformer is
then used for the same Kabsch path that derives rotation and translation, so
all three ligand teachers share one endpoint.  The legacy measured policy
remains the default for old commands and missing checkpoint metadata; new
training must opt in explicitly.  No PT rebuild or model/state-dict migration
is required. Audit and training now share `select_ligand_endpoint_candidate`;
ties retain A in both, and audit summaries use that actual choice. Invalid,
worse or parity-broken B falls back to A; structurally missing B in a cache
fails explicitly under the new policy. `check_dynamic_v2_contract.py` accepts
the same target-policy flag for every state construction and reports the
chosen ligand endpoint replay error. Training selection metrics describe
rank0's sampled local batches, not whole-dataset/DDP population proportions.
Local verification: 193 passed / one external-backend skip, using
`pytest -q tests/dynamic_v2 tests/data_v2/test_loader_contract.py tests/data_v2/test_pt_geometry_semantics.py tests/data_v2/test_pt_v2_schema_v5.py`.
The next gate is one real-PT CUDA update/integration smoke with the new policy,
then the planned 512-train / 128-independent-validation expansion with a fresh
optimizer and new run directory.

Historical endpoint-audit implementation notes (superseded by the completed
fixed16 audit and target-policy implementation above): nonfinite result rows are recorded as
sample failures before aggregation, allowing later samples and final reports
to complete. Raw B improvement and eligible B improvement are counted
separately. Chosen-candidate RMSD uses the better eligible A/B value, retains A
when B is ineligible, and explicitly counts unresolved rows. Focused endpoint
audit tests: 8 passed. Server fixed16 execution remains pending.

Before any population expansion, one bounded endpoint-target audit is now
implemented and locally tested. It compares the current measured
holo-minus-seed ligand torsion target with PT V2's already stored bounded
optimized reachability witness on the same fixed16 rows. Both candidates are
replayed through the current Dynamic Torch torsion decoder and rigid endpoint
fit; the optimized replay must also reproduce the stored reachable projection.
The audit reports canonical and stereo-aware reachability/Kabsch RMSD,
optimizer provenance, invalid actions and tail cases. Optimized eligibility
requires finite geometry, chirality and bond invariance, identifiable rigid
rotation, coordinate parity and no-worse RMSD. Execution status and target
decision are separate fields. It is read-only and does not change PT V2,
FM targets, model, loss, checkpoint or the selected 20-step inference protocol.
Local Dynamic verification is 102 PASS / one external-backend skip. The next
action is this single server audit; its result decides whether target plumbing
needs a separately authorized change or measured targets remain frozen for
population expansion.

The deterministic fixed16 x K=10 sampling-coverage evaluation completed at
both 20 and 30 integration steps with 160/160 candidates and zero failures per
setting. At 20 steps, measured-holo symmetry-aware ligand RMSD was below 2 A
for 45/160 individual candidates; Candidate-0 reached 3/16 and oracle
best-of-10 reached 11/16. All 16 complexes had an oracle candidate below 5 A.
Only 2/16 complexes already had an initial candidate below 2 A, so 9 of the 11
final oracle successes represent threshold crossings created by the learned
rollout rather than an initially successful random pose. On the ligand-oracle
candidate, mean protein holo RMSD was .928 A, mean frame-backbone RMSD .670 A,
mean chi error .229 rad, and peptide-length deviation remained negligible.

Thirty steps did not improve coverage: oracle success stayed 11/16, its mean
RMSD changed 1.659 -> 1.672 A, 119/160 matched candidates were slightly worse,
and protein metrics also drifted slightly. Therefore 20 steps is the selected
bounded protocol; integration resolution is not the current fixed16 bottleneck.
This is a true-pocket, memorized-subset sampling upper bound. The 11/16 oracle
number uses holo labels and is neither blind docking nor deployable Top-1.
Population expansion remains the next training action after the bounded
endpoint-target audit; confidence/ranking remains a later requirement.

The fixed-subset evaluator now supports deterministic multi-candidate coverage
with `--samples-per-complex`. Candidate zero preserves the previous seed;
additional candidates draw independent pocket-local translations and Haar
rotations from the existing inference initializer. PT seed chemistry/internal
geometry and apo protein start remain unchanged. The same candidate seeds can
therefore be compared across 20/30-step runs. When rotation semantics is
enabled, evaluation also reports measured-holo symmetry-aware ligand RMSD in
the fixed protein frame, plus Candidate-0, all-candidate and oracle best-of-K
<2 A/<5 A coverage. Oracle selection is evaluation-only and is not confidence
Top-1. Local Dynamic verification is 102 PASS / one external-backend skip.
The completed result and its interpretation are recorded above.

The completed fixed16 rotation-semantics audit (`20260911_170423`) evaluated
16/16 with zero failures. Teacher endpoint reconstruction error was at most
3.48e-7 rad and the actual left-integrator matrix error was zero. Rigid
symmetry reduced mean endpoint rotation error from 2.120 to 1.957 rad, driven
mainly by 188L, so symmetry explains a minority of the aggregate residual.

The first server rotation-semantics audit (`20260911_164828`) failed all 16
rows before producing audit results: the evaluator incorrectly compared the
AIDocking artifact-order UID with the PT canonical-order UID. This is an
evaluator binding error, not evidence of corrupt PT. The comparison now uses
the existing `aidocking_ligand_artifact_atom_order_uid`; canonical order is
checked after canonicalization. Source validation now precedes GPU forwards.
The focused evaluator suite passes 19 tests, including a real SDF with distinct
source/canonical UIDs and rejection of incorrect UIDs in either space.
The corrected rerun supersedes this failed attempt.

## 2026-09-11 Dynamic V3 fixed16 result and rotation-semantics closeout

The V3 angular-readout run completed 2,400 optimizer updates on the first 16
APObind PT V2 rows (300 uses per row, effective global batch two).  Its matched
fixed-q0 16-step evaluation completed 16/16.  Relative to the exact-apo start,
mean ligand rotation improved 2.449 -> 2.121 rad on 12/16 rows and protein chi
improved .393 -> .229 rad on 15/16 rows.  Ligand translation, ligand torsion,
and protein frame also improved, but final measured-holo ligand RMSD remained
3.824 A and only 1/16 rows was below 2 A.  This is bounded memorization and
closed-loop evidence, not full-data capability or generalization.

The remaining rotation question is now a read-only semantics closeout.  The
existing fixed-subset evaluator has an opt-in `--rotation-semantics-audit`
mode that checks the implemented SO(3) teacher and left-composition integrator,
then compares fixed-order pose/rotation errors with chemically valid ligand
automorphisms loaded from the PT-bound AIDocking identity artifact.  Pose
symmetry is evaluated by atom relabelling in the fixed protein frame, without
post-hoc pose alignment.  Rotation symmetry uses only automorphisms that are
rigidly realizable by the endpoint internal conformer. Default evaluation, the
model, PT, targets, losses, training and checkpoints are unchanged. The
corrected server audit has completed; its result is recorded above and
supersedes this former next action.

## 2026-09-11 Dynamic V3 angular-readout implementation

The bounded revision is implemented under
`coflowdock-dynamic-v2-equiformerv3-pocket-joint-fm-sixdof-v3-angular-axis-readout`.
Only ligand rotation and protein chi changed.  The EquiformerV3 backbone, PT
V2, Static Trunk, six DOF definitions, FM targets/losses, source policy and V4
constrained integrator are unchanged.

Rotation now uses four independent centered SO(3)-covariant couplings plus an
explicitly unit-initialized bounded log-gain.  Protein chi keeps its canonical
internal context and adds separate 6 A current-state ligand/protein bond-axis
aggregates.  Local atoms use atom-level Equiformer representations; remote
atoms reuse input chemistry and their owning residue representation.  Each chi
excludes only its own distal rotating group.  No holo geometry or target-derived
action selection enters this path.

Historical geometric V2 checkpoints remain exactly evaluable.  V2 -> V3
training initialization is weights-only and fail-closed: only
`lig_rotation_head.*` and `prot_chi_head.*` are rebuilt; every other key and
shape must load exactly.  Local status is 85 Dynamic tests PASS and one
official-backend module skipped because the desktop lacks the pinned checkout.
This was `IMPLEMENTED / LOCAL_TESTED`, not learned recovery. The subsequently
completed fixed16 run used two GPUs, effective global batch two, 4,800 sample
exposures and 2,400 optimizer updates; its result is recorded above.

Teacher-ligand fixed32 oracle completed 32/32, zero failures (archive SHA256
`508cfb7d1df2729535d8bc9a743a1a9604a09f01f6aa191af12d23fab4610ecd`).
Protein chi still regressed .513667 -> .580559 rad (3/32 improved); physical
frame translation/rotation ended at 1.961716 A / .323502 rad. These aggregate
results are nearly unchanged from free rollout, but do not prove ligand-blind
outputs or identify a unique architectural cause.
Next: implemented `--ligand-sensitivity` in the existing evaluator. At free
rollout steps 0/4/8/12, four FP32 forwards hold protein and time fixed and compare
free, teacher, +.35 rad rotation and +2 A translation ligand states. It reports
actual backbone graph edge counts and local/remote protein prediction changes
and corrective-target errors. Reporting groups use reference protein atoms
within 8 A of endpoint ligand and remain fixed across interventions; they are
not forward inputs. No weights, PT, losses or integration rules changed.
Server execution of this new diagnostic remains pending.

The fresh Dynamic V2 geometric-readout fixed32 memorization probe completed
2,048 optimizer updates on physical GPUs 1/2/3 and saved the protected
denoiser-only checkpoint under
`outputs/ckpt/denoiser/dynamic_v2_geometric_apo_near_fixed32_gpu123_20260910_093204/`.
It used 32 fixed rows, effective global batch 3,
`startup_mixture_v1 + apo_near_v1`, all six FM terms, no Static context and a
scoped weights-only initialization from V4. This is trained fixed-subset
evidence, not full-data or generalization evidence.

The matched exact-apo, fixed-seed 16-step evaluation completed 32/32 with no
failures (`EVAL_RC=0`; evidence SHA256
`f5aa4579554387091ab991f16379ebeacfd6b9f1fda30ecd4146f1929c02791c`).
Ligand translation improved 9.371 -> 1.406 A for all 32 rows and ligand torsion
improved 1.168 -> .446 rad for 24/26 evaluable rows. Ligand rotation was nearly
flat overall (2.364 -> 2.373 rad; 17/32 improved), protein chi regressed
(.514 -> .580 rad; 3/32 improved), and median protein-frame improvements were
small despite large mean gains driven by 11 high-displacement rows. Final
measured-holo ligand RMSD was 5.628 A on average; 15/32 were below 5 A and none
below 2 A. Engineering/training completion is confirmed, but six-DOF
memorization and closed-loop refinement have not passed.

Current highest priority is one read-only attribution pass, not more training
or another architecture change. The evaluator now optionally records every
free-rollout step against the current-to-fixed-endpoint corrective velocity and
reports target-side stable-core alignment provenance. A separate structured
metrics audit reports loss/gradient/head-update/runtime health. These tools do
not change the model, loss, PT, checkpoint or rollout integrator.

The 2026-09-10 review repair adds per-step endpoint errors (including step 0
and the final step), separate raw/physical frame errors, and continuous-lift
versus periodic chi errors under `--trajectory-diagnostics`. Provenance now
calls the stored flag `preferred_stable_core_valid`, not alignment success.
Missing required loss/gradient/head-update evidence returns REVIEW_REQUIRED,
not HEALTHY_EXECUTION. Rank0-local metrics and DDP gradient scope are explicit.
The matched 32-row server trajectory diagnostic then completed with evidence
SHA256 `a73fb8b78b91b903ecb1b7fd16c85e0943ac42cfeb2fef70311b80724f23986a`.
It confirmed strong ligand translation/torsion gains, weak ligand rotation,
and chi improvement only through step 5 before regression. All 11 rows with
initial frame translation error >=5 A lacked the preferred stable-core
condition, so those gains cannot yet be claimed as biological domain motion.
These observations narrow hypotheses but do not uniquely establish causation.

The evaluator now also supports the explicit `teacher_path_oracle_v1` ligand
intervention. At each rollout time it rebuilds ligand state from the same fixed
q0 seed and target-derived FM path, then replaces ligand translation, rotation,
torsion and coordinates only; protein frame, chi, raw variables and coordinates
remain freely integrated. This is diagnostic code, not blind inference or a
trained capability. The default remains the unchanged `free` rollout.

The preceding real-PT official EquiformerV3 CUDA gate is now PASS. Evidence
archive `dynamic_v2_apo_near_endpoint_fix_20260910_092833_1003761_evidence.tar.gz`
has matching SHA256 `4d688b1bf0437f62a8af615969d4350473d99dd0ade9d9796805236f639e2324`.
It selected APObind row 15, instantiated the 73,201,368-parameter Dynamic,
completed FP32 inference and two BF16 optimizer updates, observed finite
nonzero gradients and changed tensors in the backbone plus all six heads, and
ended with `status=PASS` / `CHECK_RC=0`. Endpoint re-decode error was 0 A;
266 peptide C--N pairs remained 1.297--1.384 A. Peak allocated CUDA memory was
7.06 GB in the FP32 reference and 6.59 GB in the largest BF16 update. This is
an execution/update gate, not learned-refinement evidence.

Superseded CUDA smoke follow-up: the uploaded 230150 retry evidence confirmed
official-backend FP32 forward and two BF16 updates succeeded, but the check
then failed because it decoded the endpoint using chi velocity (chi1-chi0)
as chi1. The checker now uses endpoint_state.prot_chi; no model, PT, loss or
checkpoint change. Explicit sample-index now also limits the ordinary CUDA
scan. The corrected 092833 rerun above subsequently closed this smoke gate.

Latest review repair: `apo_near_v1` is now the default trainer protein source
policy. Exact sampled t=0 uses exact apo; positive t uses INPUT-only bounded
translation/rotation/chi noise near apo. Source and targets define the affine
translation, SO(3) geodesic and continuous chi-lift teachers. No source tensor
is given separately to the model. The original labelled chi endpoint is kept;
no second pi wrap or atom permutation is introduced. The V4 constrained decoder,
PT and Static remain unchanged. Source-policy metadata distinguishes this
training distribution from the historical exact-apo path.

Defaults: translation Gaussian std .25 A / norm cap .75 A; rotation local-frame
Gaussian std .10 rad / norm cap .30 rad; chi Gaussian std .20 rad / absolute cap
.60 rad. These are conservative initial settings, not experimentally optimal
values. `startup_mixture_v1` gives 25% exact-apo t=0 plus 75% nearby-source
positive-time training. This is an explicit boundary-plus-path curriculum, not
a claim of one unchanged fixed-source probability measure at every time.

Also repaired: chi hidden-width configuration, stale coordinate-aux test,
source-state/upstream validation and source provenance. Optional evaluator
diagnostics include raw-frame progress and chi-phase removal; optional
`--protein-source-policy apo_near_v1` tests non-exact-apo teacher states while
free rollout starts from exact apo. The later CUDA gate and fixed32 result above
supersede the pending-status wording from that implementation stage.

The evidence motivating this repair is the completed V4 fixed64 2,048-update
training and matched 64-sample/16-step evaluation.
Locally inspected evidence: dynamic_v2_frame_v4_fixed64_eval16_gpu123_20260909_194839_evidence.tar.gz;
64 evaluated, zero failures, matching V4 protocol, EVAL_RC=0. CPU offload was
not required for the completed expandable-allocator training run. This is
engineering completion, not full-DOF learned-refinement acceptance.

Source/metric audit: all six heads enter loss and integration. Protein frame
velocity MSE/zero at t=0 is .993 translation/.996 rotation, versus .022/.419 at
t=.5. Apo-start rollout does not improve mean frame DOF errors. Current frame
displacement/time makes a path-following shortcut plausible, not proven;
the model sees constrained physical frames, not exactly the raw t*endpoint.
Ligand rotation and protein chi are weak at t=0 (mean cosine .029/.054).
Chi remains near zero baseline across all measured times. Mean ligand holo
RMSD improves 10.27 to 8.53 A; full-data training is not yet justified.
The bounded startup/local-remote diagnosis has completed and was used to define
the implementation below. No PT rebuild is needed. Detailed evidence and
limitations are recorded in 04.

Implementation decision (2026-09-09, supersedes the diagnostic-only next
action above): the next Dynamic model is now implemented under architecture ID
`coflowdock-dynamic-v2-equiformerv3-pocket-joint-fm-sixdof-v2-geometric-readout`.
The evidence-supported repair changes the denoiser input/readouts and training
measure, not PT V2, Frozen Static, DOF semantics, targets, six loss weights or
the V4 constrained integrator:

```text
protein frame input:
  apo axes + constrained physical axes/displacement
  + independent raw axes/displacement             (11 l=1 channels)

frame translation/rotation:
  scalar-conditioned equivariant vector heads

ligand rotation:
  centered ligand coordinates + direct l=1 moment + cross moment

protein chi:
  chi order/symmetry/period + directed axis/group geometry
  + residue/local-or-remote group context

training time:
  25% t=0 + 25% t in (0,.05) + 50% t in (0,1)
```

V4 checkpoint reuse is deliberately weights-only and scoped. All unchanged
tensors must match; frame-input columns 0:7 are copied, columns 7:11 start at
zero, and ligand-rotation/frame-translation/frame-rotation/protein-chi heads
are rebuilt. This is not exact resume. Local verification is 60 PASS, one
official-backend integration skip, plus a substituted-backbone complete
forward/backward shape and head-gradient check. State is
`IMPLEMENTED / LOCAL_CONTRACT_TESTED`, not `TRAINED`. Immediate next action:
real PT/CUDA contract, then fresh fixed64 2,048-update diagnostic initialized
from the protected V4 checkpoint and matched fixed64 evaluation. No PT rebuild.

The existing fixed-subset evaluator now supports optional --startup-diagnostics:
per-time frame-displacement-channel zeroing (coordinates/graph unchanged) and
current-context local/remote chi1--chi4 statistics. It does not change model
weights, targets or training. Missing strata are reported as null with zero
count. Hook cleanup/state preservation and evaluation tests: 20 passed locally.
Next server action: existing V4 step2048 weights, first16 APObind rows, fixed q0,
t=0/.001/.01/.05/.1/.5, this optional diagnostic plus the existing 16-step
rollout. CUDA execution and actual checkpoint sensitivity remain pending.

Latest numerical follow-up: V4 server scan failed on 1a69 at float32 residual
2.32e-4 A. Captured sample reproduced locally; float64 converged. The geometric
solver now computes in float64 and returns original-dtype frames, preserving
network precision and PT. Real 1a69 five-timepoint replay passed; after casting
back to float32 max bond residual was 2.14e-5 A. Local suite: 53 passed, one
backend skip. Server first-32/CUDA validation is still pending; no full-data
convergence claim. This is numerical refinement of V4, not a new DOF contract.

Latest V4 correction: server first-32 scan passed 1a7c but failed 1abt (index
25). The captured 74-residue/78-connection sample contains a closed crosslink
cycle: at t=.75 its fixed-rotation closure vector is 9.178 A while the five
bond lengths sum to 7.358 A. Translation-only correction is mathematically
infeasible. Physical decoding now jointly corrects residue translations and
rotations using the same INPUT bond constraints, CG and backtracking. Angular
correction is scaled by apo residue atom radius; no new predicted DOFs/masks.
State semantics: independent-frame-se3-constrained-decode-v4.
Real 1abt passed five timepoints in float32/64; 1/2/4/8/16 teacher steps had
max float32 bond residual 8.86e-5 A and endpoint difference below 3.92e-5 A.
53 local tests passed, one external-backend skip. The old 1a7c evidence is no
longer present locally, so its V4 rerun remains part of the server scan.
Next: first-32 scan then two-update/four-step CUDA contract. No learned
refinement or complete protein stereochemistry acceptance is implied.

Latest server boundary: V3 real endpoint checks for 1a99/1avd completed with
max INPUT bond residuals 1.90e-5 / 6.31e-5 A, but the subsequent first-32 CPU
state scan failed before training: atoms 2701/2704, residual 0.455174 A.
The captured sample is 1a7c (379 valid residues). Local reproduction established
full-Newton overshoot in both float32/64: first-step max residual rose from
4.015 to 10.131 A. Armijo backtracking and a 256-iteration upper bound now
resolve this sample at t=0/.25/.5/.75/1 without changing the tolerance or masks.
1/2/4/8/16 teacher steps remain below 1e-4 A bond residual in float32.
Physical endpoint coordinates differ by roughly .01--.05 A between evaluation
paths, including float64; exact endpoint/step-count invariance is not claimed.
Local tests: 52 passed, one external-backend skip. Next: server first-32
scan, two-update CUDA contract and four-step model rollout. No long training
acceptance is implied by the local solver repair.

Latest Dynamic repair is now implemented locally. Real fixed64 evidence showed
that covalently protected frame-valid residues remained at apo while adjacent
independent residues moved, producing false reachable peptide lengths of about
27--42 A in 1a99/1avd; the corresponding raw holo bonds were normal. Dynamic
now keeps the existing independent `prot_res_frame_action_valid` head/loss mask,
derives protected `prot_res_frame_input_valid` residues as dependent current
frames from the nearest covalently connected independent frame, and projects
whole-residue translations against INPUT apo lengths for authoritative peptide
and other inter-residue bonds. The same INPUT-only construction is used by the
FM path and every integration step. Independent raw frames are accumulated
separately; corrected physical frames are derived and never fed back as raw
state. Heads predict the independent linear/fixed-axis path velocities. The
physical coordinate path is their constrained decode, not the head velocity
itself. For `exp(t omega)` the spatial angular velocity equals the fixed rotvec
derivative; the earlier generic distinction did not prove a rotation bug.
The coupled Newton/CG length solve checks residual convergence and reports
failure explicitly if its bounded budget is exhausted.
No target coordinate is read by the
inference correction. Model/state-dict shapes, PT and Static Trunk are unchanged.

The old target-corrected coordinate auxiliary is now disabled and nonzero use
fails explicitly until it has a constrained-rollout definition. The fixed-set
evaluator reports six-head prediction/target RMS, alignment/sign diagnostics,
apo/holo pocket-center decomposition and peptide/crosslink residuals; future
training metrics record per-head gradient and parameter-update norms. Local
verification: 50 Dynamic tests PASS, one official-Equiformer integration test
is skipped because the desktop lacks that external checkout. The broader
data_v2 collection was not runnable locally because this Python environment
lacks SciPy. Status is `IMPLEMENTED / LOCAL_SYNTHETIC_TESTED`; real PT CUDA
geometry checks and a fresh fixed64 retrain remain required. The old 2,048-step
checkpoint is shape-loadable only as a before-fix comparison, not an exact
resume or a trained model for the corrected vector field.

The first standalone Dynamic V2 fixed64 memorization run completed all 2,048
optimizer updates (128 repeated passes, four GPUs, fresh AdamW, no Static
context) and wrote the protected denoiser-only final checkpoint at step 2048.
The user-supplied evidence archive was locally hash-verified and contains the
exact run config plus 204 rank-0 metric rows.  All recorded values are finite;
the first-versus-last 512-step means show large ligand/protein translation-loss
reductions, while rotation, torsion and chi do not yet show decisive matched
improvement.  These shuffled, randomly noised rank-0 training observations do
not prove memorization or docking quality.  Status is therefore
`BOUNDED_TRAINING_COMPLETE / CLOSED_LOOP_QUALITY_PENDING`, not formal Dynamic
promotion.  `scripts/evaluate_dynamic_v2_fixed_subset.py` now performs the one
next decisive check: fixed per-sample q0, model-versus-zero six-DOF velocity
MSE, and target-blind 16-step model rollout against the reachable endpoint on
the same 64 rows.  No model, loss, PT schema or checkpoint shape changed.

Evaluator review fixed the nested-rollout improvement fraction (formerly all
null), added intermediate peptide/finite-state observations, and made measured
holo versus decoder-reachable errors explicit. Completion is now labelled
COMPLETED/INCOMPLETE, not a capability PASS. CPU tests cover the full entry with
substituted external PT/network dependencies, including partial sample failure
and a zero model, plus the real state/decoder/loss path: 39 tests PASS. The
official trained checkpoint and four-GPU evaluator have not run locally;
sync and run the existing fixed64 evaluation command on the server.

Latest Dynamic path repair: teacher_geometry_171951 proves valid-frame
intermediate peptide compression (row16 t=.5 min .0526 A), in addition to
missing-frame endpoint compression (.5854 A). A bounded residue-translation
distance projection now repairs missing endpoint context with supervised
frames fixed, and constructs the intermediate path against interpolated
apo/reachable-endpoint peptide lengths. The translation FM target is the
autograd JVP of that same path; coordinate auxiliary estimation corrects its
former constant-tangent endpoint assumption. All 24 local CPU state tests
PASS, including finite-difference velocity, equivariance and zero auxiliary
error for the perfect teacher. Real row15/16 residual/velocity checks remain
pending. This is a peptide-length repair, not full stereochemical closure;
128 projection iterations do not guarantee convergence on every structure.
PT and parameter shapes unchanged; restart training with fresh counters and
optimizer for this changed path, rather than claiming exact continuation.

Earlier Dynamic memory/frame evidence (170448): two targeted tests and both
real-sample updates PASS. BF16 checkpointed peak: row15 6.13 GiB, row16
33.52 GiB; CPU offload saves only about 0.28 GiB and slows updates about 22%,
so default offload remains disabled. Geometry is NOT yet closed: teacher
peptide maxima 2.057/6.025 A. Missing-frame context copied displacement
between different CA rotation pivots. State construction now transports
each neighbour's complete rigid transform to the receiving pivot before
blending. Valid targets/masks, parameters and PT payloads unchanged.
Implemented with rigid-motion regression tests; syntax/diff checks pass,
local torch was unavailable at that stage. Subsequent pivot repair confirmed
endpoint maxima 1.420/1.990 A but residual compression; no
claim of peptide closure for unequal endpoint transforms or intermediate t.

Local version-control baseline: Git initialized for the desktop project on
2026-09-04, branch `main`; source/config/docs/tests are tracked, large runtime
assets remain external. Private GitHub remote `BZJRDXY/MultiFlowDock` is connected
as `origin` at the owner's request. No server checkout or pending PT execution
is changed/validated by this operation. Usage and storage boundaries are owned by `05`.

## Current highest priority: implement the new pocket-conditioned Dynamic FM

2026-09-07 user-reported final server output closes the selected full PT V2
publication and acceptance:

| Durable dataset root | Published and verified | Scientific audit |
|---|---:|---|
| `datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902/pt_v2` | 10,339 / 10,339 | PASS |
| `datasets/cache/CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902/pt_v2` | 24,486 / 24,486 | PASS |

All 34,825 rows passed the fused training-view, INPUT_ONLY, strict-collate and
scientific acceptance path. The reported `input_only_target_open_count` is zero
for both roots (strict-collate batches 2,585 and 6,122 respectively), both root
manifests exist, no build process remains, and the GPUs were idle. This evidence
was read from the server command output supplied by the user; the desktop did
not independently mount and reopen the two roots. Do not rerun the full build,
mixed smoke or full audit absent a concrete semantic/data defect.

Population accounting is not yet closed: the earlier frozen-candidate total is
34,881, while these two accepted roots sum to 34,825 (delta 56). This is not a
loader/scientific-audit failure and does not authorize a rebuild. Before formal
Dynamic long training, compare the two durable `production_manifest.jsonl`
files and their exclusion/provenance records against the earlier selection to
identify the 56 rows and their explicit reasons. Until then, describe 34,825 as
the accepted PT population, not as a reconciled copy of the 34,881 plan.

The active milestone is now the new Dynamic denoiser. The target is one
70--80M-parameter EquiformerV3-based, SE(3)-equivariant, pocket-local joint Flow
Matching architecture with global all-residue response. Its unique physical
state has six DOF families: ligand translation, rotation and canonical torsion;
protein action-valid residue-frame translation, rotation and one deduplicated
canonical chi list. It does not search the whole protein for a pocket, does not
add a second local/global action system, and does not delegate covalent geometry
to later RL. Initial training uses an externally supplied pocket and no Trunk;
the frozen Static E2 is later optional invariant conditioning, while standalone
operation remains supported. AF3/Boltz-2 inform hierarchical atom/token
conditioning, but their Cartesian/noise initialization does not replace this
project's fixed-seed+apo FM path or EquiformerV3 backbone.

Status: `IMPLEMENTED / LOCAL_SYNTHETIC_TESTED / REAL_PT_CUDA_TWO_UPDATE_PASS`;
not yet `TRAINED` or `CLOSED_LOOP_USED`. The new code is isolated in `multiflowdock/dynamic_v2/`
and does not reuse the historical Dynamic checkpoint/state dict. It adapts the
pinned official Atomic Architects EquiformerV3 commit
`a7300c58df683dc99cb48027d5bfd4c887486c48`, fail-closes rather than falling
back to TP-lite, and instantiates at 72,875,618 parameters for representative
PT feature widths. The path contains one q0/q1/qt builder, one coordinate
decoder/integrator, target-only true-pocket curriculum construction, all-
residue plus local-atom/derived-anchor message passing, six independent heads,
an optional canonical Static context, and denoiser-only checkpoint ownership.
The follow-up audit fixed zero-angle autograd, differentiable torsion replay,
zero-length/duplicate edges, topology-edge envelope suppression, current-pose
local atom selection, missing global frame orientation inputs, DDP unused
adapters, sample-normalized FM loss and the previously omitted reachable-
endpoint coordinate auxiliary (weight 0.1, t >= 0.5). Local official-backend
tests now report 21/21 PASS, including CPU/gloo world-size-one two-update DDP,
CPU bf16 backward, six-head updates, coordinate-auxiliary gradients and
1/2/4/8/16-step analytic-teacher replay. Numerical rigid-transform tests do not
prove exact equivariance at arbitrary precision or trained rollout quality.
The 2026-09-07 standalone real-PT CUDA gate passed on APObind loader row 15,
selected as the lowest graph-pressure six-DOF-complete row among the first 64.
It used the pinned backend, PyTorch 2.5.1+cu121, isolated PyG 2.6.1 and A100
bf16. The graph had 684 nodes and 28,461 edges. An FP32 reference and two bf16
AdamW updates completed; every head and the backbone had finite nonzero
gradients and changed parameters. This is execution/update evidence, not a
trained-model quality result. The phase-attributed rerun measured the FP32
reference at 7.06 GB and the two bf16 updates at 77.57/78.17 GB allocated. The
5.836 A peptide endpoint was one of four target-missing boundaries: raw holo
C--N was unavailable on one side, one residue stayed at apo while its supervised
neighbour moved 7.46 A, and chi did not contribute. All 262 raw-holo-valid
peptide pairs remained <=1.365 A. A checkpoint-compatible patch now uses
peptide-path interpolation only for the unsupervised q_t context; its loss mask
stays false. Pinned official per-block activation checkpointing is enabled by
default, and the trainer exposes optional pinned-CPU activation offload plus
bounded spawn prefetch. Model parameters, graph, losses and PT schema stay
unchanged. The repaired low/high-graph CUDA gate remains to be run before
fixed-set overfit. CUDA/NCCL multi-rank and learned rollout remain unverified.

Implementation remains incomplete relative to the full design: optional Static
features currently pool into nodes rather than implementing the specified
edge-wise pair conditioning; learned free-rollout peptide/angle trajectory
diagnostics remain to be exercised/finished before long training. The initial
standalone path does not consume Static. A broad PT semantic regression was
attempted locally but could not import RDKit; targeted chi-coordinate tests
passed. PT payload/schema and the trained Static checkpoint are unchanged.
The desktop detailed design has been revised against the external audit and
current code: a single reachable endpoint for coordinate supervision, explicit
protein chi sign conversion, continuous physical angle representatives, total
Dynamic parameter accounting, and analytic replay before a small learning
closed loop. The external audit did not read the design text, so its already
addressed implementation reminders are not recorded as newly discovered PT
defects. Detailed semantics are owned by `08` and the requested desktop design.
2026-09-07 second external-audit repair: singleton-anchor global edges now
redirect to their owner residue before zero-edge filtering; chi group pooling
uses V3-updated local atom scalars, retaining raw projections only for remote
atoms. Parameter keys/shapes, PT and Frozen Trunk remain unchanged. New
regressions cover singleton communication, contextual chi gradients, nonzero
frame-rotation covariance, independent analytic torsion coordinates and explicit
diagnostic time. Missing upstream parent packages now cleanly skip model tests.
This repair has syntax verification only locally: the current cleaned Python
environment lacks torch/upstream, so pytest reports two skipped modules, NOT a
fresh numerical PASS. Earlier 21-test results apply to the preceding revision.
The real-data checker scans a bounded prefix, selects the lowest graph-pressure
single sample with all six effective DOF families, reports exact node/edge
counts before the backbone, fixes t=0.75, and runs an FP32 reference followed
by two CUDA bf16 AdamW updates,
and requires nonzero finite gradient and actual changes in all six heads plus
backbone. It saves no checkpoint and does not modify PT. The official backend
may be either a Git checkout or the SHA256-verified GitHub commit archive used
on the Git-less server. The archive must carry `PINNED_UPSTREAM_COMMIT.txt`;
both paths enforce the same pinned commit and reject an unversioned tree.
It also reports topology-defined peptide C--N lengths at apo, teacher endpoint
and four model-driven steps, explicitly as an untrained diagnostic without a
new geometric admission threshold. Independent real-PT torsion parity and
learned-rollout angle/quality evaluation remain subsequent measurements.

Immediate engineering action: attribute the row-15 teacher-endpoint peptide
outlier against raw holo/frame/chi targets and separate FP32-reference from
bf16-training peak memory. Then run the fixed small-set overfit/free-rollout
gate before any long training. In
parallel with preparation (not PT recomputation), perform the
single read-only 56-row manifest reconciliation above. Frozen Trunk weights,
accepted PT roots, RL and terminal scorers remain unchanged.

## Historical PT recovery and publication record

2026-09-06 scoped recovery repair: canonical identity stereo diagnostics now
operate on a copy. Optional Gasteiger NaN/unsupported values use the established
legacy energy_sidecar zero-input convention, with a warning plus an explicit
per-atom validity mask/source in the chemistry artifact. These zeros are NOT
measured charges or physical energy targets. Supported finite charges and the
seed/target/model contracts are unchanged. Local RDKit 2025.09.3 checks pass on
all 8 archived identity cases and all 10 archived charge cases; 7 focused tests
pass. This does not yet prove full PT publication on server RDKit 2025.09.4.
The parallel launcher now lets the other independent dataset finish after one
dataset fails, while still returning failure overall. It does not publish an
incomplete root or silently remove samples. Existing successful PTs are retained.
19 metal-containing seed/bond failures remain unresolved: do not describe all
37 as repaired or authorize full training yet. In particular the current seed
loader/Static adapter requires finite energy; accepting an unrefined seed there
requires a consistent consumer change, not a builder-only bypass. Next: server
recovery of the existing roots to confirm repaired cases and remaining failures;
no all-data ESM rebuild, no changes to Trunk, protein DOF, or Dynamic.

2026-09-06 full-build failure investigation (latest): server APObind processed
10,358 rows, saved 10,321, failed 37; Apo2Mol was interrupted by the launcher
with 23,911 saved sample directories, without a final build report. Neither
root is published/accepted. Preserve both roots; completed != successful.
Uploaded failure-source archive confirms 19 seed/bond failures contain metals,
10 nonfinite-charge cases contain As/Se, and 8 identity failures are ordinary
ligands. On local RDKit 2025.09.3 all 10 charge failures reproduce, and all 8
identity cases reproduce a mutation in canonical_heavy_identity: its stereo
diagnostic modified the returned molecule after hashing it. One-line copy fix
now passes repeated identity, SMILES and ordered-graph checks on all 8 real
inputs. Server uses 2025.09.4; full builder retry is not yet executed. This does
not establish that existing full PT artifacts are all validated: assess reuse
against the corrected producer before resuming. No selection was changed.
At that investigation point: resolve the 29 unsupported-chemistry cases explicitly, then recover the
two existing roots with verified reuse; do not restart all ESM work blindly.

2026-09-04 16:44 server attempt stopped before full publication at APObind
parallel equivalence. Both APObind builds published/verified 8/8, zero failures.
Uploaded target-graph evidence (archive SHA256
`2d39a706e269346fc20c45a1de752c3a0e0a973f692cb83ba8451b837ad56199`)
confirms all 40 tensor-storage byte streams and all non-timing payload fields
match. Each sample's other nine artifact hashes also match. The only differences
are the three reachability symmetry `elapsed_ms` diagnostics. The raw-manifest
equality gate was incorrect for wall-clock-bearing payloads, not a PT label bug.
The comparison-only repair is implemented: independently verify raw hashes,
canonicalize only those three timing values, preserve every other comparison,
and seal raw plus normalized evidence under a new execution contract. No PT
producer/schema/protocol/selection/checkpoint changes. Six local plumbing tests
and two supervisor tests PASS; one real-Torch serialization test is server-only
and mandatory in the launcher. Next: sync and rerun the same full launcher.
APObind's repaired gate and Apo2Mol's unfinished gate remain SERVER_PENDING;
neither full production nor equivalence PASS is being claimed from local tests.

2026-09-04 execution-only acceleration is **IMPLEMENTED; SERVER_PARALLEL_GATE_PENDING**.
`scripts/run_pt_v2_full_parallel.py` runs both frozen roots concurrently on
GPUs 0,1 / 2,3, default two persistent sample/ESM workers per GPU (eight total).
CUDA workers use spawn and the existing bounded supervisor; each root retains
one locked, ordered manifest publisher. Combined strict/collate/scientific
acceptance uses 12 workers per root, with one training-view and one INPUT_ONLY
load per sample instead of four total loads. Interrupted unpublished roots can
reuse sealed parallel-equivalence evidence only with identical data, code,
runtime and worker bindings; old-format evidence is not silently trusted.
Full payloads, launch logs,
code hashes and audit evidence remain in each durable datasets/cache root.
The disposable outputs gate is embedded by value/hash in durable evidence.
Schema, targets, seed/ESM protocols, selection and Trunk are unchanged.

Local changed-file compilation and standalone spawn persistence/recycle/error/
crash/timeout/initializer tests PASS. This turn's available Python lacks Torch
and pytest; the earlier semantic regression numbers below are NOT a regression
run of this new parallel code. The launcher requires builder/locking/publication
and schema contracts on the server, then eight identical samples per root
through serial and parallel build + strict verify. Only equal comparison views
(excluding exactly three target-only wall-clock diagnostics, with original
artifact hashes independently verified) allow that root's full build.
Wall time and the fastest worker density remain unmeasured, not guaranteed.
Deduplication call-count/isolation/collate/order/hash/reuse plumbing tests PASS
locally with mocked scientific dependencies; real Torch imports/geometry and
the CUDA execution gate remain server checks. No additional scientific design,
PT field/seed/target/selection change or cache rebuild is introduced.
The exact command and recovery limits are in `06`.

2026-09-02 follow-up to the FM/RL data-readiness audits: the owner authorized
three bounded producer/validator corrections, now **IMPLEMENTED / LOCAL_TESTED**:

- PT V2 protein covalent connectivity comes from shared standard residue
  templates, sequence/TER-aware peptide bonds, explicit retained-atom PDB links
  and CYS-specific disulfides. Generic RDKit proximity edges cannot create
  spurious crosslinks and disable frame/chi actions. Original atom order and
  coordinates are preserved; the legacy PT V1 builder behavior is unchanged.
- ARG canonical chi4 has period 2*pi, not pi. Its pi endpoint motion is retained
  and coordinate replay is tested. ASP2/GLU3/PHE2/TYR2 remain pi-periodic.
- Ligand torsion target validity is the intersection of INPUT action support,
  seed geometry validity and target geometry validity. Invalid angles have an
  explicit zero loss mask, not all-ones validity. Raw measured holo-minus-seed
  angles and optimized reachable projection remain distinct target assets.

Protein INPUT/endpoint and ligand torsion TARGET protocol IDs have changed;
sample/root build UIDs bind them. The strict loader and positive-reuse verifier
reject old-semantic PT as current. Outer manifest-5 format, frozen selection,
AIDocking, seed/ESM, Trunk/model/checkpoint/optimizer and RL design are unchanged.
No source dataset, previous PT root, evidence or checkpoint was overwritten.

Verification and exact protocols/command are owned by `06`. Final local
data_v2 regression: **203 passed, 3 skipped**; compile PASS. The corrected
standalone schema contract passes locally, including real small-Trunk
forward/loss/backward without an optimizer update. On 2026-09-04 the user supplied
server output with COMPILE_PASS and all nine schema checks PASS, ending in
PT_SEMANTIC_REPAIR_CONTRACT_PASS. The uploaded contract log was subsequently
read locally (SHA256 `e7f3a2768710827fa4c267ecbb954c423d87b0c5c86cc9de1130cda265db3b9d`).

The bounded server real-data gate is also complete. Evidence archive
`pt_v2_semantic_real16_20260904_094551_309926_evidence.tar.gz` has verified
SHA256 `66bbac4303907d68d31f49f690ff48f3c8fa3d914e96a29d976eefd9a6aea2b1`;
its two internal scientific hash trees and the seven recorded source-code
hashes match. APObind and Apo2Mol each built, strictly loaded and scientifically
replayed 8/8 samples with zero contract failures. The new ligand torsion,
protein endpoint and protein geometry protocol IDs are bound in both roots.
Protein chi coordinate replay error is <=4.13e-7 rad; frame+chi improves
side-chain replay over frame-only. Three known ligand reachability tails remain
diagnostics, not builder failures. This establishes **SERVER_REAL16_PASS** for
the normal real-sample path and authorizes the frozen selected full build.

Coverage caveat: the 16 rows were historical cases plus lexicographic rows,
not a feature-targeted sample proving that a real ARG-chi4 endpoint, explicit
crosslink/disulfide and geometrically invalid ligand torsion each occurred in
the subset. Those semantics are directly covered by executable contracts and
will be quantified by the full-root audit; do not claim real16 category-specific
prevalence. Do not rerun real16 merely to improve wording. Do not promise that
34,881 candidates are already published PT: next use the existing root-bound
production manifests for the two full builds, strict verification and full
scientific audit. Existing payload roots are immutable and must not be silently
overwritten.

The current server resource profile is recorded canonically in `05`. The
2026-09-04 measurement establishes a 48-core cgroup CPU quota, 480 GiB memory
limit, four visible A100-SXM4-80GB GPUs and 1.4 TB free on the local XFS/NVMe
dataset mount. All GPUs were idle and both formal PT roots were `NOT_STARTED`
at that snapshot. The shell CWD was a trashed historical project directory;
formal runs must explicitly enter
`/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock`. Resource
occupancy and free space remain runtime facts and must be rechecked before a
long operation.

## Preserved milestone: production selection and previous-protocol mixed gate

The 2026-09-02 server terminal output supplied by the user now reports the
production freeze completed: APObind 10,358 admitted / 156 excluded; Apo2Mol
24,523 admitted / 67 excluded. Both root-bound verifiers report PASS and both
`sha256sum -c production_manifest.sha256` checks print OK. Global closure is
34,881 admitted + 223 excluded = 35,104, with 219 profile blockers + 4 unsupported
seed chemistries, not a second subtraction of 219. The transcript was inspected
locally; the actual server manifest/provenance files have not been independently
read in this workspace. Exact reported roots/hashes are recorded in `06`.
Do not rerun freeze or overwrite those roots. After the corrective gate above,
build the two selected full PT payloads, strictly verify them, then run the full scientific audit. Full PT
publication/promotion has not yet been demonstrated by this selection-only run.

Storage boundary: `/outputs` is disposable except for `outputs/ckpt`. The two
production manifests, their exclusion/provenance ledgers, the full PT payloads,
and the subsequent full-data scientific evidence must be created and retained
inside their respective formal roots under `/datasets/cache`; no formal build
may depend on a manifest or evidence path below `/outputs`.

Evidence `pt_v2_scientific_continue_20260902_165850_308581_evidence.tar.gz`
SHA256 `7ae5f0c95d8a702305dc9973a0ea8fdfeeee331afb0cf6d3970b1bb201f27b6e`
and both scientific output hash trees were checked locally. Corrected scientific
audit v3 now passes **64/64** (APObind 41 + Apo2Mol 23). Atom order/masks pass;
measured chi coordinate error is <=4.14e-7 rad. Mean sidechain RMSD decreases
from frame-only to frame+chi: APObind 1.1896 -> 0.5229 A, Apo2Mol 1.1285 ->
0.4407 A. This validates label/replay consistency, not new Dynamic trajectories.
Ligand optimized reachability has two >2 A tails (1a4h 2.6487, 1a7x 3.2033 A);
record as diagnostics, not automatic exclusions or a new conformer project.

The run then stopped at `FROZEN_TRUNK_GRAD_EMPTY:...:10gs`. Source inspection
and local reproduction identify a compatibility bug: legacy Static loss
endpoint selection accepts only V1 provenance, so valid V2 targets become
invalid supervision and produce zero placeholders. The V2 compatibility view
now carries an explicit V2 loss-only marker; selectors require canonical target
identity/order, TARGET-only gauge, exact shapes, validity and finite positions.
INPUT-only views do not carry the marker, and no V1 schema is forged. Invalid
V2 provenance cannot fall back to V1. Forward inputs/model/weights/loss formulas,
persisted PT/schema/seed/ESM and negative-control policy are unchanged.

Local verification: real protein producer -> adapter -> packed collator ->
small actual Trunk -> finite loss/nonzero backward PASS; data_v2 187 passed,
2 Windows platform skips. Server evidence
`pt_v2_scientific_continue_20260902_182427_308649_evidence.tar.gz`, SHA256
`fcf01381a5faff4fa77a66b94ec9118585453356b2325aab75dc2a026cd71871`,
now closes the real checkpoint/CUDA compatibility check: 64/64 native PT V2
samples pass forward/loss/backward, canonical seed consumption, finite nonzero
loss/gradient and nonempty Sparse/Z_lr; no optimizer step was performed.
All 64 endpoints report the native V2 ligand/residue sources. Archive,
scientific output trees, root manifests and frozen checkpoint identities were
verified. Mixed PT V2 engineering/scientific gate was therefore **PASS under its recorded protocols**.

This mixed gate authorized the now-completed root-bound production selection
from the V7 34,885-row positive pool. It does not authorize an unbounded
all-sample build, rebuilding AIDocking, including the 219 proven profile
blockers/four unsupported seed chemistries, or claiming new Dynamic closed-loop
use. Now publish the two selected formal PT roots under `datasets/cache`, then run the
full read-only scientific audit. Do not rerun positive64, negative64 or the
mixed scientific/Trunk gate unless its roots, code contract or checkpoint
changes.

The bounded freezer is now implemented as
`tools/freeze_pt_v2_production_manifests.py`, backed by
`multiflowdock/data_v2/pt_production_selection.py`. It verifies the complete V7
semantic hash tree, binds both current AIDocking root manifests and every
`raw_sample_id + sample_uid`, writes the admitted manifest plus complete
exclusion/provenance ledger transactionally, and requires the frozen global
closure `35,104 = 34,881 admitted + 219 lightweight blockers + 4 unsupported
seed chemistries`. Formal PT-only production publication is constrained to one
direct child per dataset under `/datasets/cache` and must consume that root's
exact frozen manifest. Local lightweight verification is 9/9 PASS; the server
freeze result is reported above. No model, optimizer, seed or schema change was
made while recording this milestone.

## 2026-09-01 active Static state: E2 frozen and downstream-ready

Run
`static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305`
completed epochs 0/1/2 with 7,791/7,791 optimizer steps each (23,373 total).
It used the exact E9 Trunk component as a same-architecture weights-only
source, fresh optimizer/scaler/counters, the 247,105-parameter Workspace8
Head, `recall_safety_v1`, `tau_low=-1`, cap 2048 and Sparse target weight 0.05.
Dynamic/denoiser remained off. Runtime ended `status=finished`, wrapper rc=0,
with no OOM, traceback, nonfinite/catastrophic skip or AMP overflow. Maximum
observed allocation/reservation was about 63.9/65.0 GiB on 80-GiB A100s;
gradient clipping remained active on every step and the largest observed
preclip norm was about 716.3, without instability.

Epoch-pooled Global/PF/Sparse distance losses changed
3.4658->3.4607, 2.6471->2.6358 and 2.6704->2.6426. Workspace pair recall
changed 89.89%->90.01%, precision 30.20%->30.30%, 7-8 A shell recall
85.21%->85.34%, logit gap 4.088->4.161, and >=10 A pollution
48.54%->48.40%. Residue recall and ligand-atom coverage remained 100%; mean
selected pairs slightly decreased 1114.2->1112.9.

The subsequent matched fixed512 replay used the exact historical manifest
(`sha256=8e2cfdc00b33e8ea12bbdac51998c85726ed77e138a2e9a5b11181d86503a76e`),
the unchanged calibration/evaluation split and fixed `tau_low=-1`, cap 2048.
On 254 valid held-out rows, E2 reached 94.53% Broad U8 residue recall, 96.46%
Broad U8 pair ceiling, 87.40% Sparse-given-Broad pair recall and 84.30%
end-to-end pair recall. Shell pair recalls were 91.15%, 88.29%, 84.08% and
78.44% for <4.5, 4.5-6, 6-7 and 7-8 A. Apo2Mol/APObind/high-cost conditional
recalls were 93.91%/83.41%/78.11%; >=10 A pair pollution was 49.71%; overall
and high-cost cap-hit were 26.77% and 87.5%. These are small but consistent
improvements over E9, so further Static epochs are not authorized by default.

Freeze and deliver this Trunk-only authority:

```text
/home/dataset-local/data_local/wuzheyu/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt
sha256=50983c7412448d9a4f9141fbb4226b9eb3cf095f480e0b791e6b4e7d34cc2b5e
```

The server independently verified this archive hash. Current state is
`TRAINED / FIXED512_VALIDATED / FROZEN / DOWNSTREAM_READY`. The Trunk may
supply its Broad/workspace route, Static tensors and final Sparse context to a
new downstream Dynamic/denoiser. This does not establish `CLOSED_LOOP_USED`;
new Dynamic integration and blind closed-loop docking remain separate gates.

## 2026-08-31 historical Static gate: cap-2048 smoke passed

The ten-epoch Phase-II run rooted at
`static_trunk_v6c_phase2_sparse_formal_10epoch_4gpu0123_247k_from_E6_20260814_182936`
completed and produced a useful E9 Static checkpoint, but it did **not** execute
the configured `recall_safety_v1` selector. Runtime diagnostics recorded zero
residue/ligand safety anchors and zero core/boundary provenance throughout the
run. The executable cause was a trainer integration omission: the parsed
`static_workspace8_selector_protocol` and `static_workspace8_tau_low_logit`
were not forwarded into `SE3TorsionFieldConfig`, so the integrated trunk kept
the constructor defaults `threshold_v1` and `tau_low=-0.5`.

The maintained code now forwards both fields and validates the integrated
selector protocol, core/low thresholds and refined-edge cap before DDP and
optimizer creation. The regression contract reproduces the previous silent
default drift and requires it to fail closed. Model tensors, PT/cache schema,
targets and losses are unchanged; the E9 checkpoint remains shape-compatible
and is retained as a threshold-routing warm start, not as evidence that
recall-safety routing was trained or validated.

The fixed512 E9 replay has now executed successfully under the repaired
`recall_safety_v1`, `tau_low=-1.0`, cap-1024 path. Its recovered manifest is
bit-identical to the historical fixed512 authority. On the held-out 254 valid
rows, Broad retained 94.42% of U8 residues and 96.49% of U8 pairs. Recall-safety
then retained 100% of Broad-reachable residues but only 74.16% of
Broad-reachable pairs (71.55% end-to-end pair recall). APObind conditional pair
recall was 65.72%; the high-cost quartile was 54.54% with 100% cap-hit. Pair
>=10 A pollution was 41.83%. Therefore the executable routing repair is
validated, but the owner's pair-level high-recall Sparse admission objective is
not yet met.

The same-checkpoint, same-manifest 1024/1536/2048 cap sweep has completed.
Calibration selected cap 2048 without consulting held-out rows. On held-out,
conditional pair recall increased monotonically from 74.22% (1024) to 82.76%
(1536) and 86.96% (2048); end-to-end pair recall reached 83.89%. The 7-8 A
pair shell improved from 62.81% to 77.96%. Apo2Mol/APObind/high-cost
conditional recalls at cap 2048 were 93.36%/83.05%/77.44%. The accepted
recall-first cost is 49.81% >=10 A pair pollution and a worst-case 2048-edge
graph; high-cost remains cap-bound on 87.5% of rows.

The maintained config/launcher now admit cap 2048 and distinguish an E6
small-Head migration from an E9 same-architecture 247k-Head weights-only
routing/cap migration. No state-dict shape, loss, target, PT/cache or Dynamic
contract changed. The bounded cap-2048 Phase-II smoke from E9 completed all
200 optimizer updates over 800 samples. Runtime evidence confirmed
`recall_safety_v1`, `tau_low=-1`, cap 2048, 247,105 Head parameters, active
residue/ligand anchors plus core/boundary proposals, 100% ligand-atom coverage,
nonzero Sparse supervision ramping to 0.05, no emergency fallback, no
OOM/nonfinite/catastrophic skip, and successful run-local checkpoint writing.
Peak allocated memory was about 33.8 GiB on 80-GiB A100s. This closes the
engineering smoke gate but does not establish held-out improvement because the
smoke covered only 2.57% of the selected dataset. The single next action is one
complete natural-DataLoader adaptation epoch, again from the protected E9
component with a new outdir and fresh optimizer/scaler/counters. Do not resume
the smoke checkpoint. Dynamic/denoiser remain out of scope.

## 2026-08-14 active Static gate: formal 247k Phase-II smoke

The owner has promoted the matched C/D outcome into the formal Phase-II
contract: `capacity_upper_bound_v1` (247,105 parameters) replaces `small_v1`
as the Workspace8 readout, and the complete local Pairformer plus Workspace8
Head are jointly trainable.  Recall routing remains `recall_safety_v1` with
`tau_low=-1.0` and cap 1024; losses, data, Sparse warmup/ramp and Dynamic-off
semantics are unchanged.

The first formal ten-epoch launch under output root suffix `20260814_155440`
printed `head_parameter_n=13281`; it is a rejected configuration audit and must
not be resumed or deleted.  The corrected E6 migration is fail-closed: only
`static_trunk.workspace8_pair_head.*` may change shape, every other Static
tensor must load exactly, optimizer/scaler/counters start fresh, and the
launcher must prove `head_parameter_n=247105` before training.  Current next
action is one 300-optimizer-update engineering smoke, then audit; no formal
ten-epoch restart is authorized until that smoke passes.  Dynamic/denoiser
remain out of scope.

## 2026-08-13 historical Static gate: fixed64 C/D

This section is retained as the pre-promotion record; the active gate is the
2026-08-14 247k Phase-II smoke above.

The dropout-free fixed64 Workspace8 A/B has completed on the server. Both arms
ran 128 complete fixed-set passes (2,048 optimizer updates), ended normally,
completed their 64-row post-replay, and had zero OOM/NaN/Inf/catastrophe skip.
The actual argument sets differed only in output bookkeeping and
`w_static_workspace8_rank` (`A=0`, `B=1`). Exactly the six existing
`static_trunk.workspace8_pair_head.*` tensors changed in either arm; every
other Trunk tensor and all denoiser tensors remained untouched.

Neither arm passed the deliberately strict memorization gate. At threshold
zero and cap 1024, A (balanced BCE) reached 0.8954 conditional residue recall,
0.7413 conditional pair recall and 0.3145/0.5462 pair >=10/>=8 A pollution.
B (BCE+rank) raised conditional residue recall to 0.9554 but reduced pair
recall to 0.7202, raised pollution to 0.3863/0.6201, and increased cap-hit from
0.4063 to 0.7031. Threshold-free AP changed only from 0.6247 to 0.6334, while
score-only top-1024 U8 recall fell from 0.7792 to 0.7400 and the U8-vs->=10 A
logit gap fell from 5.1531 to 2.1920. The current hard-ranking loss is therefore
rejected: its residue-recall gain is bought by a wider, more polluted score
field and does not solve pair ranking.

The evidence supports three bounded conclusions: frozen `pf_z` contains useful
Workspace8 signal; simple BCE materially improves the current Head; and the
current 13,281-parameter readout plus current supervision did not memorize this
fixed64 set to the required pair-level gate within the frozen 2,048-update
budget. It does not yet distinguish
limited Head capacity from insufficient separability in frozen `pf_z`.
The frozen-`pf_z` diagnostic is running on server GPUs 0,1 as one 247,105-parameter
pointwise Head C (`160->512->256->128->1`) using the same source, exact A/B 64
rows, dropout-free frozen `pf_z`, BCE-only objective, seed and update budget.
The default 13,281-parameter Head remains unchanged. E6 loading is shape-safe
only for `static_trunk.workspace8_pair_head.*`; every other Trunk tensor must
load exactly and remain bitwise unchanged. C is a capacity upper-bound probe,
not a proposed production architecture. A matched D arm is implemented for
GPUs 2,3 with the same source, fixed64 rows, seed, large Head, BCE and 2,048
update budget; D additionally gives nonzero LR only to the complete local
Pairformer. A C failure is strong evidence against
the frozen-`pf_z` plus pointwise-MLP readout, but is not proof that `pf_z`
contains no useful information or that joint Pairformer adaptation cannot
help. At that point Phase-II Sparse training remained paused until C/D was
evaluated. Dynamic and the denoiser remained out of scope.

The launcher's first final audit failure was metadata-only: the compact
checkpoint cfg omitted `static_ligand_geometry_dropout`; the auditor treated
that missing field as `-1.0`. Runtime `args.json` proves all three configured
Static feature dropouts were zero. The metadata contract is now hardened:
future checkpoints persist the field, while the auditor uses immutable run
args only as a fail-closed fallback for this legacy omission and checks
agreement whenever both sources exist.

## 2026-08-12 superseded plan: fixed64 Workspace8 memorization A/B

The fixed512 Phase-II routing replay showed that Broad remains high-recall but
the frozen Workspace8 score only recovers about 73% of Broad-contained U8
pairs under the recall-safety proposal. Before Sparse training, the active
question is therefore narrower: can the current 13,281-parameter Workspace8
head memorize a deliberately small fixed set when the E6 Trunk is frozen and
the configured Static feature-dropout paths are disabled?

The maintained experiment is a matched fixed64 A/B, launched concurrently:

```text
A on physical GPUs 0,1: current head + existing balanced pair/residue BCE
B on physical GPUs 2,3: same head/data/init/budget + hard-positive/far-negative rank loss
```

Both arms use exactly the same 64 samples (32 from each cache root and eight
from every within-root cost quartile), the split E6 Trunk component, seed,
effective global batch and optimizer-update budget. Stage `A1` detaches `pf_z`;
the diagnostic overlay additionally sets ligand-geometry, global-recycle-feedback,
and global-pair-mixer dropout to zero. Only
`static_trunk.workspace8_pair_head.*` is trainable, Sparse and Dynamic do not
execute, and only Trunk checkpoints are serialized. Arm B ranks `<8 A`
positives above `>=10 A` reliable negatives; it does not change Workspace8
labels or add holo/GT information to forward.

The strict threshold-zero gate is retained, but the post-replay also reports
threshold-free pair AP, score-only U8 recall at cap/oracle-count, U8-vs-far
logit gap, and hard-margin violation. This separates ranking quality from
zero-threshold calibration. A passes means current capacity+BCE are sufficient;
only B passes means ordering supervision is needed; because this revised probe
is dropout-free, both fail authorizes a larger-head C or a deeper `pf_z`
sufficiency diagnostic. C is not yet
implemented. This plan was executed on the server and is superseded by the
2026-08-13 result above. The denoiser is explicitly out of scope.

The first server launch on 2026-08-12 performed zero optimizer updates and
exposed a DDP synchronization bug: rank 0 loaded the explicit fixed64 manifest
but did not materialize the canonical per-arm
`data_selection/selected_ids_manifest.json`; rank 1 waited for that path while
rank 0 entered the barrier. The trainer now atomically materializes the
canonical manifest before writing `.selection_done`. The regression contract
was implemented locally; the restarted A/B subsequently completed as recorded
above.

## 2026-08-12 checkpoint module-separation boundary

The owner has frozen a new checkpoint ownership rule. Static Trunk and the
state-dependent denoiser are independent checkpoint components and must not be
serialized into one new model-state file. `static_trunk.*` belongs to `trunk`;
the complement, including `static_fusion.*`, belongs to `denoiser`.

The historical E6 interrupt checkpoint remains immutable and is only a legacy
mixed-file migration source. Its first action is a non-destructive weights-only
split under:

```text
/home/dataset-local/data_local/wuzheyu/outputs/ckpt/
  trunk/<source-run>/<checkpoint>.pt
  denoiser/<source-run>/<checkpoint>.pt
```

The shared root may have only the direct children `trunk/` and `denoiser/`.
During future training, a run-local checkpoint saves only the component that is
actually trained. A genuinely joint run may use a clearly named joint checkpoint;
separate Trunk-only and denoiser-only runs may never create a mixed model state. Periodic
step/epoch/latest checkpoints remain in that run's output directory; only the
terminal checkpoint produced by normal completion, a graceful manual stop, or
a successful emergency save is additionally archived under the shared
component root. Filenames encode component plus scope, for example
`trunk__trunk-only__...`, `denoiser__denoiser-only__...`, and
`joint__joint__...`. Component model files must not be treated as exact-resume authority
unless their own optimizer/scaler/RNG/counter contract explicitly passes.
The non-destructive server split has now passed. Source SHA256
`0a4c09eed5d144ac29bbf6fb1979e81fe713e3c68723bec42c88b7d18654faa0`
produced a 1,447-tensor Trunk component (SHA256
`869139612590a74fa3265053e858f0a5077d23dc577aff119269dba883bfe780`)
and a 466-tensor denoiser component (SHA256
`fc8900066a0077d18f7c67660bee60ac94ff83f5ed1cb0f49338fd4cc4bff504`).
Their shared pair UID is
`2a9fbbae723869b7f3c3afe5000abc63b19027cd2043f28b7b1bdb2768714064`;
the disjoint union exactly reproduced all 1,913 source tensors bit-for-bit, and
the protected mixed source remained hash-identical.

Status: legacy split `SERVER_EXECUTED / BITWISE_RELOAD_PASS`; module-scoped
training save and exact auto-resume support `IMPLEMENTED / LOCAL_COMPILE_PASS /
SERVER_CONTRACT_PENDING`. The old mixed automatic publication path remains
fail-closed for single-component training.

## 2026-08-12 Static prior boundary: fixed512 replay passed, fixed64 gate inserted

The FRONT run was stopped during E6 at `ckpt_interrupt_E6_S63228.pt`; it is an
interrupt checkpoint and a protected migration source. The authorized next
objective is `v6c_phase2_recall_safety_sparse_v1_global_ddp`. It keeps model
shapes unchanged, replaces threshold-only takeover with prediction-only
recall-safety anchors plus core/boundary proposals, and executes Sparse
Cross/recycle/Distance to produce `Z_lr`; Dynamic stays off.

The fixed512 replay has executed on four server GPUs using checkpoint SHA256
`0a4c09eed5d144ac29bbf6fb1979e81fe713e3c68723bec42c88b7d18654faa0`
and manifest SHA256
`8e2cfdc00b33e8ea12bbdac51998c85726ed77e138a2e9a5b11181d86503a76e`.
Calibration indices 0--255 selected `tau_low=-1.0, cap=1024`; that choice was
then evaluated without retuning on indices 256--511. The held-out result
preserved every Broad residue, achieved 0.7345 Sparse-given-Broad U8 pair
recall and 0.9418/0.7087 end-to-end residue/pair recall. The archive SHA256 is
`4d55f2320692672df658dc66adde8ea5c7c9b49776e1e9578fe858e226a03125`.
The fixed64 Workspace8 memorization A/B above now precedes the bounded Phase-II
smoke; no Phase-II training result is yet claimed.

## 2026-08-09 Static V6C Phase-I Front Consolidation: implemented, formal server run pending

The user superseded immediate Workspace8 takeover by a cleaner Static-front
pretraining milestone. The active scientific question is whether apo protein
plus ligand can learn whole-protein localization, Broad high recall,
continuous Global/PF geometry, and a clean heavy-aware U8 local workspace
before Sparse Cross or Dynamic are involved.

The executable `FRONT` stage now ends the Static forward after Workspace8. It
returns Global/PF outputs and Workspace8 shadow predictions, but emits an empty
selected Sparse edge set and empty `Z_lr`; Sparse Cross and its Sparse distance
residual are neither executed nor updated. The active loss contract is exactly:

```text
0.5 Global distance
+ 0.125 Pairformer distance
+ 0.02 Route retrieval
+ 0.01 Workspace8 pair/residue admission
```

All other Static auxiliary losses and all Dynamic losses are zero. The model
shape is unchanged from the V6C S1000 checkpoint, PT-V1 is unchanged, and no
cache rebuild is required. Entering FRONT from the earlier Workspace8
objective is an all-model-tensor reuse with fresh optimizer/scaler/counters;
FRONT->FRONT restart at unchanged world size restores optimizer/scaler/counters
exactly. The formal launcher is
`scripts/launch_static_v6c_front_consolidation_long.py`; it supports four GPUs
with accumulation 1 or two GPUs with accumulation 2 while keeping effective
global batch 4. A mid-epoch world-size change preserves model and optimizer
state but abandons the source partial-epoch offset and restarts that epoch from
batch zero, because cost-balanced DDP sample partitioning is world-size
dependent. The launcher records the abandoned partial-step count, runs
executable contracts before creating the output directory, and uses natural
full-dataset epochs with checkpoints every 2,000 optimizer updates.

The server source directory reported by the user is
`static_trunk_v6c_workspace8_A1_exact_S500_to_S1000_4gpu0123_run1_20260809_185324`.
Its checkpoint contents are not mounted in this local Windows workspace, so
the launcher's server preflight remains the authority for the exact source
checkpoint, source objective, seed and cache provenance.

## 2026-09-02 PT V2 mixed gate failed once; root-cause repairs are implemented

The first real server mixed build reached the strict builder and exposed 37
positive-build failures: 30 RDKit symmetry-pruning/RingInfo failures, four
metal-coordination ligands unsupported by the current seed/force-field path,
one finite seed whose bounded force-field optimization did not reach status 0,
one apo protein whose insertion-code order was destroyed by numeric/lexical
residue sorting, and one target protein whose hydrogen-inclusive atom table was
compared with the canonical heavy-only input table. Only 31 samples published;
the negative controls, scientific replay and Frozen-Trunk audit were not reached.
This failed audit run is evidence, not a PT root and not a reason to modify the
immutable AIDocking V2 data.

The repaired source keeps one strict `coflowdock-pt-v2-manifest-5` path and makes
only the following general changes:

- canonical seed protocol v3 first attempts the historical ETKDGv3 path, then
  deterministic no-symmetry-pruning and random-coordinate fallbacks;
- a finite topology-preserving MMFF/UFF result is accepted even when bounded
  optimization reports non-convergence, with status and convergence retained as
  provenance rather than used as an ordinary-organic admission gate;
- chemistry unsupported by the ordinary RDKit seed/force-field path remains an
  explicit `FULL_PT_UNSUPPORTED_SEED_CHEMISTRY` profile exclusion; the four
  known metal controls stay in AIDocking and in evidence but are not built;
- the formal PT path preserves observed PDB residue order, derives peptide
  adjacency only from explicit same-segment covalent bonds, and never fabricates
  a bond across a missing interval;
- the strict protein target producer emits the same heavy-atom index space as
  the apo input instead of truncating a hydrogen-inclusive target.

Real extracted artifacts now pass the intended repaired path for `184l` and
`1a42` (no-symmetry fallback), `1a7x` (finite non-converged MMFF result), `1a4w`
(observed insertion-code order and peptide topology), and
`7q14__3__1.E__1.AA` (1970/1970 heavy-atom target closure). The four metal
controls remain explicitly unsupported. Relevant source compiles, the three
portable conformer regressions pass, and the new mixed-selection regression
passes. At that point the Windows environment could not run the complete
suite; the isolated local environment and results below supersede that limit.

The first repaired server rerun advanced to 63/64 positive publications:
APObind root0 published 40/41 and Apo2Mol root1 published 23/23. The only
failure was `3uph` with `PT_TARGET_IDENTITY_UID_MISMATCH`. AIDocking manifest-6
had already proved its ordered non-stereo chemistry and physical atom mapping;
the PT builder was incorrectly reparsing the target coordinate carrier as a
second chemistry authority, allowing unspecified stereo perception to create a
false UID mismatch. The PT target path now reuses
`read_admitted_ligand_pair(..., bind_target_coordinates_to_identity=True)` and
applies the published artifact-to-canonical permutation to target XYZ only.
Identity chemistry, atom order and mapping remain strict; this is not a relaxed
mapping gate.

The next server report reached 41/41 APObind positive publications with zero
sample failures (Apo2Mol had already reached 23/23), then failed post-build
verification with `PT_V2_INPUT_TARGET_KEY_COLLISION:protein_residue_order_uid`.
This is a loader/producer integration defect, not another ligand failure:
the endpoint intentionally repeats the apo-owned residue/atom order UIDs to
bind its targets to the input index spaces. The loader now accepts exactly
those two shared string UIDs from `protein_endpoint_target` only when equal
to INPUT, retaining a single INPUT-owned copy in the merged sample. Every
other INPUT/TARGET collision and any UID mismatch remain hard failures.
The mandatory schema executable now exercises the real producer payload
through this merge before any build; the serialized loader fixture also
includes both UIDs. No PT payload/schema, target, model or checkpoint changed;
already-published positive roots can be verified read-only without rebuilding.
Server post-build verification, negative controls, replay and Frozen-Trunk
evidence are still pending; positive publication alone is not a mixed-gate PASS.

Local verification after this loader repair: the mandatory schema executable
passes, loader regressions pass (34), and the complete `tests/data_v2` suite
passes with 141 passed / 2 skipped. The isolated CPU test overlay used Python
3.10.19, PyTorch 2.6.0+cpu, NumPy 2.2.6, SciPy 1.15.3 and RDKit 2025.09.3;
it does not modify the server environment. The wider run also corrected the
target-binding regression fixture to derive its expected physical-order UID
from the serialized identity SDF, not the pre-serialization SMILES object.
Production identity/chemistry validation was not changed by that fixture fix.

### Resolved producer defect: raw residue identity was lost in the protein producer

Read-only server verification of the published run
`pt_v2_schema_v5_mixed128_plus4unsupported_20260902_142119` then stopped in
root0 with `PT_V2_INPUT_SIDECAR_KEY_COLLISION_NONIDENTICAL:prot_res_resname_raw`.
The files are not locally mounted, so the exact failing server residue and
affected-sample count are unverified. Source tracing and an executable SEP/SER
fixture reproduce a real defect: the legacy atom sidecar's `prot_atom_resname`
is canonical, but the new protein geometry producer treated it as raw. SEP was
therefore relabelled SER, `prot_res_is_modified` became 0 instead of 1, and its
chi action was incorrectly enabled. The loader collision is a correct rejection.

The producer now uses the existing apo residue parser shared with the graph,
validates canonical residue IDs/order and per-atom residue identity against that
apo authority, and preserves raw names and the canonical parser's modification
flags. The existing modified-chi action/loss rule is unchanged but now receives
correct inputs. Every shared INPUT field is checked with the loader's equality
gate before sample publication. Protocol
`coflowdock-protein-geometry-input-v4-apo-raw-residue-identity` changes sample
and root build UIDs; manifest-5 field shapes and model state-dicts do not change.

Unlike the preceding UID loader-only correction, this producer fix requires a
new mixed PT build: old affected artifacts contain wrong metadata and potentially
wrong chi action/loss masks. Do not suppress the collision, repair published
artifacts in place, or reuse the old positive roots as corrected data. Preserve
the old run for evidence; run the existing mixed command in a fresh `/outputs`
directory with the same fixed selection. Seed, AIDocking, frozen Trunk, Dynamic,
mapping gates and the protein DOF design remain unchanged. Full PT remains gated.

Local verification: mandatory schema preflight PASS; complete `tests/data_v2`
152 passed / 2 skipped. Coverage includes the real residue graph and legacy
atom-sidecar producer, PT serialization and strict merging for SER/SEP, raw-name
taxonomy cases, apo identity/order mismatch rejection and modified-chi endpoint
loss masking. These are local tests, not execution on the server's 64 PT files.
Rollback can reproduce old v3 evidence but cannot make its affected masks valid;
published v3 roots and the frozen Trunk checkpoint remain untouched.

### Latest server evidence: positive64/negative64 passed; scientific audit repaired

The uploaded continuation log `pt_v2_mixed_continue_mappingfix_20260902_161803`
confirms positive roots 41/41 + 23/23 verified, INPUT-only target opens=0, and
negative64 rejected for the expected reasons with no publication. The early
mapping fix therefore passed its server negative-control gate. Do not rebuild
positive seed/ESM or repeat negative controls for the following audit-only fix.

Scientific diagnostic archive `pt_v2_scientific_diag_20260902_164059.tar.gz`
SHA256 `ab47589098eb01f8949518a27140737cabf6e62d0527c86ca4f68d98c1382b52`
and both internal evidence trees were verified locally. Old audit v2 reports
61/64 contract passes; 1gni, 1lyx and 2bfy__1__1.A__1.E hit frame/mapping checks.
Those checks incorrectly compare invalid-frame placeholder origins with graph
positions and use frame-target validity as residue-mapping validity. This is
not grounds for excluding these samples.

Additionally 63/64 old frame+chi coordinate RMSDs worsened. A local test through
the real PT producer proves the audit passed a PT dihedral delta directly to a
right-handed Rodrigues angle API with the opposite convention. A +0.7 physical
rotation yields a -0.7 PT delta; the old replay moves in the wrong direction.
Scientific audit v3 now converts angle=-delta at that API boundary, checks
measured coordinate dihedrals (not only apo_angle+delta arithmetic), and uses
actual common-residue mapping for atom-label scope and coverage denominators.
Stored targets, PT schema/producer, old Dynamic, ligand torsion, seed rules and
frozen Trunk weights are unchanged. Old RMSD reports are superseded, not erased.

The mandatory schema executable now tests actual producer -> coordinate replay.
Local regression covers nonzero frame rotation, signed chi, nested chi groups,
pi/2pi periods, incomplete frames and genuine corruption rejection: data_v2
171 passed / 2 Windows platform skips; mandatory schema executable PASS.
Subsequent 165850 server evidence closes the 64-case scientific audit; see the
current highest-priority section above for the remaining native endpoint bridge.
Use the scientific-reuse continuation, not a fresh mixed build. No claim of new
Dynamic closed-loop correctness follows from endpoint replay.

The active gate is intentionally still one command (the historical filename is
retained for compatibility):

```text
scripts/run_pt_v2_schema_v5_mixed132_smoke.sh
  -> build positive64 under /outputs
  -> require negative64 to fail closed for their frozen reasons
  -> retain fixed4 as explicit unsupported-seed evidence (do not build them)
  -> run ligand/protein scientific replay
  -> run frozen final Static Trunk forward/loss/backward
  -> package evidence for review
```

The evidence suite still covers 132 rows, but its executable build is now
`64 positive + 64 negative`; the other four rows are a frozen capability
boundary rather than pretend trainable samples. Full PT remains unauthorized
until this gate passes and its distributions are reviewed. Before full
publication, a root-bound production manifest must be frozen from the V7
positive pool with unsupported seed chemistry excluded; do not run an unbounded
all-sample PT build.

This is a PT/cache data-distribution migration: new PT artifacts require a new
root/build UID and rebuild. The frozen Trunk state-dict remains shape-compatible,
but no optimizer/scaler or exact-training-resume claim crosses the seed-protocol
change. Trunk weights, Dynamic code, DOF/loss design, AIDocking roots and
historical PT caches are unchanged.

## 2026-09-01 PT V1 evidence bridge: retry4 executed; raw-to-heavy rebind exposed

The source-level PT V1 -> PT V2 schema review established that the V2 framework
should be hardened rather than replaced, but the server's historical V1 tensor
population still requires direct evidence before an exact V2 schema is frozen.
The repository now implements a narrow read-only bridge in
`multiflowdock/data_v2/pt_v1_inventory.py`, with thin CLI
`tools/audit_pt_v1_to_v2_field_inventory.py` and executable tests in
`tests/data_v2/test_pt_v1_to_v2_field_inventory.py`.

The tool directly inventories V1 `graph.pt`, sidecars and metadata without using
legacy truncate/pad/zero-fill paths; binds the frozen trunk-only checkpoint,
Static forward signature and seed provenance; compares selected V1 ligand atom
counts with the authoritative AIDocking mapping closure; and refuses output
outside a fresh strict child of `/outputs`. It can bind the already-frozen V7
`root_verification.json`, avoiding a redundant complete 35,104-sample verifier
run while still requiring identical root-manifest/root-build/sample-manifest
identity. Server diagnostics confirmed the frozen formal trunk-only checkpoint
contract and its Static seed provenance. They also established that the V7
positive-64 manifest is not a valid historical V1 inventory population: valid
future-V2 IDs such as `10gs` need not exist in either old V1 cache. Automatic
inventory selection now uses the per-dataset intersection of historical V1
cache membership and the corresponding frozen AIDocking root, balances the two
datasets and spreads 64 samples over `graph.pt` byte cost. The emitted inventory
manifest freezes that selection.

The retry3 server run completed 64/64 samples with zero sample failures, an
even 32/32 dataset split, unchanged frozen AIDocking root manifests, resolved
Static seed provenance and no reported mapping blocker. Deeper evidence review
found that the apparent mapping PASS was incomplete: historical `graph.pt`
stores model feature/coordinate arrays as NumPy `ndarray`, while the inventory
recognized only Torch tensors when inferring domain counts. Consequently every
sample recorded empty `domain_counts`, all V1 ligand model counts were null,
and no real V1-vs-AIDocking heavy-atom count comparison occurred. The tool now
records NumPy shape/dtype/finite statistics, infers model domain counts from
both Torch and NumPy arrays, and fail-closes unresolved or mismatched mapping
comparisons. Retry3 `status=PASS` is execution evidence only and must not be
cited as a closed mapping/schema gate.

Retry4 reused the exact retry3 manifest and completed all 64 samples with
NumPy-aware shapes. It found 31 exact V1-model/AIDocking-artifact ligand-count
matches and 33 differences (all 32 APObind rows plus one Apo2Mol row). Every
one of the 33 differences is explained exactly by the frozen AIDocking
raw-to-artifact provenance: V1 model count equals raw source count, AIDocking
count equals retained count, and their difference equals dropped-source count.
This is not evidence of 33 bad samples; it is evidence that historical V1 used
a raw/all-atom ligand view while V2 publishes a canonical heavy-artifact view.
PT V2 must therefore build an explicit raw/artifact-to-canonical-heavy rebind
and must not silently pretend V1 and V2 atom index spaces are identical.

Retry4 also reported 256 shape mismatches, but all are audit-taxonomy false
positives: residue edge tensors were tested as residue-node-leading and the
`prot_res_atom_ptr` CSR pointer was tested against N instead of N+1. The audit
code now distinguishes edge, node and pointer index spaces. These false
positives do not invalidate the raw retry4 field evidence. No PT cache,
checkpoint, model, loss or training behavior was changed by the audit repair.

That inventory did not itself promote PT V2. Its findings were subsequently
implemented in the manifest-5 hardening section above. The immediate sequence is
now:

```text
run the manifest-5 executable contract
-> run the 132-case mixed deep smoke
-> review evidence before any full PT publication
```

## 2026-08-12 Data V2 current boundary: V7 preflight frozen, PT hardening next

The project owner confirmed the two formal, immutable AIDocking V2 production
workspaces:

```text
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841
/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105
```

The recorded server outcomes are APObind 10,514/10,514 and Apo2Mol
24,590/24,590 selected/published samples. RAW authority discovery, CCD recovery,
entry-mmCIF acquisition and AIDocking publication are closed for these two
datasets. Do not reopen those stages merely because an older dated section
below says that a full AIDocking build was still pending at that historical
point.

The current data milestone is only `AIDocking V2 -> PT V2`. The formal V7
lightweight preflight is `EXECUTED_AND_FROZEN`; PT V2 remains unpromoted. The
four requirements below are now implemented in the manifest-5 source path but
remain subject to the mixed132 server gate:

1. treat `ligand_identity.sdf` as the sole chemistry authority and bind target
   XYZ from `ligand_holo_target.sdf` only after ordered non-stereo verification;
2. persist and validate the reversible AIDocking artifact-order -> PT canonical
   atom-order arrays, not only a mapping digest;
3. bind the complete resolved Torsion V3, reachability, conformer and protein
   target protocols into sample and root build identity;
4. replace production-side silent target tensor truncate/pad behavior with a
   fail-closed shape contract, while retaining any legacy coercion only behind
   an explicitly named compatibility path.

The operational sequence is deliberately short:

```text
one mixed deep PT smoke under /outputs: 64 positive + 64 negative + fixed4
-> full Apo2Mol PT V2 build under /datasets/cache
-> full APObind PT V2 build under /datasets/cache
-> one read-only full scientific contract audit and evidence freeze
```

A formal read-only **lightweight AIDocking -> PT preflight** is now
`IMPLEMENTED` in `multiflowdock/data_v2/aidocking_pt_preflight.py`, with the
thin CLI `tools/audit_aidocking_v2_pt_preflight.py` and executable contracts in
`tests/data_v2/test_aidocking_pt_preflight.py`. It first delegates root
authority to `verify_aidocking_v2_root()`, traverses the verified root-manifest
sample order, validates the published AIDocking ligand mapping closure, builds
and strictly validates Torsion V2 topology, inventories protein mapping/chain
quality and frame/chi structural feasibility, records TER-aware PDB-numbering
peptide baseline states, and emits a deterministic fixed mixed-smoke manifest.
It intentionally does **not** build canonical seeds, endpoint frame/chi targets,
stable-core motion, oracle replay or PT tensors; those remain mixed-smoke/PT
responsibilities. Audit output is fail-closed to a fresh strict child of
`/home/dataset-local/data_local/wuzheyu/outputs/`. An external clean-ZIP
re-review of the preceding v3 implementation reported compileall plus
`75/75` `tests/data_v2` passing on Linux. The subsequent v4
selection/reporting repair passed the server dependency-backed suite at
`76/76 tests/data_v2`. The two-root server worker smoke and complete inventory
have both executed; the complete inventory result and its V6 follow-up are
recorded below.
This tool does not close the four PT hardening items above and does not authorize
full PT publication.

The current preflight output contract is
`coflowdock-aidocking-v2-pt-preflight-v7-lightweight`. Its positive
`mixed_smoke_manifest.jsonl` excludes every row with a proven current-builder
blocker; those rows are selected separately into
`mixed_smoke_negative_controls.jsonl` for fail-closed validation. Mapping-gate
buckets and common-residue-ratio summaries use only flexible samples with an
available apo-to-holo mapping, so rigid holo-only samples are not represented as
zero-valued mappings. The preflight re-verifies mapping-array/index closure and
published identity/target ordered chemistry, while historical RAW/source
chemistry remains an upstream frozen-AIDocking provenance claim rather than
being recomputed here.

The final two-root V7 server inventory executed all 35,104 published samples
with 24 workers, zero timeouts and zero worker crashes. All 35,104 sample audits
passed. The Torsion-v3 topology contract had zero candidate/action mismatches,
zero invalid actions, zero non-laminar rows and zero duplicate action-UID rows.
For the historical fixed four, non-separating candidate axes are now explicitly
inventoried and omitted from action construction without excluding the ligand:
`3bwf=1/0`, `3cst=5/4`, `3fy0=1/0`, `3zp9=6/4` for raw-candidate/action counts.
This closes the V5 shared-RDKit-molecule mutation defect and the fixed-four
Torsion disposition. The frozen preflight contract is
`coflowdock-aidocking-v2-pt-preflight-v7-lightweight`; the Torsion contract is
`coflowdock_ligand_torsion_v2_protocol_v3` with signature
`cca52a207b9a82d74d9b96394b109015e8ff7856caaca3de7c4ef8e35938e058`.

The final positive lightweight pool is 34,885 rows. Exactly 219 unique rows have
proven current full-flex builder blockers: 135 mapping-only, 80 no-frame-only,
three mapping-plus-no-frame and one mapping-plus-too-few-common-residues. All 83
no-frame rows are C-alpha-only. They remain valid AIDocking/Static assets but
are excluded from the present frame/chi generator profile; no holo atoms may be
used to fill their apo input. The 139 rows below the 0.80 mapping gate remain in
AIDocking and require later mapping-policy diagnostics rather than a silently
lowered threshold. The V7 result is evidence-valid with
`full_pt_gate_status=BLOCKED`: that exit status intentionally prevents jumping
from lightweight inventory directly to full PT.

The frozen mixed manifests contain 64 positive candidates and 64 disjoint
negative fail-closed controls with no duplicates or cross-set overlap. The four
fixed Torsion-v3 cases are not automatically selected after becoming ordinary
valid rows, so the mixed deep smoke must append them explicitly as regression
cases. `repair11_explicit_provenance` was false for every final published row;
this does not invalidate recovered chemistry, but it means repair11-specific
smoke coverage must use its frozen historical sample IDs rather than infer the
class from flattened publication provenance.

The V7 evidence archive SHA256 is
`51c1bae5ede5d90831638c2e9e7516199ccba8755b577540f8b95260ac94a59f`;
the deterministic semantic tree SHA256 is
`c42ec4d4ac7923edabc4e2286976bd9ff5325c6d1ff1b50e2fa9ecd38e186662`.
Do not rerun or extend the lightweight preflight unless its input roots or
scientific contract changes.

Resume point after the current pause:

```text
1. Complete the four PT builder hardening contracts above.
2. Run the minimum 132-case mixed deep PT smoke under /outputs:
   64 positive + 64 negative fail-closed controls + fixed4 Torsion-v3 cases.
3. Require positive/regression PT build, deep target/replay/oracle checks and
   current Static-Trunk forward to pass; require every negative control to fail
   closed for its expected admission reason.
4. Publish Apo2Mol and APObind as two separate self-contained full PT V2 roots
   under /datasets/cache, using only the 34,885 positive admission pool.
5. Run one full read-only scientific contract audit, freeze evidence inside the
   formal cache roots, and only then promote PT V2 for training.
```

Full PT remains unauthorized until step 3 passes. Do not rebuild AIDocking, do
not delete the 219 upstream samples, and do not make formal PT depend on files
below `/outputs`.

The preflight reports only builder blockers that lightweight inspection can
prove. A row without such a blocker is **not** thereby PT-ready; endpoint
frame/chi, reachability and current Static-Trunk compatibility still require the
mixed smoke. `RIGID_HOLO_RECEPTOR` remains a valid AIDocking capability but is
explicitly reported as unsupported by the current apo-to-holo PT profile. Its
holo input is inventoried under generic `input_*` fields and must not be
mislabeled as apo.

Before PT replay continuity is promoted, the older
`scientific_audit.py::_adjacent_residue_pairs()` path must be unified with the
TER-aware `classify_residue_adjacency()` semantics already used by the
lightweight preflight. This is `CONTRACT_HARDENING` for the mixed/full PT
scientific audit, not a blocker for running the AIDocking lightweight preflight.
Linux 24-worker start-method stability likewise remains
`SERVER_SMOKE_REQUIRED`; do not globally replace the historical AIDocking
publisher's `fork` behavior without a real server failure.
The formal CLI therefore provides a default-off
`--sample-limit-per-root` execution-smoke scope. A positive limit still runs
the unique full-root authority verifier but audits only a deterministic
root-manifest prefix per root, reports
`full_pt_gate_status=NOT_EVALUATED_SUBSET_EXECUTION_SMOKE`, and cannot be
promoted as full-preflight evidence. After a 24-worker 64-per-root smoke passes,
the option must be removed for the complete two-root traversal.

Path ownership is a hard project contract. All non-full tests, smokes,
diagnostics, temporary manifests and bounded audits are disposable artifacts
under `/home/dataset-local/data_local/wuzheyu/outputs/`. The project owner may
clean that directory. Formal full PT/cache roots must be separate per dataset
under `/home/dataset-local/data_local/wuzheyu/datasets/cache/`; they must contain
their own durable provenance, build configuration, selection/exclusion records,
source hashes and final validation evidence and must not depend on `/outputs`.
The immutable formal AIDocking workspaces remain read-only inputs under
`datasets/aigen_doocking` and are not PT output locations.

The audit reports reachability, protein frame/chi replay, peptide continuity,
missing regions, stable-core fallback and INPUT/TARGET order/mask consistency;
it does not silently turn diagnostic thresholds into exclusions. PT-V1 and the
active Static training line remain unchanged. Any checkpoint moved to PT V2 is
a data-distribution migration: model weights may be reused when shape-safe, but
optimizer/scaler and exact-resume semantics do not carry across the swap.

## 2026-08-09 Static V6C Workspace8 admission: implemented, server gate pending

The active Static milestone is V6C Workspace8 admission. Gate12 fixed-512
evidence showed that Broad has sufficient capacity (mean 117.11 residues and
93.59% U8 recall), while the mandatory-fill V6B Sparse selector retained a
structural outside-U8 floor even under GT-perfect ranking. V6C therefore keeps
Global/Route/Broad, all three distance objectives, Pairformer, Sparse Cross,
PT-V1 and Dynamic unchanged, and adds one 13,281-parameter readout:

```text
Pairformer pf_z -> LN(160) -> Linear(160,80) -> SiLU -> Linear(80,1)
```

The head predicts heavy-aware `<8 A` local-workspace admission independently
from the C-alpha distance distograms. Its forward candidate validity is
apo/ligand/Broad-only; holo/heavy target validity is constructed after forward
inside the loss/evaluation path and is absent from the Static output contract.
The selector is variable-size with threshold logit 0, a residue-coverage-aware
maximum of 768 pairs, and a recorded global-best emergency edge only when no
valid pair passes threshold.

Training is a checkpointed fail-closed state machine:

```text
A1: pf_z.detach(), Workspace head only; minimum 500 optimizer updates
A2: joint PF/head shadow adaptation; old V6B selector still drives Sparse
B_PROBATION: new selector immediately drives Sparse for a 200-update trial
B: takeover accepted; old selector loss disabled
```

Readiness uses 200-update global-DDP raw-sum windows and requires three
consecutive passes in A1/A2. Consequently the requested 500-update A1 minimum
can first promote at update 600; reaching a time budget alone never forces
promotion. Probation failure stops training and preserves the real A2 rollback
checkpoint.

The source is the PT-V1/RDKit-min-energy E17 checkpoint
`ckpt_interrupt_E17_S192441.pt`. Preflight proved its optimizer groups do not
contain trustworthy parameter names, so V6B->V6C is an audited model-weight
migration with a fresh optimizer. All reusable V6B Static tensors must load
exactly; only the new head may be missing. Subsequent V6C resumes require exact
optimizer restoration. Four-GPU training uses per-rank batch 1, accumulation
1, effective global batch 4, cost-balanced DDP, BF16, natural full-dataset
epochs, and durable checkpoints every 2,000 optimizer updates.

Implementation and local Python compilation are complete. The executable
contract entry is `scripts/check_static_v6c_workspace8_contract.py`, and the
read-only server gate is `scripts/run_static_v6c_workspace8_server_gate.sh`.
The gate includes the actual E17-to-V6C 100%-reuse migration audit and real
V6C CUDA forwards; the default legacy Static CUDA invariant check is retained
but is no longer presented as V6C coverage.
The code
is not yet `SERVER_TESTED`, `TRAINED`, or `VALIDATED`; the next gate is server
contract execution followed by a new-directory four-GPU smoke from E17.

## 2026-08-06 Static V6b PF selector-alignment: V1 smoke audited, V2 gate pending

The initial 200-update two-GPU V1 smoke is `EXECUTED`, but it is not evidence
that the selector objective improved Sparse.  Its archive SHA256 is
`f8e308bc34ead251ee514986dc26bd4633890b38118a7166864d2755ae7bfed2`.
It established finite end-to-end selector execution (790 valid selector
complexes over 800 sampled complexes), restored Static optimizer state, and
no OOM/restart.  It also exposed a pre-existing Static DDP reduction defect:
one logged step had rank-0 `static_global_distance_pair_n=0` while the
DDP-reduced selector still had one valid complex.  Thus V1 mixed rank-local
distance/coverage fields with DDP-global selector/Sparse fields.  Its epoch
summary also averaged step ratios rather than publishing a raw-sum pooled
Static view.  V1 remains immutable historical evidence and must not be used as
the promotion run.

The replacement objective is now `IMPLEMENTED` but not yet `TRAINED`:

```text
v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp
```

It keeps the trained Static architecture, parameter count, state-dict,
architecture ID, LR, scalar loss weights, Sparse cap, Route quota, sampler,
PT/cache, Dynamic/Fusion/Decoder and inference unchanged.  The only training
math change is that all pre-existing coverage-weighted Global/PF/Sparse
distance and pocket losses now use the same global numerator/global
denominator DDP rule already used by selector rank.  It is therefore a new
objective version: start a fresh 200-update V2 smoke from E9 with restored
Static optimizer state, then start a new ten-complete-epoch continuation only
from the resulting V2 smoke checkpoint.  It is not an
objective-identical exact resume.

V2 also makes the evidence contract explicit without changing selection: final
Sparse pairs carry ephemeral label-free `atomwise`, `route_quota` provenance;
the logger records mutually exclusive `atomwise_only`, `route_quota_only`, and
`both` pair/residue contributions.  All DDP raw sums are fixed-key reduced;
the epoch event retains historical `mean` but additionally writes
`static_pooled` after summing raw numerators/denominators and deriving rates.
Flat weighted-loss contribution fields show scalar objective composition but
are not gradient claims.

Two read-only fixed-manifest tools close the remaining interpretation gap:

```text
scripts/evaluate_static_v6b_pf_selector_fixed.py
scripts/probe_static_v6b_pf_selector_gradient.py
```

The first compares E9 and later checkpoints on one frozen cost-stratified
manifest with raw-sum pooling; the second measures selector reachability and
the configured weighted selector/PF-distance/heavy-pocket gradient
ratio/cosine on Pairformer shared parameters over a small frozen subset.
Neither changes training, checkpoint, cache, or model state.  The required
next gate is: server contract tests, V2 smoke, fixed-manifest comparison and
isolated selector-gradient probe.  Only then may the ten complete epochs
begin.

## Historical V1 selector-loss semantics

The original V1 selector loss adds no parameters and does not change Static
forward outputs, PT/cache schemas, Dynamic/Fusion/Decoder, or inference. The
only optimized term is a parameter-free RankNet loss on the exact Pairformer
Gaussian-proximity score already used by the atom-wise Sparse Top-k selector.

For each ligand atom, positives are holo ligand-atom to residue-C-alpha pairs
below 6 A. A negative is eligible only when its C-alpha pair distance is at
least 10 A, the residue has a valid heavy-atom mapping, and its minimum holo
protein-heavy to ligand-heavy distance is also at least 10 A. Unmapped heavy
labels and C-alpha-far/sidechain-near residues are never mined as negatives.
Detached scores select up to four hardest positives and eight hardest
negatives; gradients use the original scores and `softplus(s_neg-s_pos)` with
no margin. DDP normalization uses the global valid-complex weight, including
the zero-denominator rank case.

`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml` remains
the shared loss/weight overlay. V2 additionally loads
`configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v2_globalddp.yaml`
last. Together they retain selector weight 0.01, its checkpointed
1000-Static-update ramp, natural full epochs (`steps_per_epoch=0`), and the
2000-optimizer-step checkpoint cadence. The overlay requires optimizer
restoration and records diagnostics even when the A-control sets optimized
selector weight to zero. BF16 has no GradScaler state to require. Mining uses
the shared forward Top-k score/dtype and RankNet gradients remain FP32.

Current evidence is `LOCAL_COMPILE_PASS` for the V2 patch and the historical
V1 server smoke. Torch is absent from the local Windows runtime, so updated
config-load, provenance, raw-pooled epoch, fixed-manifest and two-rank V2
reduction contracts are `NOT_RUN_REQUIRES_SERVER_TORCH`. V2 needs a fresh
server smoke and fixed-manifest/probe gate before it is `TRAINED` or
`VALIDATED`.

The first E9 V1 smoke launch exposed a checkpoint-metadata compatibility bug, not
a model/data/loss failure: the old compact checkpoint config omitted
`static_trunk_only`, while the newly added retired-lowrank exact-resume gate
incorrectly treated the missing key as `False`. The gate now accepts that
legacy missing-key case only after its exact Static-optimizer audit succeeds;
an explicit old `static_trunk_only=0` remains a hard failure. New checkpoints
persist the field. This repair was exercised by the completed V1 smoke; V2
must repeat the normal launcher preflight before its own smoke.

## 2026-08-05 RAW→AIDocking admission hardening and deferred findings

The current implementation now has one shared ligand-admission function used by
production selection and AIDocking publication. It requires a strict single SDF
record, one connected heavy-atom component, finite target coordinates, and exact
identity/target atom-order agreement. Strict-valid multi-fragment candidates are
therefore excluded with an explicit reason instead of passing selection and
failing later in the builder. AIDocking sample workers are supervised with a
per-sample timeout, stage heartbeat, crash classification, staging quarantine,
and bounded worker recycling. The first full Apo2Mol run exposed one supervisor
v1 IPC race: after a worker enqueued its final result at the 250-task retirement
boundary, it could exit before the queue feeder made that result visible, so a
normal retirement was counted as a crash. The eight reported workers all had
`exitcode=0` and appeared at the 6,000-task recycle boundaries; together with 88
recorded recycles they account for 96 clean retirements observed by the
supervisor. Supervisor v2 adds a parent acknowledgement before worker exit and
is now server-validated by the successful 24,590-sample publication.

The continuation validated that repair over the full Apo2Mol selection:
24,598/24,598 completed with `timeouts=0`, `crashes=0`, and 96 clean recycles.
The subsequent strict verifier found one separate
`AIDOCKING_V2_IDENTITY_ORDER_UID_SEMANTIC_MISMATCH`. The chemistry identity and
identity/target pair gate had already passed; the defect was that the manifest
bound the pre-serialization in-memory order UID instead of recomputing it from
the exact SDF bytes published on disk. The publisher now derives semantic UIDs
from a mandatory SDF round trip, validates the pending root before atomically
publishing `root_manifest.json`, and `--recover-incomplete` preserves invalid
root/report evidence, quarantines only semantically invalid samples, and rebuilds
them. This repair is server-validated by the published Apo2Mol root.

That continuation completed all 24,598 scheduled Apo2Mol rows with zero timeout
and zero worker crash, then failed closed on eight RAW-preserved ligands with
`IDENTITY_TARGET_CHEMISTRY_UID_MISMATCH`. A fixed-eight server audit proved that
all eight identity and target roles resolve to the same RAW SDF and that both
independent and shared RAW admission agree 8/8. The subsequent dataset-validation
smoke reproduced the mismatch only after serializing a conformer-free identity
MolBlock and a 3D target MolBlock; RDKit emitted ambiguous-stereochemistry
warnings for this rare class. The root cause is therefore published-target
stereo re-perception, not inconsistent RAW chemistry. The publisher now parses
a same-path RAW source once, and its published-artifact reader treats
`ligand_identity.sdf` as chemistry authority while requiring exact ordered
non-stereo chemistry before binding `ligand_holo_target.sdf` coordinates onto
that graph. Genuinely separate RAW/authority files retain strict independent
chemistry comparison. This second repair is `IMPLEMENTED` and its first
coordinate-binding smoke advanced past the target
comparison but then proved that all eight conformer-free identity MolBlocks
themselves change identity UID on round trip. They therefore cannot be admitted
by weakening the target check. The fixed-eight V2000/V3000/CXSMILES matrix is
now complete: V2000 and V3000 preserved stereo identity 0/8, while canonical
CXSMILES preserved identity 8/8 but did not provide the explicit RAW
coordinate-index mapping required by the current artifact schema. The initial
order-UID diagnostic was overly sensitive to harmless RDKit bond begin/end
reversal and is not used as the codec gate. This confirms a
current SDF serialization boundary rather than invalid RAW chemistry. A broader
identity-artifact schema migration is not authorized for eight rows. Production
selection now applies the exact publisher SDF round trip, compares a
bond-direction-invariant indexed atom/bond payload, and records
`IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED` as an explicit exclusion.
This is server-validated: the fresh selection excluded all eight and published
the remaining 24,590 samples.

The prebuild audit also found two Apo2Mol strict-valid multi-fragment
candidates. Under the explicit single-component contract they remain excluded
until a dataset-specific salt/fragment policy is separately authorized. Together
with one strict-invalid and eight SDF-roundtrip-unsupported identities, the
formal Apo2Mol production selection is 24,590/24,601. Older frozen workspaces
remain historical evidence and are not silently rewritten.

APObind authority workspaces now require a non-circular merge trust manifest that
binds the final authority manifest, summary, evidence-hash file, pass/fail counts,
and complete-universe coverage. The trust files are copied into the frozen
dataset workspace and revalidated on load. This is a contract hardening change;
it does not silently promote any authority row.

The 2026-08-05 full-workspace launch confirmed the fresh Apo2Mol selection at
24,598/24,601 and froze that production workspace successfully. APObind then
failed closed before workspace publication because the historical repair11
authority JSONL still referenced deleted
`outputs/apobind_full2936.../compiled_authority/...` artifact paths. A later
manual continuation command also exited without a diagnostic because its
expected SHA256 was transcribed incorrectly. This was a command bug, not an
authority-content failure. The durable repair is
`tools/materialize_data_v2_authority_bundle.py`, which requires the correct
source SHA256, explicit preserved evidence roots, exact suffix relocation,
content-hash agreement and complete authority evidence-UID revalidation before
atomic publication. No historical evidence is rewritten.

The following findings remain recorded for later gates and are intentionally not
changed in this RAW→AIDocking repair:

- AIDocking→PT: torsion protocol/reachability must be included in PT build UID;
  AddHs/RemoveHs policy must be frozen; and a real PT scientific smoke must cover
  torsion reachability, frame/chi replay, continuity, and mask/order semantics.
  The current PT builder also reparses `ligand_holo_target.sdf` as an independent
  chemistry authority; before PT publication it must instead verify ordered
  non-stereo chemistry and bind target XYZ onto `ligand_identity.sdf`, matching
  the now-frozen AIDocking coordinate-carrier contract.
- Model/algorithm/training: legacy Dynamic torsion updater is still the active
  production caller; target-derived CoFlow chi masks can enter forward; ColdBridge
  is a project prior rather than a demonstrated paper-equivalent minimum-energy
  path; and full-DOF heads are not yet proven closed-loop. These are deferred
  `CLOSED_LOOP_EVAL_BLOCKER` or `HYPOTHESIS_REQUIRING_EXPERIMENT` items, not
  reasons to alter the current Static training run.

## 2026-08-05 current Data V2 production boundary

The older self-contained workspaces remain immutable evidence. The first
Apo2Mol production workspace is `FROZEN` with 24,598 selected and three explicit
exclusions, but its unpublished AIDocking root exposed eight additional
identities that cannot survive the current SDF codec. It must not be rewritten.
The next fresh workspace is expected to contain 24,590 selected and 11 explicit
exclusions after the server reclassification gate. The fresh APObind production
workspace is also `FROZEN`:
17,652 discovered, 10,534 selected, 7,118 excluded, with 7,651 RAW-preserved plus
2,883 official-CCD recovery rows. Its authority materialization passed all 2,883
evidence-UID checks and froze 11,540 files (586,903,513 bytes) into the workspace.
The two-row difference from the historical 7,653 RAW-valid count is a conservative
shared-admission-gate exclusion and must remain visible in the disposition
manifest rather than being silently added back.

The first manifest-5 59-sample APObind mixed AIDocking smoke published all 16
unique recovery, all 16 stereo recovery and all 11 repair11 samples. All 16
RAW-preserved samples failed one common implementation defect:
`ARTIFACT_HEAVY_ATOM_MAPS_TO_RAW_HYDROGEN`. A dedicated server diagnostic
proved 16/16 used mapped/protected explicit H retained by RDKit `RemoveHs`,
while `RemoveAllHs` removed every H. This was not RAW chemistry invalidity and
did not reopen official-CCD recovery.

The repair is `IMPLEMENTED` and server-validated as AIDocking manifest-6:
source-order identity, canonical identity and temporary-conformer cleanup use
`RemoveAllHs` and assert no H remains. Torsion V2 and canonical-conformer
protocol versions are bumped. The fresh dataset-validation smoke at
`APObind_v3_AIDocking_V2/validation/apobind_mixed_smoke_manifest6_20260805_164918`
published 59/59 samples with zero failures: 16 RAW-preserved, 16 unique
recovery, 16 stereo recovery and 11 repair11. Its post-build audit reported
`coflowdock-aidocking-v2-manifest-6` and no explicit-H failures. This closes the
mixed-source AIDocking promotion gate; it does not yet validate a full build or
PT V2 publication.

APObind official-CCD recovery is closed for the 2,936 historical recovery
candidates. Compiler-v5 repair passed 11/11 and the deterministic final merge
contains 2,883 authority-PASS rows and 53 fail-closed rows: 36 confirmed stereo
conflicts plus 17 unresolved cases. The first frozen APObind production
selection contained 10,534 rows. Its full publication attempt reused/published
10,514 sample directories but correctly withheld `root_manifest.json` because
20 ligand identities could not satisfy the lossless SDF serialization contract:
16 raised `IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED` and four reached
the equivalent post-write identity mismatch. This exposed a stale-selection
problem: that workspace had been frozen before the roundtrip admission gate was
added, and its workspace contract did not identify the selection protocol.

Apo2Mol has completed formal AIDocking V2 publication at
`Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105`: 24,590/24,590 selected
samples, zero worker timeouts/crashes, and a published `root_manifest.json`.
Its 11 explicit exclusions are one strict-invalid ligand, two multi-fragment
ligands and eight identities not losslessly representable by the current SDF
codec.

The APObind selection-revision repair is server-validated and formally
published.
`tools/revise_data_v2_production_selection.py` re-runs the current admission
gate, permits only a strict subset for an unpublished AIDocking root, archives
the parent workspace manifest and failed build report, and atomically points the
workspace at versioned replacement selection manifests. Revision 2 removed
exactly the 20 failed IDs, selected and published 10,514 samples, retained 7,138
machine-readable exclusions, and passed every final contract check with zero
worker timeout/crash. The published APObind root-manifest SHA256 is
`31d143f9ebb2385c00c02e2a771a76308112302b147a902bd349ac7649f81006`.
The builder now supplies the pre-serialization identity to the write gate and
no longer performs the same full-root verification twice in one build command.

The two AIDocking roots were subsequently published and are now the frozen
upstream inputs. The remaining Data V2 sequence is the PT-only sequence recorded
in the 2026-08-09 current boundary above. A scientific audit requires a PT root;
therefore the order is PT hardening, mixed PT smoke, full PT publication, then
the read-only full audit. Do not route back through RAW or rebuild AIDocking.

`tools/prepare_data_v2_production_workspace.py` owns the long-lived generic
freeze/move contract. `scripts/build_coflowdock_data_v2.py` now distinguishes
`--publication-scope audit` from `production`; the latter requires the frozen
in-root selection and authority manifests and cannot depend on `/outputs` or
`/tmp`. Exact historical server paths remain one-time launch inputs. Existing
legacy AIDocking/PT roots and checkpoints remain unchanged.

## 2026-08-05 APObind official-CCD stereo gate corrected; rerun required

The first real official-CCD compiler run
`apobind_fixed16_official_ccd_revalidation_20260805_094230` completed all 16
fixed samples. Fourteen passed the entire authority contract: exact entry and
CCD hashes, zero coordinate-mapping RMSD, agreement with the historical
RAW-to-CCD mapping, official-CCD strict sanitization, and official stereo
validation. Two samples (`1ado`, `1ajq`) failed before chemistry validation
because the old generic entry enumerator grouped repeated `_atom_site` rows
from alternate conformations into one pseudo-instance and reported
`ATOM_ID_AMBIGUITY`. The evidence archive SHA256 is
`3cb0644eb3fe489557d4c218e4a835dd6c54d01b2569bff8a9c102df546445b7`.
The all-pass policy correctly withheld `authority_manifest.jsonl`; that first
run was not a promotable authority root.

This failure is `RESOLVED_IN_CODE` by the compiler-local entry selector. It
now locks the historical `comp_id:auth_asym_id:auth_seq_id:insertion_code`
instance, treats each PDB model separately, and constructs each coordinate
candidate from shared blank-altloc atoms plus exactly one coherent nonblank
altloc. It never mixes A/B conformations atom by atom. RAW coordinates and the
unchanged 0.05 A gate still decide whether exactly one candidate is valid;
mapping, sanitize, stereo and all-pass contracts are unchanged.

The synchronized altloc repair was rerun on the same fixed16 manifest at
`apobind_fixed16_official_ccd_altlocfix_20260805_100415` and is `RUN_PASS`.
The evidence archive SHA256 is
`86be1cf990de249cbeac62d734d7cf4226b1d2e9dfcdc800a62e9e2fefadb407`;
`n_selected=16`, `n_pass=16`, `n_fail=0`, and the authority manifest contains
16 rows. All 16 rows report official-CCD strict sanitization, official stereo
validation, and agreement with the historical mapping. The two previously
failing samples now select coherent `model=1`, `alt=A` candidates with
0.0 A coordinate RMSD: `1ado` (`13P`) and `1ajq` (`SPA`). That historical run
used compiler contract
`coflowdock-apobind-official-ccd-authority-compiler-v2-model-altloc`;
the pinned CCD snapshot remains SHA256
`474b5c03cf8dcc1f6d4ebba4d331627c3cb4a31fe885b66f47dd48b28c396214`.
It closed the model/altloc defect, but the authority result now requires one
fresh run under the stereo-v3 contract described below. At that historical
point it did not authorize a full APObind AIDocking or PT build; the later
formal AIDocking publication supersedes only the AIDocking half of that gate.

The first bounded expansion at
`apobind_authority_expand256_altlocfix_20260805_102052` is fail-closed, not a
256-row promotion. Its summary reports `n_selected=256`, `n_pass=242`, and
`n_fail=14`, so no `authority_manifest.jsonl` was published. The 14 failures
were originally reported as official-CCD versus RAW-3D stereo mismatches:
atom-level R/S/opposite-or-unassigned observations and bond-level
E/Z/STEREONONE observations. There are no new
altloc/model ambiguity, coordinate RMSD, CCD sanitize, or generic execution
failures in this batch. The source bundle itself contains 256 entries and 251
CCD components. The archive was received without its `.sha256` sidecar; the
locally computed archive hash is
`c3b3fdea45c8f3f39b1894816a9129bc2bab512cb14212381182eeaf4f768365`.

Code review found a real semantic defect in the v2 stereo validator: it used
RDKit's legacy approximate CIP assignment and classified missing atom/bond
perception (`UNASSIGNED`/`STEREONONE`) as a contradiction. Compiler v3 now
uses `rdCIPLabeler.AssignCIPLabels` and records the mutually distinct
dispositions `PASS`, `CONFLICT`, and `UNRESOLVED`. Both non-PASS dispositions
remain fail-closed; this repair does not weaken publication.

The v3 fixed16 rerun passed `16/16`; its same-manifest expansion256 produced
`244 PASS / 9 CONFLICT / 3 UNRESOLVED`.  Those bounded reruns close the v3
stereo-validator gate but do not characterize the complete APObind recovery
set. Compiler v4 now admits exactly two historically evidenced recovery
classes: 2,306 `RECOVERABLE_UNIQUE` rows and the 630 P0.5 rows with
`CCD_AND_3D_AGREE_RAW_TAG_UNTRUSTED`, preserving distinct ligand-decision
statuses. The 24-worker full run subsequently covered all 2,936 candidates and
published 2,872 (`2,257` unique + `615` P0.5 stereo-validated), with 36 stereo
conflicts, 12 unresolved stereo rows and 16 other failures. Evidence hashes,
row coverage and ID partitioning passed.

Review of those 16 failures found 11 compiler-contract artifacts: six legacy
PDB-to-official-mmCIF byte-hash comparisons and five cross-representation CCD
integer-position comparisons. Compiler v5 now validates stable entry identity
and rebuilds the official atom mapping independently, records both source
hashes and legacy-position diagnostics, and reports partial publication as
`PASS_WITH_EXCLUSIONS`. The immediate action is the bounded repair11 and
deterministic merge. The remaining five entry-instance failures stayed
unresolved at that point; full APObind AIDocking/PT publication was then blocked
until the merged disposition was verified. The later formal AIDocking result
supersedes this historical status.

## 2026-08-04 RAW -> AIDocking V2 manifest-5 implemented; authority/full-data gate pending

The project owner has frozen the generic RAW-to-AIDocking processing rule in
`06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md`.  In brief: immutable manifest-
selected RAW sources; strict single-record/component/chemistry/coordinate
audit; preserve strict-valid dataset chemistry without bond re-perception;
recover only strict-invalid chemistry through a unique dataset/entry instance
and fixed official CCD snapshot; retain experimental target XYZ from the
manifest-selected RAW ligand; generate model seeds independently; and publish
only the target protein polymer plus the selected target ligand unless an
auxiliary component is explicitly opted in and provenanced.

The AIDocking publisher is now `IMPLEMENTED` under
`coflowdock-aidocking-v2-manifest-5`. It preserves validated `raw_sample_id`
directory naming; discovers RAW roles through a registered dataset adapter;
publishes strict-valid RAW chemistry without an APObind-wide authority
requirement; requires verified authority only for strict-invalid recovery;
preserves RAW heavy-atom coordinate order and reversible mappings; rejects
multi-record SDFs; removes water/unrelated HETATM components from protein
artifacts by default; and records the ligand decision, protein input state and
docking capability. Recovered ligands additionally require an injective
artifact-to-RAW atom map; element identity and recovered target XYZ are checked
against the selected RAW SDF before publication. Authority recovery supplied
for a strict-valid RAW ligand is rejected rather than silently replacing its
chemistry. The CLI and library default to
24 sample workers and emit bounded progress. Local targeted contract tests pass.

The first real manifest-5 server smoke at
`aidocking_v5_apo2mol_real16_smoke_20260804_231334` is now `RUN_PASS`:
16/16 selected Apo2Mol samples published, 0 failures, 80/80 artifacts verified,
all sample directories retained their exact `raw_sample_id`, all ligand
decisions were `RAW_PRESERVED_STRICT_VALID`, and an independent replay measured
0 A maximum error between published target coordinates and mapped RAW ligand
coordinates. The evidence archive SHA256 is
`76e5421a164c132b5341664fa456fa83267f0cff857531cf81b264bdcd1cea3f`.
The selected protein files contained no water or non-protein HETATM records, so
real-data component removal prevalence remains unmeasured by this fixed16 run;
the removal behavior is covered only by current deterministic tests.

The subsequent full read-only Apo2Mol audit at
`data_v2_apo2mol_full_strict_audit_20260804_232543` is also `RUN_PASS` for the
candidate audit: 24,601 RAW directories were processed with 24 workers and no
timeouts; 24,600 were `STRICT_OK` and exactly one,
`7t36__1__1.A__1.B`, was `LAX_ONLY`. The machine closure matches the historical
`24,601 / 24,600 / 1` counts. This is still candidate evidence, not a
production keep/exclude manifest; the one LAX_ONLY sample must be explicitly
traced and then excluded or separately recovered before any full publication.

The current decision is to exclude `7t36__1__1.A__1.B` from the Apo2Mol
production selection because the owner chose not to add a one-off chemistry
recovery path. Its RAW directory remains untouched. Apo2Mol full AIDocking
publication is intentionally deferred; the active next workstream is APObind
official entry/CCD authority revalidation.

The same adapter contract supports future datasets without adding publisher
branches. A dataset with apo+holo declares `FLEXIBLE_APO_TO_HOLO`; a dataset
with only holo declares `RIGID_HOLO_RECEPTOR`, publishes `input/holo.pdb`, and
has no protein target. The current PT V2 profile intentionally rejects the
latter rather than fabricating protein-flexibility supervision.

Two promotion gaps remain. First, the repaired APObind official-CCD compiler
must pass the same server fixed16 all-pass gate and then a bounded expansion.
Second, PT V2 remains
manifest-4 and internally canonicalizes ligand atom order; the manifest-5 RAW
order mapping has not yet been promoted through the PT topology/index contract.
Therefore this is executable bounded AIDocking code, not authorization for a
full APObind recovery build or a new training-data swap.

The APObind historical evidence closure at
`/home/dataset-local/data_local/wuzheyu/outputs/apobind_historical_evidence_closure_20260804_212605`
machine-closed the raw-apo counts `13,139 / 5,486 / 2,306 / 825` and the P0.5
split `630 / 161 / 34`, with 7,522 structure paths present and hash-matched.
The Apo2Mol full read-only strict audit subsequently closed its historical
`24,601 / 24,600 / 1` counts; the lone `7t36__1__1.A__1.B` LAX_ONLY sample is
excluded from the current selection and RAW remains untouched.

The first APObind official-source preparation smoke is now technically
`RUN_PASS` at
`/home/dataset-local/data_local/wuzheyu/outputs/apobind_authority_smoke16_20260804_233705`:
16 deterministic `RECOVERABLE_UNIQUE` rows from the 7,522-row P0 table, 16
unique entry mmCIF files, all 16 reused from the existing verified server
cache, and 24 CCD component blocks extracted from the pinned official snapshot
`474b5c03cf8dcc1f6d4ebba4d331627c3cb4a31fe885b66f47dd48b28c396214`.
The evidence archive SHA256 is
`70c2bd556647090e0a6fd02f9cd8a73a7298d558d6193e5adc225c36f7c6ae69`.
The selection did not yet apply the raw-apo eligibility column, so this smoke
proves source-bundle preparation and hash binding only; it is not the formal
2,306-row raw-apo recovery smoke. It also does not prove that each historical
`component_code` and atom mapping revalidates against the official CCD, and it
is not a production authority manifest.
The next data-evidence gate is the official CCD revalidator/compiler on this
fixed16 bundle, followed by expansion to the explicitly eligible recovery
candidates; at that historical point no full APObind AIDocking/PT build was
authorized. The later formal AIDocking result supersedes the AIDocking status.

The corrected raw-apo-filtered source smoke at
`/home/dataset-local/data_local/wuzheyu/outputs/apobind_authority_rawapo_smoke16_20260804_234348`
is also `RUN_PASS`: the closure has exactly 2,306 raw-apo
`RECOVERABLE_UNIQUE` rows, 2,301 have cached `.cif.gz` entries, and 5 are
PDB-or-missing fallbacks. The fixed smoke selected 16 of the 2,301 mmCIF
rows; all 16 entry files were reused and validated, and the same pinned CCD
snapshot was accepted. Its archive SHA256 is
`aaa729c77718acfd87dcd5c0628bc89492797c2283a9761ec40d36af552da633`.
This closes the source-selection denominator and cache reuse, but still does
not revalidate official CCD chemistry or publish APObind authority rows.

The subsequent full raw filesystem inventory
`apobind_raw_full_inventory_20260804_235154` independently confirmed 17,652
sample directories, 13,139 unique files matching the frozen raw-apo rule,
4,513 without such a raw-apo file, zero ambiguity, and one unique SDF per
sample; its archive SHA256 is
`c0fe1247eb06274f32084c9248e66bbe2acc65576efa07d9b15ccdf74818e342`.
The inventory's `holo_unique=0` field is not a valid dataset conclusion: it
searched for the nonexistent `_holo.pdb` suffix. APObind's published raw
layout uses `_protein.pdb` for the original holo protein,
`_protein_nowat.pdb` for the water-stripped holo derivative, and
`_apo_added.pdb` for the completed apo derivative. A corrected role
reclassification is required before using holo counts.

That corrected reclassification is now `RUN_PASS` at
`apobind_role_reclassification_20260805_090846`: all 17,652 samples have one
`_protein.pdb` and one `_ligand.sdf`; 13,139 have one `_apo.pdb` and one
`_apo_added.pdb`; 4,513 have neither; 16,610 have `_protein_nowat.pdb`, while
1,042 use the explicit fallback to `_protein.pdb`. There are no role
ambiguities or unclassified files. The evidence archive SHA256 is
`a86f1456526b9e80d528c3c317090c7a97f31d97e1c408e96df378fff9645565`.

The fixed16 authority-input preflight at
`/home/dataset-local/data_local/wuzheyu/outputs/apobind_fixed16_authority_input_audit_20260805_091238`
is `RUN_PASS`: 16/16 raw ligand sources, entry hashes, CCD component files,
and mapping JSON payloads are present and readable. Its archive SHA256 is
`7269f116f8324673c137a457e9b678946d5348228793cddbf7fe698e539c5a9f`.
This is an input-completeness gate only; it does not prove mapping
bijectivity, chemistry equivalence, stereo compatibility, or strict
sanitization. The next gate is the official CCD revalidator on these 16 rows.

The opt-in official-CCD revalidator/compiler is now `IMPLEMENTED` as
`tools/compile_apobind_official_ccd_authority.py`, backed by
`multiflowdock/data_v2/apobind_authority.py`. It treats the historical
Boltz-derived RAW-to-CCD list only as a candidate: it independently identifies
one official entry non-polymer instance from element-compatible RAW coordinates,
rebuilds the heavy-atom graph from the pinned CCD atom/bond/charge fields,
requires strict RDKit sanitization, checks CCD atom/bond stereo against the RAW
3D target, and requires the old mapping to agree with the official mapping.
Only then does it publish recovered identity/target SDFs plus a loader-valid
authority JSONL; the authority manifest is published last and is absent when a
fixed sample fails under the default all-pass policy. Local Python-3 syntax
compilation is `RUN_PASS`. The earlier server execution proved 14 complete
rows and exposed the alternate-conformation defect recorded above; the
repaired compiler and its coherent-altloc regression test then required a fresh
fixed16 server rerun. At that historical point implementation alone did not
authorize a full APObind AIDocking/PT build; the later formal AIDocking result
supersedes the AIDocking status.

## 2026-08-04 Independent Data/Torsion/Protein Reaudit Reconciliation

Three independent web-GPT reports were checked against the integrated source.
The following defects were reproduced and are now `RESOLVED_IN_CODE`, while
server/full-manifest validation remains pending:

- Manifest-4 first rejected multi-record SDFs, physically rewrote holo target
  coordinates into canonical identity order, and bound every sample manifest
  hash into the root index. Manifest-5 supersedes that atom-order choice by
  retaining the validated RAW heavy-atom coordinate order plus reversible maps.
- APObind authority rows now require explicit entry/entity/asym/component,
  entry-mmCIF, CCD, mapping and decision evidence. The declared evidence UID
  is recomputed from the exact source hashes; a manually invented nonmatching
  digest is rejected. This is tamper evidence, not a substitute for the
  bounded real-data CCD authority audit.
- PT V2 manifests use contract `coflowdock-pt-v2-manifest-4`; root semantic
  metadata, fixed-selection/authority hashes, producer versions and the PT ESM
  protocol are bound into recomputable root build UIDs. The loader
  rejects unknown/duplicate artifacts, path/visibility mismatches and sample
  manifest rewrites. Strict `input_only` returns pure INPUT data. Legacy
  crystal/projection placeholders exist only behind an explicit adapter.
- the model-visible bond-edge rotatable bit is rebuilt from the validated
  Torsion V2 action set. Strict V2 reachability replaces the legacy projector;
  its published reachable coordinates are Kabsch-aligned into the apo/target
  frame. Topology, seed, target and path geometry masks are kept distinct and
  combined with AND semantics.
- apo/holo chain assignment is injective; duplicate residue targets fail the
  PT gate. Alternate locations are selected once per residue, target-side
  symmetric atom names follow the official AlphaFold ambiguous-renaming set,
  and v0.5/collate zero masks no longer fail open through OR/value-based
  fallback. PT V2 also publishes the flattened all-residue chi endpoint
  fields consumed by the existing auxiliary loss.

This is a schema/data-contract migration, not a training continuation. Legacy
PT roots and the currently running Static line are unchanged. AIDocking roots
older than manifest-5 and PT roots older than manifest-4 are rejected by their
current strict paths and must be rebuilt into fresh immutable roots. Model
tensor shapes are unchanged by this hardening;
using rebuilt V2 data still requires a new run and weights-only initialization
with fresh optimizer/scaler because the input/target distribution changed.

Not promoted by this audit: full-data APObind authority recovery, prevalence
of legacy rotor defects, stable-core gauge choice, modified-residue/HETATM
policy, missing-region capability, peptide-continuous protein integration, or
Dynamic V2 torsion corruption/inference. These remain fixed-manifest or
full-DOF promotion gates.

Manifest-v4 additionally fixes the physical sample-directory contract. V1
caches and blacklists use `raw_sample_id`; early V2 roots instead used the
64-character `sample_uid` digest as the directory name. New AIDocking/PT V2
roots now publish `samples/<raw_sample_id>/` and bind `sample_directory` into
both sample and root manifests while retaining cryptographic `sample_uid` as
the immutable semantic identity. Unsafe path components fail closed. Existing
V2 roots are not renamed in place.

The read-only `tools/audit_data_v2_scientific_contract.py` now measures the
remaining fixed-manifest gates without changing PT: ligand torsion
canonical-to-holo reachability; frame/chi target coverage; CA, full-atom
frame-only, and frame-then-chi oracle replay; apo/holo/oracle peptide C-N
continuity; missing-residue segments; stable-core fallback distribution; and
INPUT/TARGET ligand/protein atom-order and mask consistency. It defaults to at
most 24 CPU workers and publishes hashed evidence to a new output directory.
It does not convert diagnostic thresholds into automatic sample exclusion.

The follow-up audits also reproduced server-entry problems that are now
`RESOLVED_IN_CODE`: APObind PASS authority filtering occurs before `--limit`;
fixed raw-sample manifests are supported; the end-to-end smoke no longer
expects strict input-only placeholders; recovery binds RAW/selection/authority
and ESM inputs; and loader fixtures use artifact-specific sidecar ownership.
RAW discovery now follows the frozen dataset layout: Apo2Mol sample identity is
the stable single-ligand slot rather than an SDF filename, while APObind prefers
`<ID>_protein_nowat.pdb` then `<ID>_protein.pdb` and never substitutes
`apo_added` for `<ID>_apo.pdb`.

The first full synthetic server contract smoke on 2026-08-04 published its
AIDocking V2 sample successfully but stopped before PT V2 publication.  It
reproduced two additional data-path defects that are now
`RESOLVED_AND_SERVER_SMOKE_VERIFIED`: private protein-builder sidecars
containing numpy arrays were incorrectly reopened with
`torch.load(weights_only=True)`, and a hand-written H-bond-acceptor SMARTS was
invalid under the server RDKit and silently produced all-zero acceptor flags.
PT V2 now uses `weights_only=False` only for files just created inside the
private per-sample staging directory, then converts and republishes them in the
weights-only-safe tensor/scalar subset.  Ligand donor/acceptor flags now use
RDKit's import-time-compiled Lipinski definitions.
The subsequent 17:42 rerun passed both repairs and reached supervised strict
loading, where it exposed duplicate INPUT/TARGET ownership of
`ligand_identity_uid` and `ligand_atom_order_uid`.  This is also
`RESOLVED_AND_SERVER_SMOKE_VERIFIED`: target artifacts now publish explicit
`target_ligand_*` fields, the builder checks target atom order against the
canonical INPUT order, and the loader verifies those target fields against the
sample manifest before merging.  The loader collision guard remains strict;
identically valued INPUT/TARGET keys are not silently accepted.

The fresh 17:46 server rerun completed the complete synthetic contract with
`status=PASS`: AIDocking and PT each published one immutable sample with zero
failures; input-only opened zero target artifacts; supervised loading opened
exactly three target artifacts; current cache/collate compatibility passed;
and tampered target/root-index probes were rejected.  Evidence archive SHA256:
`bf3b8e6a4020a29b79445eb37c9b9cab8f2690dd21955ec883d4b21a2728da47`.
This promotes the synthetic runtime contract only.  Real Apo2Mol/APObind
failure rates and scientific data quality remain fixed-manifest gates.

The first real Apo2Mol fixed-manifest build (`n=16`) subsequently published
all 16 AIDocking V2 samples but only 10 PT V2 samples; the PT root correctly
remained unpublished.  All six failures were reproduced as one target-side
apo/holo residue-mapping defect, not six bad samples: a few coincidental
same-number/same-type residues reserved the only holo chain before the
unresolved apo chain could enter sequence assignment.  The mapper now commits
and reserves only an exact chain meeting the 80% coverage contract; partial
exact matches on unresolved chains are replaced by the selected injective
sequence mapping.  Read-only replay on the six archived real pairs recovered
99.04--100% mapping coverage with zero duplicate holo residues.  The fresh
server run `data_v2_apo2mol_real16_mappingfix_20260804_181124` then published
and strictly verified 16/16 AIDocking samples and 16/16 PT samples with zero
failures; input-only verified all 16 while opening zero target artifacts.
Status is `RESOLVED_AND_SERVER_FIXED16_VERIFIED`.
The failed evidence archive SHA256 is
`d56e0f326f68c8fad00d4c18a60b4c611626eb3d0891733021c52b563b6da1da`.
The successful evidence archive SHA256 is
`3cbe12e41e82d3fd9419a9a7cb87f8e9ec936ce3a346c1dd09950bcadd4ddb46`.
Independent archive review rehashed all 32 sample manifests and all 224
artifacts successfully, with identical AIDocking/PT sample UID sets.  This
promotes the bounded real fixed16 execution gate, not full-data success rates
or scientific-quality distributions.

Stable-core fallback mode is now recorded as `THRESHOLD_NONPOCKET`,
`ALL_NONPOCKET_FALLBACK`, or `ALL_COMMON_FALLBACK`, with explicit validity.
This repair does not yet change frame-loss masks: fixed-manifest frequency and
replay evidence must be measured first. Input artifact provenance also remains
coupled to the combined sample snapshot at lineage level; strict loader tensors
and visibility are target-free, so this is provenance hardening rather than a
demonstrated forward label leak.

## 2026-08-03 Data/Torsion/Protein V2 implementation state

The three audited candidate workstreams have now been integrated into one
project-owned implementation. The executable entry point is
`scripts/build_coflowdock_data_v2.py`:

```text
RAW
-> physically split AIDocking V2 INPUT/TARGET artifacts
-> validated ligand identity + canonical RDKit seed + Torsion V2 actions
-> apo protein graph/atom/chi topology + apo ESM input
-> target-only apo/holo alignment, crystal pose and CoFlow supervision
-> manifest-last PT V2 publication
-> explicit input_only or supervised strict loader
-> current PackedBatch compatibility layer
```

`IMPLEMENTED` does not yet mean full-data promoted. Local compile and
AIDocking synthetic runs pass, including non-ASCII paths and explicit APObind
authority. The complete PT/loader/PackedBatch smoke requires the server
environment containing PyTorch, RDKit, fair-esm and the frozen ESM checkpoint;
run `tools/check_data_v2_end_to_end_contract.py` before any full build. Formal
full-data production remains gated on that smoke plus real Apo2Mol/APObind
failure counts. Existing PT roots are never overwritten and no active run may
change its data contract mid-run.

Stable implementation decisions are now:

- `sample_uid`, `source_snapshot_uid`, `artifact_uid` and `build_uid` are
  distinct. Artifact hashes, dependency UIDs and root sample indexes are
  verified at load time.
- AIDocking V2 physically separates `input/apo.pdb` and
  `input/ligand_identity.sdf` from holo/target files. APObind requires an
  explicit authority row for component identity, identity SDF, apo PDB, holo
  PDB and holo ligand target; filename or HETATM guessing is forbidden.
- PT V2 INPUT uses one canonical ligand conformer: the lowest energy member
  among converged conformers under a pinned AddHs -> ETKDGv3 -> MMFF94s/UFF ->
  RemoveHs protocol. Energy, force field, protocol signature, conformer UID and
  XYZ hash are persisted. This is a protocol minimum, not a global energy
  minimum claim.
- Torsion V2 owns the ordered bond, rotating group, quad, parent/depth/apply
  order and action/topology UIDs. Legacy tensor aliases are derived only from
  the validated V2 payload so current Dynamic code can consume the same action
  set during migration.
- apo ESM is a required INPUT artifact. The frozen checkpoint content hash is
  part of PT provenance; silent zero-ESM fallback is forbidden.
- the compatibility-named lowrank/domain-like coarse response path is deleted
  from active model/config/loss/runtime contracts. Full-residue frame,
  all-residue chi and Dynamic anchor remain. Old Dynamic checkpoints permit
  only shape-safe model-weight migration with fresh optimizer/scaler; exact
  resume is forbidden. The narrow Static-only migration exception is explicit.
- `input_only` loading opens and hashes INPUT artifacts only. It never opens a
  TARGET artifact and does not inject target-named fields. A caller that must
  use the legacy PackedBatch API can opt into a separate compatibility adapter
  that adds seed-valued placeholders with mask zero and explicit non-target
  semantics.

The cross-workstream evidence and unresolved full-data questions remain in
`CoFlowDock_V2_Prebuild_Audit_Ledger.md`. Terminal Affinity/NCI data stays a
separate scorer contract and is not silently mixed into this generator profile.

## 2026-08-02 Anchor-Free Static Trunk V6 Residue Recovery

`IMPLEMENTED`, not yet `TRAINED`: the current source replaces the Static
pocket-center Anchor output/loss contract with direct residue-pocket recovery.
The forward remains apo/seed-only and preserves the existing ligand-atom x
residue representative-distance targets. Its canonical flow is now:

```text
Global full A x R distogram -> whole-protein route_logits_res
-> label-free Broad residues -> complete Broad Pairformer A x R
-> selected Sparse refinement -> overwrite selected pairs into Final Broad
-> deterministic ligand-atom pooling -> local_pocket_logits_res (Broad only)
-> Global fallback + Broad local overwrite -> final_pocket_logits_res
```

Holo-aligned ligand/protein heavy atoms are used only after forward to define
loss/metrics: `<4.5 A` core, `<6 A` pocket positive, `6-10 A` shell, and
`>=10 A` far. New explicit objectives are whole-protein residue retrieval,
Broad-local residue ranking, and Broad-local balanced calibration. No new
learned pocket head and no PT/cache field were added.
The canonical server materialization reports 51.871M Static Trunk parameters;
V6 is identical to V5 in parameter count. The contract guard is 50-54M; the
older 35-48M bound was stale and rejected the already-trained V5 capacity.

The output contract now names score semantics explicitly:

```text
route_logits_res               whole-protein Global retrieval score
local_pocket_logits_res        PF/Sparse score; valid only inside Broad
final_pocket_logits_res        whole-protein Global fallback + Broad local overwrite
pocket_logits_res              compatibility alias of final_pocket_logits_res
```

The local rank/calibration losses consume the Broad-only local score. They are
joint objectives, so their gradients may still reach Global representations
through Pairformer/Sparse inputs. No detach is applied without a measured
gradient-conflict or geometry-regression experiment.

V5 -> V6 is a weights-only, fresh-optimizer/scaler migration in a new output
directory, not exact resume. All `static_trunk.*` tensors are reusable because
the readout is deterministic and adds no parameters. The initial loss weights
in `configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml` are a
conservative probe, not promoted hyperparameters.

The maintained launch entry is
`scripts/launch_static_v6_anchorfree_smoke_to_full.py`: it runs the complete
V6 contract preflight, performs a 200-optimizer-update migration smoke, gates
on finite/active residue-pocket metrics, and only then starts ten natural
DataLoader epochs (`steps_per_epoch=0`) in a fresh formal output directory.
The smoke and formal phase each reset optimizer/scaler/counters; the smoke is
not counted as a formal epoch.

Current execution boundary: V6 supports `static_trunk_only=1`. Fusion/Dynamic/
Decoder/terminal-scorer integration is intentionally not repaired in this
change. `StaticTrunkFusion` still expects the retired Static Anchor tensors;
non-static execution now fails explicitly. PT graph Anchor fields and Dynamic
Anchor machinery remain untouched for later design. This is a recorded
`FULL_DOF_PROMOTION_BLOCKER`, not a blocker for V6 Static-only training.

## 2026-08-02 Static V6 Pocket-Residue Metric Contract

`IMPLEMENTED`, server result still `HYPOTHESIS_REQUIRING_EXPERIMENT`: the
post-forward observer uses minimum holo ligand-heavy-atom to mapped
protein-heavy-atom distance per residue: `<4.5 A` core, `<6 A` positive,
`6-10 A` shell, and `>=10 A` far. It never supplies a forward mask, edge,
Broad set, Sparse pair, or score.

AP and Top-K now have two explicit semantics. `exact` evaluates positive
against every other mapped residue, so selecting shell lowers precision.
`strict` evaluates positive against far and excludes shell completely. Route,
Final whole-protein, and Broad-only Local AP are recorded separately. A
nonfinite Route/Final or valid-Broad Local score increments
`static_pocket_nonfinite_score_n` and the complex is excluded from score
aggregation; `_average_precision()` also fails closed on NaN/Inf.

Coverage quality is not represented by best-positive gap alone. Logs retain
that historical alias but additionally report best, worst, P10, P25, and P50
positive score minus far maximum. Broad recall must always be read with Broad
residue count and final precision. The V6 DDP reducer uses fixed raw keys, and
its contract test has been migrated away from retired Anchor/recycle fields.

This metric hardening adds no parameter, distance target, PT/cache field, or
forward label dependency. It changes the Python output/diagnostic contract, so
V6 code and its tests must be synchronized together before server smoke.

The 2026-08-03 Sparse pocket observer now reports, per heavy-atom-evaluable
complex, the selected Sparse pair count, the number of unique selected protein
residues, how many of those are `<6 A` heavy-atom pocket residues, pocket
precision/recall, and the fraction of selected pairs attached to a true pocket
residue. Sparse-specific residue/pair mapping coverage is recorded separately,
so unmapped residues are not silently treated as negatives. These counters are
post-forward diagnostics in the existing fixed-key DDP reduction; they do not
change Sparse selection, recycle, loss, optimizer, or checkpoint tensors.

## 2026-07-31 Static V5 Rank-1 Stage-3A Boundary

The clean two-root RDKit-minimum-energy Static V5 line has produced the
server-side source checkpoint
`static_trunk_v5_rdkitmin_clean2root_2gpu23_accum2_lrHalf_timed_from_run4_to_E10_run1/ckpt_interrupt_E5_S72629.pt`.
This workspace cannot load that server checkpoint directly; its identity and
stage are taken from the user-provided run artifacts and path.

`IMPLEMENTED`, not yet `TRAINED`: a checkpoint-compatible Rank-1 Stage-3A loss
now directly compares the highest-scoring good anchor (`DCC < 6 A`) against the
highest-scoring non-good anchor (`DCC >= 6 A`) with a smooth margin. This fixes
the semantic gap in the legacy rank objective, which aggregated all good
anchors with `logsumexp` and only competed against anchors farther than 10 A.
The new loss has a no-op default (`w_static_top1_rank=0`), changes no model head
or state-dict shape, and never enters Static forward or candidate selection.

The next action is a new-output, model-only warm start from the named checkpoint
for a 1,000-optimizer-update Stage-3A smoke. Optimizer, scaler, epoch, and step
counters must reset. Geometry remains active as preservation supervision:
`w_static_distance=0.50`, with Pairformer/Sparse nested weights both `0.25`;
route/center/legacy-rank/Top1-rank weights are `0.08/0.02/0.01/0.15`.
Promotion requires higher Top-1/good-vs-wrong gap without material regression
in Top-10, broad/PF support, or Global/PF/Sparse distance quality.

## 2026-07-29 Static Ligand Seed Migration Boundary

The previous graph-seed V5 job was manually stopped. It is now the retained
matched baseline; no Static job is currently authorized to resume in that
output directory with a changed seed source.

`IMPLEMENTED`: the RDKit torsion stage can now publish a synchronized
`ligand_rdkit_min_energy_sidecar.pt` from the same in-memory pool and selected
finite-energy minimum as its torsion sibling. Dataset/collate/model forwarding
keep `static_lig_atom_pos_seed` separate from legacy
`lig_atom_pos_seed`; no model parameters or state-dict shapes changed.

The four-root source audit found all 37,730 original ligand SDF paths, but the
subsequent full chemistry audit established a stricter boundary. Both recovered
roots are systematically invalid for RDKit clean-seed construction:
1,235/1,235 Apo2Mol-recovered and 5,123/5,123 APObind-recovered samples fail
both source-SDF and graph-chemistry sanitization with neutral tetravalent
nitrogen (`AtomValenceException`). These 6,358 samples must not be repaired by
guessing `N+`, and crystal geometry must not be promoted as a clean seed.

Therefore the current RDKit minimum-energy Static seed production set contains
only the two clean roots: 23,365 Apo2Mol plus 8,007 APObind, total 31,372.
The recovered roots remain historical/legacy graph and torsion data, but are
excluded from this clean-seed training line until their upstream chemical
identity and graph caches are rebuilt. The old `rdkit_torsion_sidecar.pt`
remains immutable. The clean roots receive a new
`rdkit_min_energy_seed_pool_v1.pt` plus
`ligand_rdkit_min_energy_sidecar.pt` generated in one call. Input coordinates
are removed before ETKDG; MMFF is used when available and otherwise UFF is
selected for the whole molecule, never mixed within a pool.

The initial parallel build produced 29,274 valid canonical seeds and exposed a
confirmed contract bug affecting 1,892 additional samples: construction used a
`5e-4` rad canonical-XYZ/pool theta consistency bound, while publication
revalidated the same pair at `1e-5` rad. Both paths now use the shared
`CANONICAL_THETA_CONSISTENCY_TOL_RAD=5e-4`. This is a data-contract repair, not
a model/loss/state-dict change. The targeted 40-worker rebuild subsequently
recovered all 1,892/1,892 pairs; every worker returned zero, the complete
cross-file audit passed, and SHA256 comparison confirmed that all 1,892
historical `rdkit_torsion_sidecar.pt` files were unchanged. The two clean roots
now contain 31,166 valid canonical seeds: 23,226/23,365 Apo2Mol and
7,940/8,007 APObind. The remaining 206 samples stay excluded: 87 exceed the
original `5e-4` bound, 105 generated no ETKDG conformer, 6 lacked a finite
comparable energy, and 8 have non-one-hot graph bond types.

`TRAINED`: not yet established for the new seed distribution. The stopped V5
graph-seed checkpoint remains a baseline and may only be evaluated with its
original source. The new clean source is enabled only by the explicit
`train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml` overlay in a new
output directory. It is a weights-only warm start with optimizer/scaler reset,
not an exact resume. Its Top-1/DCC effect requires a matched experiment.

## 2026-07-27 Canonical Read-Only Audit Revision

This section supersedes older “current action” passages below. Historical
torsion/V3/fixed-100 material remains provenance, not the active run.

### Latest completed/stopped graph-seed run and architecture

The latest available `run_config_detailed.json`, `run.log`, `metrics.jsonl`,
and checkpoint metadata identify the stopped baseline phase as **Static Trunk
V5 static-only long training**. The static-only fast path froze all non-Trunk
parameters and bypasses FM/flex/torsion, Dynamic Backbone, Fusion/Adapter,
Local Interface Builder, and Strict Decoder execution. Terminal Affinity and
Terminal NCI are separate scorer lines and were also inactive.

```mermaid
flowchart LR
  A["apo protein"] --> I["shared intra recycle x3"]
  L["ligand graph + seed internal invariants"] --> I
  I --> G["full A x R global distogram"]
  G --> M["Global Factorized Pair Mixer"]
  M --> R["Global Belief Recycle x3"]
  R --> D["distogram-derived residue/anchor route"]
  D --> B["predicted broad pocket"]
  B --> P["dense pocket-local Pairformer x6"]
  P --> S["confidence/diversity sparse refinement"]
  S --> C["final canonical S_lig/S_res/S_anchor/Z_lr/distogram"]
  C -. "later, inactive in static-only run" .-> F["Fusion/Adapter"]
  F -.-> X["Dynamic Backbone reads x_t,t"]
  X -.-> Q["learned p_anchor/p_res"]
  Q -.-> J["rule-built current interface/action masks"]
  J -.-> E["Strict Decoder velocities"]
  E -.-> K["iterative coordinate integration"]
```

Only final-pass canonical outputs may be consumed downstream. Static forward
may read apo protein, ligand graph/chemistry, and seed-ligand internal
invariants. It may not read holo coordinates, true-pocket labels, current
`x_t`, time, or seed-ligand relative apo-frame position/orientation.

### Status semantics

| Object | `IMPLEMENTED` | `TRAINED` evidence | `CLOSED_LOOP_USED` | Boundary |
|---|---:|---:|---:|---|
| Static V5 global distogram / route / Pairformer / sparse canonical output | yes | yes, stopped graph-seed baseline | later consumed after promotion | clean-seed distribution not trained yet |
| Dynamic `p_anchor` / `p_res` | yes | historical locator evidence; not current run | recomputed in iterative tool | learned routing |
| Ligand translation / rotation / RDKit torsion V3 | yes | historical nonzero loss/gradient evidence | yes | generator |
| Local protein `chi_dot` | yes | historical nonzero loss/gradient evidence | yes | rule-selected local action |
| Residue-frame translation / rotation | yes | historical nonzero loss/gradient evidence | yes, scope-limited | generator |
| All-residue chi proposal | yes | historical loss evidence | **no** | `FULL_DOF_PROMOTION_BLOCKER` |
| Domain-like coarse response translation / rotation | yes | historical loss evidence | **no** | `FULL_DOF_PROMOTION_BLOCKER` |
| True shared low-rank/domain decomposition | no | no | no | `PLANNED_ONLY` |
| RL/MART-AWFM controller | no | no | no | `PLANNED_ONLY` |

`local_res` is a high-resolution context set, not automatically the protein
action set. `p_anchor` and `p_res` are learned Dynamic Backbone beliefs.
`chi_enable_mask` is not a Backbone output: it is constructed from current-pose
ligand-protein distance rules and chi topology. Residue-frame heads emit
per-residue proposals, but inference applies only the configured
`protein_frame_apply_scope`; context, output, supervised, and coordinate-moved
sets must be reported separately. There is no learned move/not-move gate in
the strict protein path. A stable core may be manually frozen, but blind
evaluation must not derive that mask from holo information.

### Revised issue classification

| Class | Confirmed findings | Effect on stopped baseline / clean transition |
|---|---|---|
| `A. CURRENT_STATIC_TRAIN_BLOCKER` | No model/loss blocker confirmed. The clean run has a data-admission gate: all new seed pairs must build and pass full PT preflight. | The graph baseline remains valid; do not start clean training before the PT gate passes. |
| `B. CLOSED_LOOP_EVAL_BLOCKER` | The upper-bound/trace audit tool builds an incomplete temporary forward config and therefore omits Static ESM; blind stable-core may consume holo-derived masks; no canonical blind model-ranked sampler is established. | None: these paths are outside static-only forward/loss. |
| `C. FULL_DOF_PROMOTION_BLOCKER` | `res_chi_update_all` and domain-like coarse response updates are not written to coordinates; coarse/fullres double counting, local/all-res chi de-duplication, frame/chi order, peptide continuity, and protein Euler/Heun consistency are unresolved. | None: these heads/integrators are bypassed. |
| `D. CONTRACT_HARDENING` | Static-enabled inference must fail fast without apo residue positions rather than falling back to dynamic coordinates; `high_gate` scope currently behaves like `all`. | None unless entering those inference modes. |
| `E. HYPOTHESIS_REQUIRING_EXPERIMENT` | Sparse unmatched constant conditioning, 100% grad clipping, and center/rank competition are not established defects. | Do not intervene without the measurements below. |

The Static ESM omission is an inference train/eval mismatch, not a Static V5
training P0. Holo-derived stable-core is blind-evaluation label leakage, not a
static-only forward leak. Missing all-residue chi/domain-like integration
blocks a full-DOF claim, not the current Trunk long run.

`tools/infer_usfmdock_upperbound_trace_audit.py` is an upper-bound/trace audit
tool, not established canonical production inference. Its true-RMSD selection
may only be reported as an oracle upper bound. The repository audit found no
other multi-step model sampler that establishes blind model-ranked Top-1;
training/evaluation utilities that perform one-step or teacher-forced probes
are not substitutes.

### Required experiments before changing current optimization

Sparse-unmatched audit:

```text
matched versus unmatched sparse_condition norms
sparse_pair_adapter(zeros) norm
canonical outputs before versus after explicit unmatched masking
p_anchor / p_res / DOF changes
dependence of the old Fusion checkpoint on the unmatched constant
```

Optimization audit:

```text
per-loss and per-parameter-group pre-clip norms
cross-loss gradient cosine
AdamW update/weight ratio
controlled clipping A/B
center/rank ablation and cosine against distogram/route objectives
```

`grad_clip_fraction=100%` alone does not prove failure to learn. Center and
ranking are explicit all-on targets; treat them as potentially competing
objectives only after measurement. Do not multiply by `sparse_match` before
the checkpoint-sensitive sparse audit.

### Protein integration design gate

Do not “simply wire” the currently unintegrated heads. Compare at least:

1. **Coarse-first residual hierarchy:** apply apo-derived shared coarse modes,
   then full-residue frame residuals, then all-residue chi and de-duplicated
   local chi residuals.
2. **Partitioned action scopes:** assign residues exclusively to
   coarse-only/fullres/local-chi action sets and blend only at boundaries.
3. **Joint constrained solve:** combine coarse and fullres proposals, project
   them through chain/peptide constraints, then apply de-duplicated chi.

Each candidate must specify coarse/fullres double-count prevention,
local/all-res chi de-duplication, frame/chi order, peptide continuity,
Euler/Heun predictor-corrector consistency, displacement caps, and an
apo-only stable-core rule. The preferred planned hierarchy is:

```text
apo graph shared low-frequency/coarse modes -> cooperative whole-protein response
fullres residue-frame residual             -> local deviations
all-residue chi proposal                   -> weak broad side-chain response
local chi residual                         -> pocket high-resolution adaptation
geometry projection/repair                 -> peptide continuity and valid bonds
```

This hierarchy is `PLANNED_ONLY`, not current behavior.

### Unique action chain

1. Finish V5 long training without changing its objectives.
2. Retain multiple epoch/step checkpoint candidates.
3. Evaluate a fixed heldout manifest: Global/PF/Sparse distogram CE and MAE,
   Top-1/Top-5 pocket hit, Top-1 DCC, recall20, bad-pocket fraction, and
   pass0-to-final recycle rescue/harm.
4. Select and freeze the best promoted V5 checkpoint.
5. Fix Static ESM inference.
6. Disable holo-derived stable-core masks in blind evaluation.
7. Fail fast on missing static apo inputs.
8. Establish canonical blind generation, confidence/ranking, and model-ranked
   Top-1 sampling; keep true-RMSD selection oracle-only.
9. Freeze Trunk and train Static Adapter/Fusion plus Dynamic Locator.
10. Validate `p_anchor`/`p_res`, `bb_*` context coverage, and dynamic
    rescue/harm relative to Static.
11. Choose and document a coarse/fullres/chi integration design.
12. Implement protein coordinate writeback and peptide-continuity safeguards.
13. Train predicted-pocket full-DOF refinement.
14. Perform small-LR end-to-end joint fine-tuning.
15. Recalibrate Terminal Affinity and Terminal NCI on generated near-terminal
    candidates.
16. Consider RL only after generator, confidence/ranking, and scorers are
    stable.

The next step is not immediate all-module unfreezing and not an audit-driven
change to Static clipping or loss weights.

## 2026-07-16 Handoff Intake Audit

The July 13 handoff reported the four-root torsion-v0.2 migration and V3 long
run. The July 16 handoff adds the completed fixed-100 all-DOF capacity test and
matched fixed-state evaluation. The local repository can verify the source and
config snapshot but cannot see the server cache roots, checkpoints, or run
logs. Keep the evidence levels explicit:

| Topic | Status | Current evidence / action |
|---|---|---|
| July 16 archive SHA256 | VERIFIED locally | `e8ce08486bdeea5af4f9a432b1dfaed9ed7d1ebf10e12ba857d19faba4e059e8` matches the handoff. |
| Builder emits v0.2 RDKit conventions | SYNCED | `build_coflowdock_all_pt.py` calls `build_rdkit_torsion_sidecar.py`; shared constants are in `torsion_geometry.py`. |
| Empty-valid `balanced_velocity` batch | SYNCED | Trainer accepts the mode when no valid torsion exists instead of raising an illegal-mode error. |
| Four v0.2 roots total 37,730 with zero overlap | UNVERIFIED locally | Handoff reports 23,365 / 8,007 / 1,235 / 5,123 and zero overlap. Recheck on the server before a four-root command. |
| Legacy four roots deleted | UNVERIFIED locally | Handoff reports deletion; do not use legacy paths. Confirm with the server filesystem. |
| V3 long5000 completed at global step about 818150 | UNVERIFIED locally | Handoff reports wrapper rc=0 and final `ckpt_epoch0.pt`; obtain checkpoint metadata/log pack before treating it as operationally verified. |
| Three-checkpoint probe improved through final | UNVERIFIED locally | Handoff reports 0.2653/0.3623/0.3732 sign flip and 0.868/0.747/0.733 antisymmetry error. Closed-loop rollout is still required. |
| Fixed-100 all-DOF diagnostic overlays | SYNCED | `configs/train_coflowdock_overfit100_all_dof.yaml` and `configs/train_coflowdock_overfit100_capacity_optim.yaml` are present. |
| Fixed-100 15,000-step run completed | RUN/HANDOFF evidence | Handoff reports 150 epochs, 100 fixed complexes, no OOM/non-finite/sample skip. Server checkpoints are not in this workspace. |
| Matched fixed-state comparison passed | RUN/HANDOFF evidence | Handoff reports `[FIXED_STATE_MATCH_PASS]` on 400 identical states per checkpoint at start/step5000/step15000. |
| Local chi capacity bottleneck | RUN/HANDOFF evidence | Matched local-chi loss changed `0.027264 -> 0.027337`; run a chi-only controlled audit before more joint capacity training. |
| Trainer silently converts legacy v0.1 during training | CONFLICT / rejected | Active target construction calls the strict v0.2 contract first. Legacy conversion is for offline migration/audit interpretation, not an accepted live-training fallback. |

Reported candidate checkpoint, pending server verification:

```text
/home/dataset-local/data_local/wuzheyu/outputs/
pocket_refine_torsionV3_long5000_from_step808700_2gpu23_run1/ckpt_epoch0.pt
```

Do not continue torsion-only training from sign-probe numbers alone. The V3
checkpoint is now provenance for the completed fixed-100 capacity branch; it
still has not been promoted by complete docking rollout metrics.

## Active Main Line

The active project is CoFlowDock v05 full-DOF flexible blind docking:

```text
apo protein + ligand SMILES/graph
-> online current-state decoy x_t
-> state-dependent multi-DOF velocity field
-> ligand translation / rotation / torsion
-> full-residue protein frame translation / rotation
-> K=4 low-rank/domain-like protein motion
-> all-residue and local side-chain chi response
-> weak NCI / interaction pair and geometry supervision
-> CoFlow / ColdBridge bridge staged for later continuation
-> holo-like complex
```

Old Stage6/RDKit-only, small-subset-only, and early local-pocket-only notes are
not the operational main line. They are useful only as historical evidence for
why the current rules exist.

## Historical July 16 Training Phase

The July 16 handoff reports that the fixed-100 oracle-pocket all-DOF branch
completed 15,000 updates and a strict matched fixed-state one-step comparison.
It establishes that several DOFs can learn, but does not establish closed-loop
docking improvement. The action chain recorded at that handoff was:

```text
chi-only controlled overfit/audit
-> standardize the closed-loop inference/evaluation CLI
-> matched small-scale rollout for V3 start / fixed100 step5000 / step15000
-> promote or reject checkpoints using ligand, protein, contact and stability metrics
-> return to predicted-pocket full-DOF training
```

This chain is superseded by the 2026-07-27 canonical action chain. Do not repeat
migration, the initial GPU smoke, corrective500, another
torsion-only long run, or the same fixed-100 joint continuation as the current
default action. The completed capacity branch is diagnostic evidence, not a
promoted generator checkpoint.

Current engineering decision:

```text
The main line is now pocket-guided inference and refinement.
Static Trunk + dynamic backbone p_anchor/p_res determine the pocket candidates
and pocket range.
Subsequent ligand starts are placed inside the selected predicted pocket and
trained/refined with pocket-local noise.
Do not keep training wrong/far-global ligand states as full-DOF relocation
targets.
```

The previous supervised generator line already included ligand translation/
rotation/torsion, protein full-residue frame motion, K=4 low-rank/domain-like
motion, all-residue chi, local pocket refinement, and weak NCI / interaction
geometry supervision. Its locator/refinement training stages are historical
provenance for the current rollout candidates. CoFlow `current_geom` target
semantics remain mandatory if CoFlow is reintroduced; the historical locator
phase did not activate online CoFlow decoys or the ColdBridge-CoFlow bridge.

Historical context: the generator line was previously paused at a torsion data
migration gate. The target audit confirmed that legacy RDKit torsion sidecars mixed a custom
crystal-angle convention with RDKit pool angles, while the trainer directly
subtracted the two. The graph torsion schema, rotating-group application, FM
velocity sign, and replay path passed on all 2092 audited torsions; the confirmed
defect is the sidecar angle semantics. New sidecars use
`rdkit_torsion_sidecar_v0.2` with RDKit signed dihedrals for both crystal and
pool angles. Training now rejects v0.1/unversioned sidecars; legacy conversion
belongs to offline migration/audit. This target bug was a high-probability
contributor to the plateau, not proven to be its sole cause.

The clean-root migration completed on 2026-07-11: 31,372/31,372 complexes
were written successfully to the two `_torsion_v02` roots, with exact graph and
sidecar count coverage and no failed rows. Metadata inspection found v0.2 /
RDKit convention on every output sidecar. There are 88 Apo2Mol and 53 APObind
`crystal_theta_fallback` sidecars; their copied legacy pool rows were converted
by the migration exception. Do not rerun migration. Both audits are complete:
legacy bad/fixed direction agreement was 0.5386 with 1.9298-rad wrapped MAE;
v0.2 crystal, pool, capped reconstruction, and target application contracts all
passed at 1.0 with zero invalid/non-finite torsions. At that stage, this evidence
permitted the clean-v0.2 causal diagnostic that preceded V3 corrective/long
training. That two-root rule is historical. The current four-root v0.2 state
and total 37,730 samples remain handoff-reported and locally unverified as shown
in the evidence table above.

Do not call the current run CoLDDT, Affinity, or RL training unless the actual
command/logs prove those stages are active. The old in-flow affinity prototype
and its generator CLI/YAML knobs have been removed. Affinity label parsing
remains available for coverage audits and the separate terminal scorer, but
project policy requires affinity to be treated as terminal / near-bound
candidate scoring, not as a dense label for arbitrary intermediate `x_t`
states. CoLDDT and RL remain paper method designs and future engineering
stages.

Governing pocket-guided design reference:

```text
CoFlowDock_pocket_guided_inference_and_refinement_training.md
```

This document supersedes the old intuition that full-DOF training should solve
arbitrary global ligand relocation. The intended loop is: Static Trunk proposes
top-K pockets, Backbone calibrates the selected pocket under the current start,
ligand starts are initialized inside that pocket, and the strict decoder
performs pocket-local full-DOF refinement.

Historical implemented R0 transition (completed before the torsion/V3 work):

```text
configs/train_coflowdock_pocket_refine_R0_oracle.yaml
pocket_refine_joint=1
pocket_refine_mode=oracle
pocket_locator_joint=0
```

R0 was a 500-1000 step smoke/diagnostic gate before the historical full-DOF
refinement runs. It used oracle-local pocket starts to isolate whether the strict decoder,
dynamic backbone, local residue context, local protein atom context, and
candidate interaction branch actually cover the native pocket refinement scope.
It must not be combined with `configs/train_coflowdock_joint_pocket_locator.yaml`
because `pocket_locator_joint=1` deliberately force-zeros full-DOF losses.
Primary R0 diagnostics are `pref_res_cover`, `pref_atom_cover`,
`pref_atom_contact_res_cover`, `pref_inter_pair_coverage`,
`pref_current_center_dcc`, `pref_full_dof_weight`, full-DOF loss components,
and decoder/protein-head gradient norms. At that stage, healthy coverage led to
good-pred-local / hard-pred-local refinement rather than a return to
wrong/far-global relocation training. This is not the current rollout action.

## Joint Pocket Locator Mode

The code now supports a dedicated joint localization mode:

```text
configs/train_coflowdock_static_trunk.yaml
configs/train_coflowdock_joint_pocket_locator.yaml
```

This mode trains:

```text
static_trunk.*
static_fusion.*
backbone.* pocket-belief / routing paths
```

and freezes/bypasses the strict decoder by default through `locator_only`. The
trainer force-zeros FM full-DOF, interaction, energy/clash, CoFlow, CB, and
related generator losses in this mode. The mixed current-state sampler creates:

```text
true-pocket      near the holo pocket center
pred-pocket      near a Static Trunk anchor proposal
wrong-pocket     near a wrong/far anchor
far-global       global negative search state
```

The label is always the true holo pocket. The forward still receives only
apo-safe current-state inputs; holo labels are loss-only. Optional two-step
calibration can recenter the ligand by current `p_anchor` and run a second
locator-only forward. This supports training the backbone to gradually shrink a
pocket belief without treating `p_anchor` / `p_res` as a ground-truth oracle.

The locator path now has explicit safeguards for far/wrong current states. A
bounded static top-K anchor/residue route is preserved in the backbone message
graph independently of current ligand distance, static route bias is stronger
at high noise and weaker at low noise, and wrong/far states can receive a light
`KL(static_anchor_prior || p_anchor)` consistency loss. This does not make the
Static Trunk an oracle and does not hard-prune dynamic exploration; it ensures
the dynamic backbone can still see the proposed pocket neighborhood when
current-pose edges would otherwise miss it. This is a safeguard and diagnostic
path, not the future full-DOF target distribution. Bad/wrong/far starts should
not receive strong translation/rotation/torsion/protein DOF losses once
pocket-guided starts are available.

Primary localization diagnostics:

```text
static_anchor_top1/top3/top5/top10_hit
static_anchor_dcc_mean, static_anchor_dcc_lt4/6/8
static_anchor_top1_dcc_mean, static_anchor_top1_good/usable/bad_frac
belief_anchor_top1/top3/top5/top10_hit
belief_anchor_dcc_mean, belief_anchor_dcc_lt4/6/8
belief_anchor_top1_dcc_mean, belief_anchor_top1_good/usable/bad_frac
belief_res_recall10/20/30 and precision10/20/30
locator_mode_true/pred/wrong/far
locator_pred_pick_top1/top23/hardneg/uniform_frac
static_dynamic_center_agree, static_dynamic_top1_same_frac
bb_anchor_cover6, bb_anchor_prec6, bb_anchor_min_dcc
bb_res_cover, bb_res_precision, bb_contact_res_cover
bb_high/mid/low_* and bb_mode_true/pred/wrong/far_* context coverage buckets
belief_static_consistency_kl and mode counts when enabled
```

Use these metrics to judge pocket finding. Translation loss or total loss alone
does not answer whether the model can locate the pocket. The `bb_*` coverage
family measures the final Backbone cross-context selection that the downstream
state receives; it is not yet a union-over-layers coverage metric.

Historical locator continuation at that stage:

```text
configs/train_coflowdock_top1_pred_locator.yaml
```

P3 implemented top1-pred-pocket strengthening: pred-pocket became the dominant
state, pred-pocket sampling became top1-biased rather than topK uniform, and
loss-only center/ranking objectives were added for Static Trunk anchor logits
and dynamic Backbone `p_anchor`. The top1-sharpening update also enabled dynamic
Backbone `p_anchor` losses for nearest-anchor top1 CE, bad-anchor probability
mass suppression, and hardest-positive versus hardest-negative pairwise margin
through `w_belief_top1_ce`, `w_belief_bad_anchor`, and
`w_belief_pairwise_top1_margin`. These are endpoint-label losses only and do not
feed holo geometry into the forward pass. P3 remains a locator-specific
historical/future branch; it is not the current global next action.

## Dynamic Routing, Interface, And Closed-Loop Boundary

The task-level input is an apo receptor plus ligand identity/graph, from which
a seed ligand conformer is constructed or sampled. The iterative forward input
is the current joint recognition state `x_t`; the generated terminal object is
a **predicted holo-like protein-ligand complex**, not an experimental holo
complex.

Current inference already forms an inner dynamic loop:

```text
x_t -> p_anchor/p_res broad routing + current candidate interface
    -> multi-DOF update -> x_(t+1) -> recompute context
```

The current local interface is a provisional candidate interface derived from
the current pose and can be wrong in search. Keep it distinct from broad pocket
routing and from factual current-contact prediction. The shared candidate-pair
interaction/geometry head provides target-contact recovery guidance through
training gradients; its `inter_pair_*` outputs do not directly drive a
same-forward coordinate update.

The registered future closed loop remains layered:

```text
generator rollout -> frozen candidate/trajectory bank -> confidence/CoLDDT
-> terminal affinity/ranking -> optional offline recognition controller
```

The future controller should prioritize routing, exploration, context/refinement
budgets, and accept/stop decisions. It must not reintroduce a learned
multiplicative gate on raw DOF outputs or use affinity as an arbitrary
intermediate-state label.

## Registered Static Prior Trunk Upgrade

`CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md` records an
implemented V5 architecture: an apo/seed-only Global Belief Recycle Static
Trunk built as a migration-safe extension of the trained V4 route-free global-
distogram model. Protein and ligand intra encoders recycle first.
Every ligand atom x protein residue pair is initialized globally and refined by
a four-block sparse-axis Global Factorized Pair Mixer over ligand graph edges
and an apo residue 24-NN graph before the final distance distribution and any
selection.
Distogram proximity produces residue/anchor pocket belief and the predicted
broad pocket. Six dense Pairformer blocks perform triangle/attention/transition
updates only on all ligand atoms x 96-192 predicted broad-pocket residues. Pair-specific confidence
selects the sparse interface; recycled sparse Cross Blocks form final `Z_lr`.
V5 repeats the global distogram/route stage three times. Earlier passes are
no-grad and detached; chunked pair/distogram/route-uncertainty adapters feed
the next pass. Only the final pass is canonical and visible downstream.

Canonical outputs are `S_lig/S_res/S_anchor`, sparse `Z_lr`, and the full
global distogram. Route/contact/8-bin-distance/uncertainty outputs are
deterministic compatibility views for dynamic and terminal consumers, not
independent task heads. Default Trunk training uses balanced all-pair CE,
independently weighted same-semantics broad-Pairformer and final-sparse CEs, and a
small anchor-route CE for explicit coarse-pocket localization. Holo/crystal
geometry remains loss-only.
Old parameterized Static NCI/DOF-relevance heads are removed; neutral public
tensors preserve terminal scorer input shapes during recalibration.
The old route-first selector and selected-edge-only distance continuation have
been deleted.

V4 added approximately 6M capacity over V3: about 3.1M in the route-preceding
Global Pair Mixer and about 2.9M in Pairformer blocks 4-5. Exact materialized
totals must be regenerated in the server PyTorch environment. The former large
Fusion/projector is replaced by a lightweight zero-last conditioning adapter.
Backbone and Strict Decoder tensors remain exact-load targets. A legacy Static
Trunk checkpoint is a controlled partial migration source: unchanged intra/
Cross blocks load, retired heads and old Fusion tensors are skipped, new global
distogram/adapter tensors cold-start, and optimizer/scaler state resets.

Isolated Static Trunk pretraining uses
`static_trunk_only=1` through `configs/train_coflowdock_static_trunk_only.yaml`.
This checkpoint-safe mode executes a true Static-only fast path. A no-grad
Static forward materializes only Static Trunk lazy parameters; the Dynamic
Backbone/Strict Decoder are never startup-materialized or run. Non-Trunk
parameters are frozen before optimizer/DDP construction. Static DDP uses
cost-balanced rank pairing, fail-fast local errors instead of per-microstep
health collectives, and optional per-rank stage traces.
Use `configs/train_coflowdock_static_trunk_global_distogram.yaml`; direct global
and sparse distogram/recycle metrics are emitted for monitoring.

Current Static engineering status: V4 CUDA acceptance and subsequent training
are complete according to the server run evidence, with V4 `ckpt_step15000.pt`
as the baseline. V5 implementation/compile are complete locally, but V5 is not
yet promoted. The only allowed V5 sequence is: server CUDA contract -> fixed
internal V5 one-pass/three-pass zero-feedback equivalence audit ->
1000-microstep/200-update smoke -> cost-stratified fixed 256-sample matched
V4/V5 audit including V5 pass0/pass1/final CE, MAE, top1 DCC, topK, recall20,
conditional rescue/harm and strict rescue/harm -> high-cost-32 memory stress.
The fixed audit is a fail-fast promotion contract, not a report-only script.
V4 optimizer/scaler and counters do
not migrate. Do not start V5 long training before this evidence exists.

## Static Architecture Migration Policy

Legacy route-first checkpoints and V2 global-distogram checkpoints are not V3
same-architecture continuations. Use
`configs/train_coflowdock_static_trunk_v2_migration.yaml` with
`static_arch_migration=1` and shape-safe loading. For a run9 V2 source, reuse
unchanged protein/ligand intra blocks, global distogram modules, sparse Cross
blocks, and `static_fusion.*`; cold-start only ligand geometry residuals and
the local Pairformer. Reset optimizer/scaler. Every non-static dynamic tensor,
including an existing Torsion StateFlow V3, must load exactly.

Historical Stage A3 source/output retained for provenance:

```text
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA2_noCoFlow_noCB_protein_inter_glocal_10ep_4gpu0123/ckpt_step95200.pt
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA3_gatefree_noCoFlow_noCB_protein_amp_10ep_4gpu0123
```

The old weak-NCI checkpoint remains the ancestry/backbone source for the first
BRSE3 launch, but it is not the current migration resume state.

## Active Data Roots

The current formal four-root training line is:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

Clean full caches and recovered caches must remain separate. The recovered
roots are repaired/training-readable ligand-sanitize cases and should be
monitored separately by dataset/root metrics.

## What Has Been Fixed

### State-consistent CoFlow torsion

The key forensic result was:

```text
FM target       self-consistent with fm_b.lig_pos_t
old CoFlow      not self-consistent with coflow_decoy.lig_pos_t
current_geom   self-consistent with coflow_decoy.lig_pos_t
```

Therefore formal training must use:

```text
--coflow_lig_tor_target_mode current_geom
```

The old sidecar torsion target is retained only for diagnostics/ablation.

### Different current-state teachers

After `current_geom`, FM and CoFlow can still disagree because they supervise
different current states:

```text
FM current state      = FM interpolated/corrupted pose
CoFlow current state  = online CoFlow decoy, optionally ColdBridge-fused
```

This remaining disagreement is expected. It is not a sign-convention bug. The
correct response is conflict damping and staged weighting, not flipping signs.

### Full-DOF receptor path

The active model now supports:

```text
full-residue receptor frame translation/rotation
K=4 low-rank/domain-like receptor motion
all-residue chi head
local active chi/frame refinement
weak NCI / interaction pair and geometry heads
ColdBridge-CoFlow protein current-state fusion is available but off in Stage A
```

### Strict SE(3) Decoder Upgrade

The code main line now has an interface-preserving strict SE(3) decoder branch:

```text
backbone.* loaded from old decoder checkpoints
old decoder/head tensors intentionally discarded
strict_se3_decoder.* initialized as the active decoder
old non-strict checkpoints naturally cold-start strict_se3_decoder because they
do not contain strict decoder tensors
strict_se3 checkpoints should load the decoder during exact continuation or
auto-resume
--resume_force_decoder_cold_start 1 is only for a deliberate decoder reset, not
for the historical Stage A wrapper run
```

This is an implemented architecture upgrade, not yet a validated performance
claim. It preserves the public `SE3TorsionFieldOutput` fields and keeps the
existing supervised full-DOF / weak-NCI training losses and cache schema.

These branches are wired and trainable. They remain harder/slower than ligand
translation and should be strengthened gradually.

### Protein-Vector Bridge Upgrade

As of 2026-06-18, the strict branch no longer drops protein-side equivariant
backbone vectors at the decoder boundary. The backbone now exposes:

```text
v_lig     ligand atom vector channels
v_res     protein residue vector channels
v_anchor  pocket anchor vector channels
```

The strict decoder consumes these learned vector channels as additive
SE(3)-equivariant bases for ligand pose, residue-frame motion, low-rank/domain
motion, torsion context, and weak interaction heads. Ligand-conditioned pocket
belief and late ligand-to-anchor / ligand-to-residue feedback are enabled by
default, and residue graph `prot_res_edge_attr` / `prot_res_edge_type` are now
used by residue message passing. The decoder also has a global-to-local scalar
residual bridge: the global pocket/search context is written back into local
ligand, residue, and anchor tokens before the local DOF heads, while vector
outputs remain strict equivariant-basis combinations.

Checkpoint status:

```text
old same-shape backbone and strict_se3_decoder tensors remain loadable
new vector-bridge and global-to-local bridge tensors cold-start under
resume_shape_safe
continue pre-upgrade Stage A strict checkpoints with resume_shape_safe=1 and
resume_force_decoder_cold_start=0
```

### Removed In-Flow Affinity Prototype

As of 2026-06-25, the previous checkpoint-compatible optional affinity module
has been removed from the active generator:

```text
online labels: PDBbind-style index parsed at Dataset init
matching rule: inferred PDB ID only, no generated sidecar
label priority: Kd/Ki first, IC50 fallback
preserved: label parsing / collate fields / docs and method memory
removed: multiflowdock/models/affinity_head.py
removed: generator forward readout and affinity_score / affinity_type losses
removed: affinity optimizer group and affinity gradient diagnostics
```

No affinity label or affinity type target is fed into generator model.forward.
The removed in-flow-affinity CLI/YAML fields are intentionally rejected rather
than silently accepted. An older experimental checkpoint containing
`affinity_head.*` tensors should be
loaded with shape-safe/unexpected-key tolerance; those tensors are intentionally
discarded because the head will be redesigned.

The current engineering decision is to redesign affinity as terminal /
near-bound candidate scoring, preferably after candidate-bank and confidence
validation, rather than continue the old dense current-state head. The detailed
boundary is recorded in
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`.

As of 2026-06-29, the first replacement implementation is available as a
separate terminal value scorer:

```text
model file: multiflowdock/models/terminal_affinity_scorer.py
train script: scripts/train_terminal_affinity_scorer.py
config: configs/train_terminal_affinity_value_pdbbind_v1.yaml
trainable scorer params: about 26-27M, hard budget below 30M
frozen context: pretrained Static Trunk only
inputs: terminal / near-bound candidate geometry + Static Prior
structure inputs: ligand-residue geometry, ligand-protein atom/site geometry,
                  side-chain/backbone atom-site evidence, ligand chemistry,
                  ligand seed-to-candidate conformational deformation proxy,
                  local near-contact equivariant atom-site direction evidence
outputs: p_affinity, optional affinity_sigma, binary affinity_type_logits
type classes: Kd/Ki-like vs IC50-like
loss: SmoothL1 pAffinity + small Gaussian NLL + small binary type CE
```

The scorer now uses Static Trunk information in four places rather than only as
extra candidate edges: `z_lr` is fused as pair prior, `route_logits_res` pools a
route-weighted residue single representation, contact/distance/NCI/uncertainty
form pair semantic priors, and chi/resframe relevance logits enter edge priors
for flexible-interface awareness. Terminal geometry still decides the value:
Static priors are bias/context, not an oracle. Edge construction is pair-level
and interface-local, with direct ligand-protein atom/site proximity able to form
near-contact ligand-residue pairs even when residue-center distance is broad;
far static context remains capped.

Current scorer safeguards: `dedup_pdb` defaults to 1; the value-head bias can
be initialized from the matched pAffinity mean; NLL/sigma is warmed up off for
the first epoch by default; repaired/new ColdBridge sidecars carry same-order
`cold_protein_atom_feat` plus cold side-chain/backbone flags for holo-aligned
cold atom coordinates. `trust_cold_prot_atom_feature_order=1` is now only a
legacy fallback for reusing `protein_atom_static.pt` by index when cold self
features are absent. Logs should be checked for `protein_atom_feat_used`,
`protein_atom_feat_valid_frac`, `protein_atom_feat_source_cold_frac`,
`sidechain_flag_used`, `backbone_flag_used`, `ligand_chem_used`,
`ligand_deformation_used`, `torsion_quad_used`, `atom_site_valid_frac`, and
ligand-protein distance/clash sanity metrics. A validation split is intentionally
not part of this branch per current project decision.

This does not restore affinity to `SE3TorsionField` and does not alter the
generator checkpoint schema. Binding Likelihood / bind-vs-nonbind remains a
future separate ~10M scorer and is intentionally not implemented or trained.

### Terminal Equivariant NCI / Interaction Scorer

As of 2026-07-06, terminal NCI scoring is implemented as a separate
near-bound scorer, not as a generator head and not as dense supervision for
arbitrary flow-matching states:

```text
model file: multiflowdock/models/terminal_nci_interaction_scorer.py
train script: scripts/train_terminal_nci_interaction_scorer.py
config: configs/train_terminal_nci_interaction_v1.yaml
checkpoint schema: coflowdock_terminal_equivariant_nci_scorer_v1
trainable scorer params: under 30M by default
frozen context: pretrained Static Trunk only
```

The scorer uses terminal / near-bound candidate geometry plus Static Trunk
`S/Z` priors. Forward candidate edges are label-free and combine near
ligand-residue geometry, ligand-to-protein-atom proximity, route/contact/NCI
Static Trunk context, capped far context, and hard negatives where the static
prior is high but terminal geometry is far. Interaction sidecar labels are used
only in the loss.

The required outputs are explicit:

```text
pair: interaction_exist_logit, interaction_type_logits[14], interaction_geom_pred
ligand site: ligand_site_type_logits
protein residue site: residue_site_type_logits
```

Protein atoms are retained as local geometry / directional context through the
atom-site encoder, but they are not a formal supervised site output in the
default branch. This matches the current requirement: site prediction should be
at ligand atom and protein residue level, while protein atom features improve
spatial reasoning without adding a third supervised site target.

Current NCI training safeguards:

```text
require_terminal_positive_holo_res_valid=1
mask_invalid_terminal_positive_pairs=1
skip_bad_terminal_geometry=1
nci_type_negative_weight=0.10
nci_type_hardneg_negative_weight=0.10
nci_role_quota_enable=1
nci_role_quota_core/shell/static/hardneg/far=0.45/0.30/0.10/0.10/0.05
nci_candidate_mode=sparse by default; full_ligres_compact is the preferred dense NCI training mode
```

The holo-valid check is local to PLIP/NCI positive residue labels: if a positive
interaction pair points to a residue whose `coflow_holo_res_valid` is false, the
pair is masked from pair/type/geometry/site supervision instead of training the
terminal label against apo fallback residue geometry. Logs include
`terminal_positive_holo_res_*`, `label_pair_n_raw`,
`label_pair_filtered_invalid_holo_res_n`, and `positive_holo_res_valid_frac`.
For single-GPU terminal NCI long runs, samples failing required terminal
holo/cold geometry checks are skipped and logged as `bad_geometry_skip` with
`terminal_bad_geometry_skip_n=1`; they are not trained against fallback apo
geometry. For DDP runs, prefer prefiltering or keep fail-fast behavior because
rank-local skipping can desynchronize collectives.
The existence head still trains on all candidate positives/negatives, but the
14-way type head now uses only light negative pressure on non-matched edges so
rare NCI types are not dominated by thousands of all-zero negative type targets.
Candidate selection now applies a hard role quota after deduplication: core,
shell, static, hard-negative, and far roles each receive an explicit budget;
unused non-far slots are filled by high-score non-far edges, while far edges no
longer refill the remaining budget beyond their quota. This is intended to stop
far/background edges from occupying most of the NCI edge budget. Monitor
`core_edge_frac`, `shell_edge_frac`, `static_edge_frac`, `hardneg_edge_frac`,
`far_edge_frac`, and positive pair/type candidate recall after any quota change.
After the 2026-07-06 role-quota, 16A/20A shell, and pure full-ligres OOM
smokes, the preferred Terminal NCI implementation path is
`nci_candidate_mode=full_ligres_compact`. The scorer builds every ligand atom x
protein residue edge as a full universe for audit and valid-positive matching,
then sends only a label-free compact selector plus all valid positives through
the heavy pair blocks. Static Trunk is used as selector/context signal and
hard-negative prior, not as a brittle candidate crop. Pure `full_lig_res`
remains available for audit/debug but is not a long-training default because
large complexes can produce 50k-100k edges and OOM before loss-side OHEM. The
old sparse role-quota builder, atom-shell source, and chemistry-friendly
sources remain available for debug and low-cost comparison, but they are no
longer the primary way to chase candidate recall.
In compact mode, diagnose `full_universe_edge_n`, `selector_edge_n`,
`compact_edge_n`, `edge_compression_ratio`,
`selector_pair_recall_before_positive_union`, `train_positive_pair_recall`,
`train_positive_missing_n`, `static_matched_frac`,
`dense_exist_neg_sampled_n`, `dense_type_neg_sampled_n`,
`top20_pair_precision_batch`, `top50_pair_recall_batch`,
`mean_positive_rank_batch`, and `dense_rank_gap`. If
`train_positive_pair_recall < 1.0`, treat it as an index/mask bug, not a
model-quality result. The 2026-07-06 full-ligres audit found a small number of
terminal-valid sidecar rows whose ligand atom index is out of bounds for the
current sample; these rows are now excluded from matching/loss and counted via
`label_pair_filtered_oob_lig_n`, `label_pair_filtered_oob_res_n`,
`label_pair_filtered_cross_batch_n`,
`label_pair_filtered_unrepresentable_n`, and
`terminal_label_representable_frac`. Do not tune candidate radii or quotas to
fix these unrepresentable labels.
As of 2026-07-07, the terminal NCI scoring fix is merged into the main project.
It addresses the zero-logit / no-positive-score-pull failure mode after compact
candidate preservation was already solved: dense existence and dense type losses
now normalize positive and negative terms separately, type negatives are lightly
weighted, rank loss can compare all positives against top hard negatives using
raw logit scores, and `loss_pos_score` explicitly pulls matched positive
interaction edges upward. Use
`configs/train_terminal_nci_interaction_scoring_warmup.yaml` for scoring
warmup/debug runs and monitor `loss_exist_pos`, `loss_exist_neg`,
`loss_type_pos`, `loss_type_neg`, `loss_pos_score`, `dense_logit_rank_gap`,
`rank_pair_n`, `grad_norm_exist_head`, and `grad_norm_type_head`; do not accept
a falling total loss if positive logits, rank gap, or positive score pull remain
flat.
The scorer now also fails fast on non-finite raw exist/type/geometry/site logits
during training instead of applying `_finite()` / `nan_to_num` before the loss.
Monitor `raw_exist_finite`, `raw_type_finite`, `raw_geom_pred_finite`,
`raw_lig_site_finite`, `raw_res_site_finite`, `edge_final_finite`, and the
matching `*_absmax` fields when debugging. The trainer writes head gradient
norms every step and raises `[NCI_ZERO_LOGIT_STALL]` when a run with positive
labels remains at the exact 0-logit score baseline after warmup. Previous
Terminal NCI scorer checkpoints that may contain bad scoring heads should not
be treated as the default continuation path; start the scorer from scratch with
the latest Static Trunk via `--static_ckpt`, or use
`--reset_scoring_heads_on_resume 1` only when intentionally preserving the
non-head scorer state.
The 2026-07-07 from-0 nonfinite stability patch adds LayerNorm before
Terminal NCI exist/type/geometry/site heads, checks `raw_edge_final` before any
finite cleanup, clamps normalized head inputs, and uses fail-fast
`[NCI_NONFINITE_GRAD]` / `[NCI_NONFINITE_PARAM_AFTER_STEP]` guards around
optimizer updates. New monitor fields include `raw_edge_final_finite`,
`raw_edge_final_absmax`, and `edge_final_head_absmax`. This is a standalone
Terminal NCI scorer architecture change; generator, Static Trunk, caches, and
terminal affinity are unaffected, while old Terminal NCI scorer checkpoints are
not the clean default resume source.
The subsequent first-backward failure was traced to `loss_geom`: the old code
computed `smooth_l1_loss` over a `geom_target` tensor containing NaN sentinels
and only then masked valid entries, which can create NaN gradients even when
the scalar loss appears finite. Geometry auxiliary loss now slices valid
`pred_g` / `tgt_g` first, checks them for finite values, and only then computes
SmoothL1; `w_geom=0` skips geometry graph construction entirely.
Validation split support remains intentionally outside the current branch.

### Historical gate-free protein DOF modulation (lowrank portion superseded)

As of 2026-06-18, the then-current strict protein outputs no longer multiplied
predicted updates by learned sigmoid gates. The gate-free residue-frame/chi
principle remains current. The lowrank/domain-like branch described in this
historical subsection was later deleted and must not be restored; its former
keys now exist only in migration audit code.

The same upgrade fixes two amplitude-training issues:

```text
strict protein heads now receive lr_mult_full_dof_heads
protein frame/chi losses include a weak under-amplitude penalty
protein-frame closed-loop inference no longer applies a second gate multiplier
```

Old strict checkpoints remain loadable with `resume_shape_safe=1`; no cache or
data-schema migration is required. This is implemented behavior, not yet a
validated performance improvement.

### Training infrastructure

Current infrastructure includes:

```text
continuous resume semantics
steps_per_epoch=0 for full dataloader coverage
auto-OOM wrapper with blacklist and exact resume
dashboard v2 with DOF/root/OOM/conflict monitoring
full PT/cache audit and recovered-cache workflow
```

## Historical Pre-V3 Interpretation Of Learning

Signals recorded during the earlier Stage A/refinement line:

```text
ligand translation remains the easiest and most stable DOF
ligand rotation is learning but noisier
ligand torsion is alive; monitor amplitude/sign/cos over long windows
CoFlow current_geom is the mandatory target semantics
ColdBridge-CoFlow fusion is a path prior, not an absolute command
fullres/allres heads and the then-active (now retired) lowrank branch were active
but needed longer validation
weak NCI / interaction coverage should be judged by active windows
```

Risks recorded in that line; their current relevance must be re-evaluated by
the pending matched closed-loop rollout:

```text
possible DOF conservative bias, not yet established from the short Stage A3 window
weak-NCI candidate coverage may be sparse, but is not a direct DOF diagnosis
local atom micro-edge activity and pair coverage require separate auditing
soft repulsion/passive steric context may include non-overlap repulsive background
energy teacher versus FM-target agreement and pocket-retention safety are unmeasured
FM-CoFlow teacher conflict if CoFlow torsion weight is too high
recovered-cache chemical noise
large-complex OOM samples
interaction labels may be sparse; inspect active windows, not raw zeros
RL post-training is planned but not yet the default production training stage
affinity supervision on arbitrary intermediate x_t states would be semantically
wrong; use terminal / near-bound candidate scoring only until the registered
state-semantics audit criteria are implemented
```

The registered future engineering audit reference is
`CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md`. The
historical Stage A3 policy was to collect 2-3 complete epochs and detached
diagnostics before changing loss, target, scale, energy activation, or
architecture. It is not the current global action. Direct `inter_inst_*`
outputs being empty is not treated as loss inactivity: instance labels
supervise matched candidate-pair geometry.
The related state-semantics audit is
`CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md`; it defines the
boundary between intermediate-state update/recovery supervision and final
candidate confidence, affinity, reward, or RL scoring.

## RL Status

The paper abstract now uses the RL-guided recognition-path framing. Engineering
status:

```text
RL post-training plan exists in PAPER_RL_Posttraining_Mainline.md
first implementation should freeze the base model
RL should train a lightweight recognition controller
RL actions may scale/schedule existing branches but must not directly output coordinates
RL must preserve current_geom, FM-CoFlow conflict guard, and stable-core safety
```

Do not represent RL as already replacing supervised flow matching. The intended
claim is post-training guidance over a pretrained CoFlowDock generator.

## Documentation Families

Do not mix project progress with final paper wording.

### Project / engineering state docs

These files may contain active checkpoints, commands, current data roots,
unfinished issues, OOM state, monitoring rules, and debugging history:

| File | Role |
|---|---|
| `README.md` | Entry point |
| `00_PROJECT_NAV_AUDIT_CURRENT_STATE.md` | Current status and doc map |
| `01_DATAFLOW_ARCHITECTURE_FORWARD_NOLEAK.md` | Architecture and no-leak dataflow |
| `02_TRAINING_MODES_CORRUPTION_REPAIR.md` | Curriculum and stage strategy |
| `03_LOSSES_PARAMETERS_CONFIGS_COMMANDS.md` | Losses and training commands |
| `04_EXPERIMENT_HISTORY_INFERENCE_DECISIONS.md` | Durable decisions; obsolete run diaries removed |
| `05_MONITORING_TROUBLESHOOTING_MAINTENANCE.md` | Monitoring and troubleshooting |
| `06_PT_CACHE_DEFAULT_COMMANDS_AND_PARAMS.md` | PT/cache and repair commands |
| `08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md` | Forward framework, schedules, targets, losses |
| `CoFlowDock_FM_Torsion_Target_and_Noise_Semantics.md` | Code-grounded semantics for `c_rdkit_torsion_fullpose_repair`, RDKit torsion sidecars, seed/proj/crystal fields, and current FM noise schedule |
| `coflowdock_training_guidance.md` | Current formal-run guidance |
| `CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md` | Future evidence-gated DOF, local-interface, weak-NCI, and energy/clash audit plan |
| `CoFlowDock_Affinity_Interaction_State_Semantics_Audit.md` | State-semantics boundary for affinity, interaction recovery, candidate scoring, confidence, and RL rewards |
| `CoFlowDock_Static_ApoLigand_PriorTrunk_45M_Implementation_Plan.md` | Route-free global-distogram Static Trunk and lightweight conditioning adapter |
| `CoFlowDock_V2_External_GPT_Dispatch_Prompts_20260803.md` | Current 2026-08-09 Chinese siloed PT/data, ligand-torsion and protein-DOF research prompts; external reviewers do not edit code |

### Paper / method docs

These files should contain final method framing, contribution language, claim
boundaries, figure/caption text, confidence/RL research design, and
manuscript-ready wording. They should not track active run state:

| File | Role |
|---|---|
| `PAPER_Core_Ideas_Claim_Boundaries.md` | Final abstract, core ideas, contribution structure, paper-safe boundaries |
| `PAPER_Forward_Network_Architecture_Methods.md` | Paper-facing forward architecture and Methods text |
| `PAPER_Output_Taxonomy_NCI_Energy_Clash.md` | Paper-facing output taxonomy, local interaction heads, NCI, and energy/clash boundaries |
| `PAPER_NCI_CoLDDT_Affinity_Method_Design.md` | NCI/CoLDDT/Affinity method design and claim boundaries |
| `PAPER_Confidence_Reward_RL_Integration_Design.md` | Confidence/ranking/reward bridge into RL |
| `PAPER_RL_Posttraining_Mainline.md` | RL post-training method plan |

## Hard Rules Going Forward

1. Do not train CoFlow ligand torsion with the legacy sidecar target as the main
   target.
2. Do not interpret FM-vs-CoFlow disagreement as a global sign bug.
3. Do not silently reset epoch/step counters during formal continuation.
4. Unless explicitly requested as a smoke/probe, fixed-step, or subset run,
   "train N epochs" means N complete passes over the full post-selection
   training set. Formal epoch training must use `--steps_per_epoch 0`; an
   arbitrary fixed step cap must never be relabeled as an epoch. DDP world-size
   changes must recompute the natural DataLoader length while preserving the
   effective global batch.
5. Keep clean and recovered cache roots separate.
6. In Stage A, keep CoFlow online decoy, CoFlow losses, and CB bridge off until
   the new strict decoder has stable gradients and nonzero DOF outputs.
7. In an explicitly authorized full-DOF training stage, activate only the
   retained residue-frame/chi heads with staged weights and head LR multipliers;
   do not restore the retired lowrank/domain-like branch.
8. Weak interaction losses are active in Stage A; energy/clash losses remain
   diagnostics/reward/scoring unless a dedicated smoke proves supervised
   weighting is stable.
9. Do not enable affinity as a dense loss on arbitrary sampled `x_t` states.
   Experimental affinity is a terminal / near-bound candidate property and
   should wait for confidence/candidate-bank validation.
10. RL should control recognition decisions, not replace the coordinate/velocity
   generator.
11. Treat conservative bias as a hypothesis until direction, `alpha_opt`, basis
    reachability and frozen-checkpoint rollout evidence agree.

### 2026-07-05 R0a code-review follow-up

R0 is now explicitly treated as R0a coverage-first oracle-pocket smoke. The R0 config disables the base DOF schedule so `p_refine=1.0` cannot be downscaled into global/search states, disables hard-refine sampling, freezes Static Trunk training and zeroes Static auxiliary losses, and keeps fullres / low-rank receptor losses off. R0a success should be judged by `pref_res_cover`, `pref_native_contact_res_recall_4p5/6A/8A`, `pref_atom_cover`, `pref_atom_contact_res_cover`, `pref_active_chi_contact_res_coverage_*`, `pref_inter_pair_coverage`, cap-hit flags, and decoder/flex gradients. R1 may re-enable hard local corruption and receptor-light DOF losses only after these metrics are healthy.

2026-07-06 follow-up: the R0 interaction candidate builder has been root-fixed
from residue-center-only selection to a no-leak union of residue-center
candidates and protein-atom-nearest candidates mapped back to residues. The
candidate cap is balanced across ligand atoms and sources. `pref_*` logs now
include source breakdowns (`*_atom_nearest`, `*_res_center`) so remaining
positive-pair misses can be traced to local context coverage, pair budget, or
label availability instead of being attributed blindly to the interaction head.
The diagnostics also separate local-residue/local-ligand retention, raw branch
reach, before-cap coverage, and final after-cap coverage.

2026-07-06 R0d/R0e update: partial expanded-context R0d improved interaction
coverage but confirmed that the upstream `local_res_index` stage is still the
dominant bottleneck. The project now has an optional atom-aware `local_res`
rescue path: current ligand atoms query nearby protein atoms, those atoms map
back to residues, and the rescued residues are unioned with active residues and
residue-center context before downstream local atom, chi, and interaction-pair
selection. The new controls are default-off and checkpoint-compatible:
`flex_atom_rescue_enable`, `flex_local_res_source_cap_enable`,
`flex_atom_rescue_*`, and `flex_local_res_*` quota settings. At that historical
stage, the R0e smoke was required to judge whether
`pref_inter_pair_local_res_coverage_rescue_only`,
`pref_inter_pair_local_res_coverage_center_plus_rescue`, rescue counts, and
final `pref_inter_pair_coverage` improve without exploding local atom/candidate
budgets.

Historical 2026-07-06 R0e result and R1a decision: R0e finished 1000/1000 steps without
OOM or runtime failure, but atom-rescue did not beat the earlier expanded R0d
coverage. Positive-only final `pref_inter_pair_coverage` stayed near 0.333,
micro matched/total was about `2237 / 6601`, local-residue coverage was about
0.561, and local-ligand coverage was about 0.973. The interpretation is that
atom-rescue found candidate residues, but the active/rescue/center merge budget
still did not protect enough rescued residues. The project did not block the
generator refinement path on perfect online interaction coverage. The next
phase at that time was R1a oracle-pocket ligand-first refinement: train ligand translation,
rotation, and torsion inside the correct pocket; keep protein chi and
interaction guidance weak; keep residue-frame fullres, the then-existing
(now retired) lowrank/domain-like motion branch, energy/clash, CoFlow,
ColdBridge, affinity, and terminal NCI off.
Judge R1a by ligand direction/amplitude metrics plus `pref_res_cover` and
`pref_atom_cover`, not by perfect `pref_inter_pair_coverage`.

2026-07-07 broad-interface crop / hierarchical protein DOF update: to avoid
letting a narrow and brittle local-interface selector cap refinement quality,
the generator now supports `configs/train_coflowdock_broad_interface_crop.yaml`.
It is default-off and checkpoint-compatible. The overlay uses current ligand
atoms against local protein atoms to define a broad interface shell, maps those
atoms back to residues, keeps all ligand atoms for pocket-local refinement, and
builds candidate pairs from a broader ligand atom x local residue universe.
This is label-free and must not be confused with sidecar-positive force-in.
It also adds shell-aware receptor loss weighting: interface residues can carry
the strongest protein frame/chi supervision, near-shell residues get weaker
weights, outer-shell residues get light coarse supervision, and far residues
are mostly regularized/off. The design goal is not to restrict protein freedom
to the pocket; it is to provide atom-resolution detail at the ligand-induced
interface while preserving whole-protein correlation through Static Trunk,
Dynamic Backbone, all-residue proposal channels, and the then-existing
(now retired) low-rank/domain-like motion branch. The broad-crop shell distance
is the atom-level residue minimum
distance from ligand atoms to protein atoms, not residue-center distance; chi
and flexible-atom caps use the same override. At that historical stage,
lowrank/domain-like losses had separate shell weights with more outer/far mass
than fullres losses; those losses no longer exist in the active contract. The next
smoke at that historical stage was judged by `pref_broad_*`, `pref_res_cover`,
`pref_atom_cover`, `pref_atom_contact_res_cover`, full-DOF component losses,
and decoder/protein-head gradient health.

2026-07-07 command rule correction: for generator long runs using
`train_auto_oom_resume.py`, keep `--save_latest_every_steps 1`. This flag is
boolean-like in the current script and should not be treated as a free interval
knob; previous commands using values such as `10`, `50`, or `100` caused errors
or invalid behavior. Use `--save_every_steps` to control periodic retained
`ckpt_step*.pt` cadence, while `ckpt_latest.pt` stays enabled for exact
auto-resume / OOM / terminal-disconnect recovery.

2026-08-03 long-run checkpoint policy: unless explicitly overridden, every
formal training run specified in complete full-dataset epochs retains a
periodic checkpoint every 2000 successful optimizer updates. The present
trainer evaluates `--save_every_steps` against batch/global steps, so launch
commands must use `2000 * grad_accum_steps` as the flag value (for example,
2000 at accumulation 1 and 4000 at accumulation 2), while keeping
`--save_latest_every_steps 1`. This cadence is a checkpoint policy only; it
does not relax the full-epoch contract (`--steps_per_epoch 0`).
### 2026-08-13 fixed64 Head C matched Pairformer-joint diagnostic

The bounded Head C launcher now supports a second, matched diagnostic arm via
`--probe-mode pairformer_joint`. It uses the same E6 Trunk source, 64 samples,
seed, 247,105-parameter pointwise Head, BCE-only objective, effective global
batch four and 2,048 optimizer updates as the frozen-`pf_z` Head C arm. Only
`static_trunk.local_pairformer.*`, its bridge scale, and
`static_trunk.workspace8_pair_head.*` receive nonzero LR; Global/Route/Intra,
Sparse, Static Fusion and Dynamic remain frozen. This is implemented and
locally syntax-checked, but its server contract and CUDA run are not yet
executed. It is a diagnostic, not permission to promote the large Head as the
production architecture.
