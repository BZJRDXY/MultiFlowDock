# 04 Durable Experiment Decisions And Issue History

## 2026-09-12 Best-legal ligand endpoint promotion

The production fixed16 A/B audit completed 16/16 with no failure.  All stored
optimized witnesses were legal, identifiable, no worse and reproducible by
the current Torch decoder within 5.67e-6 A.  Canonical mean endpoint RMSD
improved .7746 -> .5354 A; 9/16 rows improved by at least .05 A.  This supports
same-seed reachable-manifold projection and does not establish a global
optimum, a docking success improvement, or a protein-geometry result.

Dynamic target plumbing now supports explicit `best_legal_reachable_v1`.
The selector compares actual Torch-decoded A/B endpoints, verifies B against
the stored projection and geometry metadata, uses B only for a strict >1e-4 A
improvement, and retains A on ties or illegal candidates.  Torsion, rotation
and translation are rebuilt from the one selected endpoint.  PT V2 and model
parameter shapes are unchanged.  Old commands/checkpoints retain
`measured_holo_minus_seed_v1`; new checkpoints and run configs record the
selected policy.  Local verification: 168 passed / one external-backend skip.

Follow-up review reproduced audit/training disagreement on tied candidates.
Both now call one selector; audit summaries consume its choice. The CUDA
checker now exposes the target policy for scan, update, endpoint and rollout
states and checks ligand endpoint replay. Five paired audit/actual-training
regressions cover better, tied, worse, illegal and parity-broken B. Current
verification: 193 passed / one external-backend skip (Dynamic suite plus
loader contract, PT geometry semantics and PT schema-v5 tests). No server
CUDA run or new training result is claimed by this repair.

## 2026-09-11 Endpoint-target audit implementation

The follow-up reporting repair prevents nonfinite rows from crashing final
JSON serialization: they enter the failure report while later samples continue.
Improvement statistics now distinguish raw B from eligible B and include the
per-row chosen-candidate distribution and unresolved count. Eight focused
endpoint-audit tests pass, including NaN reporting and illegal-B statistics.

The pre-expansion fixed16 target audit is implemented as a read-only tool. It
compares the existing measured holo-minus-seed ligand torsion target with the
bounded optimized same-DOF witness already stored in PT V2. Both are replayed
through the production Dynamic Torch torsion decoder and rigid endpoint fit;
the optimized replay is checked against the stored reachable projection.
Canonical and stereo-aware reachability/Kabsch RMSD, optimizer
status/evaluations, validity and tail counts are reported. Optimized candidates
must pass finite geometry, chirality, bond invariance, identifiable rotation,
replay parity and no-worse checks. Execution status is distinct from the
target decision. A NumPy PT producer to Torch Dynamic decoder regression test
guards the cross-backend contract. This does not select a new training target
and does not modify PT, model, loss, checkpoint or inference. Local
verification is 102 PASS / one unavailable external-backend skip. Server evidence is still
pending, so no scientific target decision has been recorded.

## 2026-09-11 Fixed16 sampling-coverage evaluation

The evaluator supports K deterministic inference starts per complex while
preserving candidate zero from the previous single-start protocol. The first
bounded run completed first16 x K=10 at matched 20/30 steps, zero failures.
At 20 steps, Candidate-0 was below 2 A for 3/16 complexes, 45/160 individual
candidates were below 2 A, and oracle best-of-10 was below 2 A for 11/16 and
below 5 A for 16/16. Initial oracle coverage was only 2/16 below 2 A and 7/16
below 5 A; nine complexes newly crossed 2 A during rollout. Ligand-oracle
candidates had mean protein holo/frame-backbone RMSD .928/.670 A and chi error
.229 rad, without peptide-length instability.

At 30 steps, oracle coverage remained 11/16, mean oracle RMSD was slightly
worse (1.672 versus 1.659 A), and 119/160 matched candidates worsened. Select
20 steps for the bounded protocol and stop step-count tuning. These are
memorized true-pocket sampling-coverage results. Oracle best-of-K uses holo
labels and is not deployable confidence Top-1, blind inference, or evidence of
generalization.

## 2026-09-11 Completed rotation-semantics audit

The corrected server audit completed 16/16. Teacher endpoint reconstruction
max error was 3.48e-7 rad, integrator matrix error was zero, and no automorphism
search truncated. Rigid symmetry changed mean final endpoint rotation error
2.120 -> 1.957 rad; 188L changed 2.766 -> .410 rad. Symmetry is material for
individual rows but does not explain the aggregate V3 rotation residual.

## 2026-09-11 Rotation-audit source-order binding repair

Server audit `dynamic_v3_rotation_semantics_fixed16_gpu0123_20260911_164828`
returned INCOMPLETE with 16 source atom-order UID failures. The new evaluator
had conflated AIDocking artifact order with PT canonical order. It now checks
the existing PT artifact-order field against the source manifest, checks the
parsed SDF artifact order, and retains canonical-order validation after the
normal topology canonicalization. Binding/enumeration run before GPU forwards.
Focused tests: 19 PASS. No PT, model, targets, loss or checkpoint changes.
The failed run provides no rotation capability or symmetry result.

## 2026-09-11 Dynamic V3 fixed16 outcome

The two-head V3 migration completed 2,400 updates on first16 (300 uses per
row) and the matched fixed-q0 16-step rollout completed 16/16.  Mean ligand
rotation improved 2.449 -> 2.121 rad (12/16), protein chi .393 -> .229 rad
(15/16), measured-holo ligand RMSD 10.265 -> 3.824 A (15/16), and protein holo
RMSD 6.181 -> .966 A (16/16).  Ligand translation ended at .986 A, torsion at
.219 rad, physical frame translation at .581 A and frame rotation at .155 rad.
This supports the angular-readout direction, especially chi, but does not pass
full docking capability: only 1/16 ligand poses reached <2 A and rotation
remains large.  It also is not a clean head-only ablation because the shared
backbone received further training on a smaller fixed set.

Before increasing the training population, one read-only rotation-semantics
audit is authorized.  It checks SO(3) path/integrator consistency and separates
fixed-order pose error, graph-automorphism pose error, and rigidly realizable
rotation symmetry.  No further fixed16 training or rotation-head redesign is
authorized from the t=.99 result alone.

## 2026-09-11 Angular-readout revision decision

The fixed32 free rollout, teacher-ligand intervention and paired sensitivity
evidence were sufficient to stop unique-root-cause diagnosis.  Ligand rotation
remained weak and protein chi did not sustain closed-loop correction, while
cross interaction and output sensitivity were present.  The selected repair
therefore changes only those two readouts.  It does not change PT V2, Static,
the EquiformerV3 backbone, FM semantics or the constrained integrator.  The
replacement subsequently produced the bounded fixed16 result recorded above.

## 2026-09-10 teacher-ligand result and paired sensitivity follow-up

Oracle32 completed, chi .513667 -> .580559 rad (3/32 improved), with frame
final errors 1.961716 A / .323502 rad. Aggregate error similarity does not prove
identical predictions or absence of chemistry conditioning. Added optional
paired FP32 ligand geometry interventions to the existing evaluator, preserving
protein state and time, reporting all/local/remote prediction deltas and actual
directed backbone cross edges. Local groups are target-derived diagnostic-only
8-A groups fixed within each comparison. Perturbations are +.35 rad about the
apo z axis and +2 A along apo x, not an equivariance test. No model/training/PT
change. Local suite: 80 passed, one unavailable official-backend test skipped;
real-checkpoint server execution pending.

## 2026-09-10 oracle-ligand attribution mode implemented

The fixed32 trajectory diagnostic motivated one bounded target-derived
intervention: `teacher_path_oracle_v1`. The evaluator reuses the authoritative
FM state builder with the same fixed q0 seed at each rollout time and injects
only ligand state fields after integration. Protein frame/chi and protein
coordinates remain on the learned free trajectory. The default free path is
unchanged. This mode requires no PT/checkpoint migration and cannot be reported
as blind inference performance; its only question is whether accumulated
ligand-state error materially limits protein chi refinement.

## 2026-09-10 bounded diagnostic review repair

Cross-review found missing per-step state errors and misleading stable-core
wording. A step-only metrics row also reproduced a false HEALTHY_EXECUTION.
The diagnostic-only repair adds endpoint trajectories, separates raw/physical
frames and chi lift/periodic errors, corrects provenance wording and requires
actual loss/gradient/update evidence. No model, target, PT, optimizer or
integrator changed; existing checkpoint remains directly loadable. Next is
the single matched fixed32 read-only evaluation, not more training.

## 2026-09-10 Dynamic V2 fixed32 training and matched rollout completed

The geometric-readout fixed32 run completed all 2,048 updates and wrote a
denoiser-only final checkpoint. The matched evaluation used the same first 32
APObind PT V2 rows, fixed q0 seed, exact-apo startup and 16-step free rollout;
it completed 32/32 with no failures. Evidence SHA256 is
`f5aa4579554387091ab991f16379ebeacfd6b9f1fda30ecd4146f1929c02791c`.

Mean initial -> final errors were: ligand translation 9.371 -> 1.406 A,
ligand torsion 1.168 -> .446 rad, ligand rotation 2.364 -> 2.373 rad,
protein-frame translation 7.502 -> 1.957 A, protein-frame rotation
.596 -> .323 rad and protein chi .514 -> .580 rad. Translation improved on
32/32; torsion on 24/26; rotation on 17/32; chi on only 3/32. The frame means
are not representative of the typical row: 11 initial >=5 A rows account for
94.6% of the initial mean translation error and all improve strongly, whereas
only 5/18 initial <1 A rows improve. Final measured-holo ligand RMSD averages
5.628 A, with 15/32 below 5 A and 0/32 below 2 A.

At t=0 the rotation prediction/teacher cosine averaged .323, with 8/32 negative;
that cosine correlates with final rotation improvement (Pearson .576). Chi is
weakest at startup: t=0 MSE/zero .894 and cosine .253, versus .449/.714 at
t=.5. Local and remote chi strata are both weak at t=0, so the evidence does
not isolate a remote-context defect. These results reject immediate full-data
promotion but do not yet identify a single architecture root cause.

The next bounded action is read-only. `evaluate_dynamic_v2_fixed_subset.py`
can now record per-step predictions against a corrective velocity defined from
the actual current rollout state to the fixed reachable endpoint; this avoids
misusing the original straight-path teacher after rollout drift. It also emits
the PT-retained target stable-core mask/alignment validity. PT V2 does not retain
the producer's exact fallback-mode string, so that specific label remains
unavailable without returning to source artifacts. A separate metrics audit
summarizes six losses, pre-clip gradient norm, per-head gradients/updates,
runtime and time-bucket exposure. Neither tool changes weights or data.

## 2026-09-10 Dynamic V2 corrected CUDA gate PASS and fixed32 launch

The corrected endpoint-check rerun on real APObind PT and the pinned official
EquiformerV3 backend passed. Archive SHA256:
`4d688b1bf0437f62a8af615969d4350473d99dd0ade9d9796805236f639e2324`.
The 73,201,368-parameter model completed an FP32 reference and two BF16 AdamW
updates; backbone and all six heads had finite nonzero gradients and changed.
Endpoint re-decode error was 0 A, the 266 authoritative peptide pairs stayed
within 1.297--1.384 A, and `CHECK_RC=0`. The earlier 230150 failure was solely
an obsolete checker assumption (`chi velocity == chi endpoint`) after the
apo-near source migration; the model, PT, targets and losses were not changed.

The user then chose a 32-row rather than 64-row memorization probe. The run used
2,048 optimizer updates with three-GPU DDP, effective batch 3, six unit-weight
FM objectives,
`startup_mixture_v1 + apo_near_v1`, no Static context and a controlled
weights-only migration from the protected V4 final checkpoint. Its completion
and matched evaluation are recorded in the newer section above. At 2,048
updates the expected mean exposure is about
192 sample presentations per row; DDP padding makes exact per-row counts
slightly uneven.

## 2026-09-09 Review repair before new Dynamic training

Independent review found that new raw/phase inputs plus the zero-source protein
path expose an exact raw/t velocity relation at positive time. This is a
training risk, not a demonstrated new-model failure or direct TARGET leakage.
The approved repair keeps the new readouts and uses bounded INPUT-only apo-near
protein sources at positive training times, with exact apo at the t=0 boundary.
Rotation teachers are spatial source-to-target geodesics; chi uses the fixed
labelled lift so random sources cannot silently switch the pi-equivalent atom
endpoint. PT and Static are preserved. Capability improvement is unverified.

The prior "1 skipped" count represented a whole official-backend module with
9 test functions. A stale coordinate_aux assertion inside it was discovered
and corrected; it was not evidence of successful auxiliary training. Source
protocol/commit provenance, chi-width plumbing, source-path numerical tests and
raw/phase diagnostics are now implemented. No new server training ran locally.

## 2026-09-09 Decision: replace weak V4 readouts and startup measure

The completed V4 fixed64/evaluation and startup diagnostics are sufficient to
stop repeating the unchanged architecture. The repair does not treat V4's
failures as evidence for changing PT V2, the six physical DOFs, target signs,
loss weights or the constrained integrator. Instead it promotes four bounded,
evidence-linked changes: independent raw plus constrained physical frame
features, scalar-conditioned frame readouts, centered geometric ligand-
rotation readout, canonical/directional protein-chi readout, and explicit
startup-weighted FM time sampling.

Architecture V2 is implemented but has no training result yet. The protected
V4 final checkpoint remains the source for controlled weights-only reuse and
the before-change baseline. New readout heads are deliberately not called
trained when initialized from V4. Promotion still requires a real-PT CUDA
contract and a fresh matched fixed64 2,048-update/evaluation result.

## 2026-09-09 V4 fixed64 source and rollout attribution

Evidence inspected locally: dynamic_v2_frame_v4_fixed64_expandable_gpu123_20260909_110000.launcher.log
and dynamic_v2_frame_v4_fixed64_eval16_gpu123_20260909_194839_evidence.tar.gz.
2048 updates completed; evaluation 64/64, no failures, matching V4 state
protocol, exit zero. This does not establish full-data generalization.

Rollout mean errors: ligand translation 7.9604 -> 4.9210 A, rotation
2.3596 -> 2.3488 rad, torsion 1.3762 -> 1.1244 rad, measured-holo ligand
RMSD 10.2723 -> 8.5322 A. Protein frame translation 5.3116 -> 5.3418 A,
rotation .49026 -> .49069 rad, chi .54014 -> .54052 rad. Protein holo RMSD
mean improves 6.4788 -> 6.3474 A but only 20/64 improve; 1afk and 1afl
account for over 10 A summed improvement, so the mean is not typical success.

Six-DOF wiring is present in dynamic_v2/model.py, loss.py and state.py.
The optimizer includes active heads, but this evaluation archive does not
contain the completed training's per-head update history. No new claim of
every-step head gradients is inferred from source alone.

At t=0, aggregate MSE/zero is .993 for protein frame translation and .996
for rotation; at t=.5 it is .022 and .419. Mean per-sample directional cosine
for frame translation changes .0419 -> .9375. Raw training states use
t*endpoint; the model receives apo/current frame axes, physical frame
translation and time. This permits an easy intermediate-state cue and is
consistent with poor apo-start learning. It does not prove exact division
by t: physical frames are constrained, and no checkpoint input ablation has
run. Uniform t sampling does not explicitly weight the exact t=0 boundary;
absence of an explicit boundary term alone is not a mathematical FM defect.

Ligand rotation reads a mean of ligand equivariant features through a
192-weight linear vector head. It has no explicit centered-position readout
at the final head, though the backbone sees current geometry. This is a
possible readout bottleneck, not proof of incapacity or an SO(3) error.
At t=0 predicted RMS .1232 versus target 1.3623 rad/unit-time, cosine .0286.
Simple amplitude scaling is therefore not a supported remedy.

Chi reads contextual residue features, a rotating-group mean, six quad
distances and sin/cos(current chi). Remote atom features are input projections,
not current atom-backbone embeddings; prot_chi_order is not explicitly used
by Dynamic. These are candidate information limitations, not proof that the
head cannot identify chi or that remote chi explains all failures. At t=0
predicted RMS .0354 versus target .9151, cosine .0540 and sign agreement
.5104. At t=.5 predicted RMS .0395, cosine .0440, sign .5076. Local/remote and
chi-order breakdowns are absent from this evidence and remain unresolved.

All FM coefficients are one, but errors mix A and radians and are
sample-normalized, so equal coefficients do not imply equal gradients.
Task-gradient dominance/conflict has not been measured. Six integrated
updates are present; no obvious missing integrator branch or left/right
rotation convention mismatch was found in this source trace.

Peptide lengths remain within 3.08e-5 A of the reachable endpoint. 1auj has
initial extrema .81682/1.59833 A, retained during rollout; stability is not
complete stereochemical validity. No blanket data exclusion is authorized.

Highest-priority next measurement: use existing weights, fixed q0, a small
near-start time grid and local/remote chi/order diagnostics, measuring
prediction amplitude/direction and state-displacement sensitivity. No new
training, PT rebuild or model enlargement is justified by this audit alone.
Scientific shortcut/conditioning/loss hypotheses remain unconfirmed until
the bounded measurement; no executable code changed in this audit.

## 2026-09-08 1a69 precision follow-up

Evidence: dynamic_v2_projection_failure_20260908_233356_998593_evidence.tar.gz.
Server float32 stalled at 2.3246e-4 A; local float32 reproduced at 2.4641e-4 A,
while float64 passed. Only the geometric solve now uses float64; output frame
dtype, network precision and PT stay unchanged. Five real timepoints passed,
returned-float32 residual max 2.134e-5 A. Local state construction took roughly
0.38--0.55 seconds on CPU; GPU performance remains unmeasured. 53 tests passed,
one external backend skipped. This does not establish all-sample robustness.

## 2026-09-08 1abt closed-cycle infeasibility and V4 repair

Evidence: dynamic_v2_projection_failure_20260908_225104_998311_evidence.tar.gz.
Server V3 scan passed indices 0--24 including 1a7c; 1abt at index 25 failed.
The cycle 28->29->30->31->32->28 has total INPUT bond length 7.358186 A.
With the completed rotations at t=.75, its closure-vector norm is 9.177755 A
(t=1: 10.702271 A). Translations cancel around a cycle, so triangle inequality
proves that no translation-only solve can satisfy these fixed rotations.
The repair permits joint physical-frame translation/rotation correction;
independent raw DOFs and the target-free inference boundary are preserved.
Real float32/64 five-timepoint replay passed. Teacher 1/2/4/8/16-step replay:
max bond residual 8.86e-5 A, max endpoint-coordinate difference 3.92e-5 A.
53 tests pass, one external-backend skip, including an impossible fixed-rotation
closed-cycle regression, residue rigidity and global SE(3) equivariance.
No PT rebuild or checkpoint tensor migration. Old Dynamic weights remain
comparison-only, fresh training is required after server smoke acceptance.

## 2026-09-08 captured 1a7c convergence repair

Evidence: dynamic_v2_projection_failure_20260908_203607_995988_evidence.tar.gz.
First failing sample index 17, 1a7c; bond atoms 2701/2704, residues 339/340,
both movable. Float64 reproduced the failure, excluding float32 alone as its
cause. Full Newton updates repeatedly increased nonlinear residual. Added
Armijo residual backtracking (at most 16 halvings) and increased the outer
budget from 32 to 256 with immediate convergence exit. No tolerance relaxation,
sample exclusion, dependency, PT migration or parameter shape change.
The same real sample passed 5 timepoints in float32/64; float32 maximum
residual was 5.56e-5 A. Teacher rollouts at 1/2/4/8/16 steps passed length
tolerance, but endpoint differences .01--.05 A remain and are not explained
by float32 alone. A 32-residue offset-bond regression reproduces the old
failure; the full suite has 52 passes and one external-backend skip.
Backtracking follows standard sufficient-decrease line search, not a new
protein force field: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html

## 2026-09-08 follow-up correction of the first constrained-frame patch

Review reproduced 0.5376 A motion under zero velocity in a three-residue
protected-follower case, and 1.9928 A remaining length error after the former
128 sweeps on a 256-node chain. The first patch was not sufficient.
The repaired state separates independent raw frames from their physical
constrained decode; a matrix-free coupled solve now checks convergence.
Regression tests cover zero steps/velocity, 1/2/4/8/16 teacher steps, the long
chain and unsatisfiable constraints. Local suite: 50 passed, one external
backend skip. Real PT/CUDA runtime and geometry acceptance remain unverified.
Protein state semantics are now `independent-frame-constrained-decode-v3`;
model weights remain shape compatible, old checkpoints are comparison-only,
and fresh optimizer/scaler/counters are required. PT and Trunk are unchanged.
Earlier spatial-velocity discussion was too strong: fixed-axis exp(t omega)
already has angular velocity omega, so it did not establish an old sign bug.

## 2026-09-08 Dynamic protein state/integrator repair

The fixed64 free rollout and the dedicated 1a99/1avd endpoint evidence located
a real Dynamic defect: raw holo peptide bonds were normal, but an apo-fixed
crosslink/disulfide residue next to a moving independent residue produced
reachable connections of about 27--42 A. The previous peptide-only path
projection also had no matching free-step correction. The implemented repair
retains protected residues outside the independent head/loss mask, derives
their current frames from INPUT covalent connectivity, and applies the same
INPUT-length peptide/crosslink projection in the FM path and integrator.
Protein rotation teachers now use the left-trivialized spatial angular
velocity required by the Lie integrator, rather than a rotvec chart derivative.

No model shapes, PT payload or Trunk changed. The previous coordinate auxiliary
is disabled rather than used as false closed-loop evidence. Six-head amplitude,
alignment, gradient and update diagnostics plus initialization-center and
crosslink metrics were added. Local result: 46 Dynamic tests PASS and one
external-backend test skips; real PT/CUDA verification is pending. The old
fixed64 checkpoint remains protected as comparison evidence and must not be
presented as training under the corrected state semantics.

## 2026-09-08 Dynamic V2 fixed64 training completed; effect gate remains

The standalone new Dynamic completed 2,048 updates over the first 64 APObind
PT V2 rows on four GPUs and saved a denoiser-only final checkpoint.  The exact
evidence package hash matched its sidecar.  It confirms a 72,874,274-parameter
model, no Static context, target-derived pocket curriculum, activation
checkpointing, global batch four, fresh AdamW at 1e-4, and zero weight decay.
Across the sampled rank-0 rows, mean total loss fell from 30.10 in the first
512-step window to 11.05 in the final window; ligand translation fell
15.80 -> 2.73 and protein-frame translation 9.04 -> 3.43.  Other DOF terms were
flat or only weakly improved.  This is useful training evidence but is neither
a matched deterministic evaluation nor a closed-loop docking result.

Decision: do not repeat the 2,048 updates, alter the architecture, or start
formal full-data training yet.  Preserve the checkpoint and run the single
fixed64 evaluation entry that compares all six heads with zero velocity and
executes a target-blind 16-step rollout from fixed q0.  This evaluation addition
is parameter-, checkpoint-, schema- and PT-compatible.

Follow-up evaluator review found a real nested-key bug that made all improved
fractions null, and missing intermediate-trajectory diagnostics. Repaired these,
kept measured holo and reachable metrics explicit, removed the unsupported CPU
device_id from gloo initialization, and bounded per-worker CPU threads. The
execution result now says COMPLETED/INCOMPLETE without implying learned quality.
39 local CPU tests PASS, including entry-level zero-model and failure-output
tests. External PT loading, the real V3 checkpoint and NCCL remain server-only
verification; the prior helper tests did not establish those paths.

## 2026-09-07 Dynamic frame-path geometry repair

Evidence 171331 confirmed pivot transport reduced endpoint maxima to
1.420/1.990 A but row16 retained .585 A compression. CPU evidence 171951
localized that endpoint compression to two unsupervised residues and exposed
valid-frame intermediate compression down to .0526 A at t=.5. Endpoint-only
interpolation was therefore insufficient. Implemented bounded whole-residue
translation projection, differentiated path velocity and the corresponding
coordinate auxiliary correction. Local CPU PyTorch state suite: 24 PASS.
Server real-sample verification pending; no PT rebuild or long training done.

## 2026-09-07 external source-audit follow-up

Fixed singleton-anchor communication by owner redirection, and fed contextual
local atom scalars into chi group readout without new parameters. Strengthened
the real-PT checker from index-zero/any-gradient to bounded six-DOF selection,
FP32 reference, t=0.75 and two bf16 CUDA optimizer updates with per-head and
backbone gradient/update reporting. Added focused regression tests, including
nonzero frame rotation covariance and independent analytic coordinate checks.
No PT rebuild, Static change, loss-weight change or new DOF. State dict shapes
remain loadable; forward behavior changes intentionally, so do not describe
continuation across the patch as an identical experiment. No new Dynamic
trained checkpoint is claimed. Local syntax checks pass; numerical tests are
skipped for missing PyTorch after dependency cleanup. Server CUDA and learned
free-rollout geometry remain unverified. Git diff plus the edited Dynamic
files are the rollback scope; unrelated pending edits must be preserved.

The smallest-complete real-PT CUDA rerun selected APObind row 15 (684 nodes,
28,461 edges) and passed an FP32 reference plus two A100 bf16 AdamW updates.
All six heads and the backbone had finite nonzero gradients and changed; loss
was 57.41 then 51.18. Dynamic parameter count was 72,874,274. This closes only
the standalone single-GPU execution/update gate. Peak allocation was 78.17 GB
without phase attribution. The teacher reachable endpoint had peptide C--N
mean 1.382 A but maximum 5.836 A versus apo maximum 1.384 A. That outlier needs
pair-level attribution before the fixed-set learning gate; it does not yet
justify rebuilding PT or redesigning protein DOFs. The four-step output after
two updates is explicitly untrained and is not a docking-quality result.

The phase-attributed rerun showed that the FP32 no-gradient reference used
7.06 GB peak allocation, while bf16 training updates used 77.57 and 78.17 GB.
The four longest peptide endpoints were supervised/unsupervised frame
boundaries; chi changed none of them, and every raw-holo-valid peptide pair was
<=1.365 A. The resulting implementation interpolates missing-target frame
motion only as q_t context along PT peptide paths and preserves the false loss
mask. Official non-reentrant per-block activation checkpointing is now the
default. Pinned-CPU saved-tensor offload is optional for measured heavy cases,
and bounded spawn DataLoader prefetch uses host resources without multiplying
unbounded queues. These paths await a real-PT CUDA rerun and do not yet
authorize long training.

The first real-PT CUDA attempt established the pinned backend, PyTorch
2.5.1+cu121, isolated PyG 2.6.1 and A100 bf16 imports, then OOMed during the
FP32 reference on loader row zero at about 78 GiB allocated. It did not reach
an optimizer step and is not a model-contract PASS. The checker now scans its
bounded prefix for the lowest graph-pressure single row that independently
covers all six supervised DOF families and prints exact graph size before V3.
This is diagnostic selection only and does not alter a future training sample
distribution. Activation checkpointing or architecture changes remain
unjustified until this smaller representative measurement is observed.

## 2026-09-07 Dynamic V2 follow-up audit and repair

The initial six synthetic tests missed a reproduced zero-rotation NaN gradient,
zero-angle torsion gradient loss, coincident anchor edges, duplicate chemical
edges and almost-zero envelopes on stretched fixed edges. Corrected these;
protein chi's existing coordinate helper now uses differentiable index-copy
and preserves the zero-angle gradient while retaining identical no-grad
coordinates. Ligand apply_order is a per-action rank in the actual PT producer;
argsort was verified correct and was NOT changed to a torsion-ID permutation.

Restored design omissions: local atom context follows current ligand geometry
as well as the supplied pocket; global residues receive apo/current frame axes
and displacement as l=1 inputs; chi head sees absolute apo+delta angles.
Added per-sample FM normalization and the specified reachable-endpoint
coordinate auxiliary; unsupported peptide-loss configuration explicitly fails
rather than silently doing nothing. Optional static adapters are frozen in
standalone mode and DDP handles unused optional branches. Nonfinite gradients
abort before optimizer update; dataset class is spawn-picklable and output
scope follows the exact project outputs/checkpoint hierarchy.

Evidence: 21 targeted tests PASS with official V3, CPU torch/e3nn, numerical
equivariance, CPU bf16, gloo world-size-one two updates with all six heads
changing, endpoint auxiliary gradients, and 1/2/4/8/16-step analytic replay.
Representative model count is 72,875,618. Compile PASS. Broad PT regression
could not import local RDKit and is NOT recorded as passing. No real PT/CUDA,
NCCL multi-GPU or trained trajectory evidence. Full pair-wise Static injection
and learned trajectory geometry evaluation remain incomplete. No PT rebuild,
Static update, server execution, checkpoint overwrite or unrelated cleanup.
New Dynamic is untrained; its added frame-input parameters are not a migration
of historical Dynamic weights. Rollback is the scoped Git diff, not data undo.

## 2026-09-07 Dynamic V2 first implementation

Implemented the first new, checkpoint-incompatible Dynamic path without
modifying PT V2 or Frozen Static: official EquiformerV3 commit-pinned adapter,
72.87M parameter configuration, six-DOF FM state/teacher, unique coordinate
decoder/Lie-Euler integrator, global residue/derived-anchor and pocket-local
atom graph, six separate heads, optional canonical Static context, losses,
real-batch contract entry and standalone DDP trainer. Local synthetic tests
against the official backend pass 6/6. This records implementation evidence
only; no real PT CUDA batch, learning result, rollout or docking result exists.

## 2026-09-07 selected full PT V2 publication closed

The final user-supplied server status reports APObind 10,339/10,339 and
Apo2Mol 24,486/24,486 published and accepted, for 34,825 total PT V2 training
rows. Both full scientific summaries are `PASS`; training and INPUT_ONLY strict
loading covered every row, strict collate completed, and INPUT_ONLY opened zero
targets. No PT build process remained at the status check. The earlier
identity/optional-charge recovery and unsupported-chemistry handling therefore
culminated in two accepted selected roots. Earlier failed and partial attempts
below remain historical evidence and must not be mistaken for current state.

The decision is to stop PT preprocessing and move to the rebuilt Dynamic FM.
No more mixed smoke, full rebuild or repeated scientific audit is planned unless
a concrete consumer-path defect is found.

The prior planned selection count was 34,881, so 56 rows are not represented in
the accepted 34,825 total. Their identities/reasons have not been established
from the supplied status output. This is a manifest/provenance reconciliation
item, not evidence that either accepted root failed its scientific contract.

## 2026-09-06 first full PT failure-source investigation

Archive pt_v2_full_failure_sources_20260905_235516_666692.tar.gz contains the
37 APObind failures and both logs. Counts: 10 nonfinite partial charge, 9 force
field/energy failures, 8 aligned target identity mismatches, 6 embed failures,
4 noninteger bond failures. The 19 seed/bond cases contain Cu/Ru/Fe/Rh/Pt/Co;
the charge cases contain As (3) or Se (7), and local Gasteiger charge calculation
reproduces nonfinite values on all ten. They are not labelled corrupt RAW data.

For 2alv, 2z4w, 3cke, 4ea2, 5ogl, 5u9i, 5uv2, 6g3v, local RDKit 2025.09.3
reproduced non-idempotent canonical identity caused by FindPotentialStereo's
cleanIt mutation after identity hashing. Changed that diagnostic to use a copy;
all eight then pass repeated identity, returned canonical SMILES and ordered
graph UID consistency checks. No global identity definition, label mask or
selection change. Server RDKit 2025.09.4 builder validation remains pending.
Existing successes are protected; their reuse implications must be inspected
before recovery. Apo2Mol has no complete failure ledger because shutdown came
before result collection; its lack of SAMPLE_FAIL log lines is not zero failures.

## 2026-09-04 parallel gate timing-only false failure repaired

Server gate `pt_v2_parallel_equivalence_20260904_164402_880514` passed compile,
parallel/schema/combined contracts and APObind serial + parallel strict builds
(8/8 each, no failures), then failed whole-root equality. Metadata archive SHA256
`84be9691f460a9ebb7079cb30f9f6e20c64ac096ef5f38a93fc3977ece01a990`:
only target_graph differs in each sample; the other nine artifact hashes match.
Target archive SHA256
`2d39a706e269346fc20c45a1de752c3a0e0a973f692cb83ba8451b837ad56199`:
restricted ZIP/pickle structural inspection (not a local Torch forward) confirmed
all 40 tensor storage streams, tensor metadata and other payload fields equal.
The only differences are three symmetry RMSD `elapsed_ms` values per sample.

Repaired the execution checker, not builder or data: canonicalize precisely those
three finite nonnegative timings in a copy for comparison; all other data stays
exact. Raw file integrity checks remain mandatory. New sealed evidence contract
retains raw manifests/hashes and normalized comparisons; old evidence is not
automatically promoted. No schema, model, optimizer, seed, target or sample
selection change and no existing artifact overwritten. Local compilation,
six plumbing tests and two supervisor tests PASS; real Torch serialization
test is mandatory server-side, not claimed locally. Repaired server gate/full
production remain pending. Rollback is limited to the checker/tests/docs;
no data rollback required. Apo2Mol parallel gate was interrupted by the shared
launcher after APObind failed, so no Apo2Mol parallel PASS is inferred.

## 2026-09-04 remove repeated PT acceptance reads

Owner explicitly requested simplification. Full launcher now asks the existing
builder/verify entry for combined strict loading, collate and scientific
acceptance instead of launching a separate second audit. Training tensors are
loaded once and shared across those checks; INPUT_ONLY remains independently
loaded to prove target isolation. CPU work is bounded and final rows preserve
manifest order. Valid sealed equivalence evidence can be reused after an
interruption with exact data/code/runtime/worker bindings, without rebuilding
the eight gate samples. Old unbound evidence triggers a new gate.
Local compilation and four execution-plumbing tests PASS; tests use actual
function ASTs with scientific dependencies mocked because local Torch is not
available. No real-data throughput or server execution is claimed for this
patch. No scientific thresholds, metrics, payload protocols or selection changed.

## 2026-09-04 PT full-build execution acceleration

Owner requested maximum practical PT throughput without changing the scientific
task. Added opt-in spawn workers with resident ESM to the existing bounded
executor and PT root builder, ordered single-parent publication, root locking,
read-only concurrent verification, preserved recovery reports, and a thin
two-root launcher. No alternate PT producer or schema/seed/ESM/target change.
Existing serial API remains available by omitting PT worker devices.
Local compilation and stdlib process tests PASS; Torch-dependent tests and
CUDA byte-equivalence are explicitly server gates, not claimed local results.
Full 34,881 publication and measured throughput remain pending. See `06`.

## 2026-09-04 corrected PT semantic contract passed on server

User-supplied terminal output reports compilation and all nine maintained
schema checks PASS, ending in PT_SEMANTIC_REPAIR_CONTRACT_PASS. The reported
log path is owned by `06`; no independent local file/hash verification is
claimed. The command was CPU-only and exercised synthetic fixtures plus a
small actual Trunk with forward/loss/backward, without optimizer updates.
It validates deployment of the protein-bond/ARG-chi4/ligand-mask corrections,
not full real-data coverage, the trained E2 checkpoint or new Dynamic/RL.
Next is the already-planned bounded affected-real-sample build/replay, then
selected full construction; no new design or selection change was introduced.

## 2026-09-02 FM/RL readiness review: minimal PT semantic corrections

The owner approved correcting three concrete producer semantics, not starting
new Dynamic/RL work: generic proximity protein edges can falsely disable
actions, ARG canonical chi4 was incorrectly pi-periodic, and ligand angular
targets were assigned all-ones validity despite recorded geometric invalidity.
The shared residue template graph plus explicit/specific apo connections now
owns protein topology; ARG chi4 uses 2*pi; ligand validity intersects actual
action/seed/target masks. Raw measured delta and optimized reachability remain
explicitly different assets. Strict loader/validators and protocol bundle UIDs
were updated together. The existing V1 builder defaults remain unchanged.

The synthetic close SER/ALA fixture exercises real RDKit proximity bonding
and the real atom producer: its extra CB--next-N edge is removed in V2 while
coordinates/order and real peptide connectivity remain intact. Genuine links,
disulfides, sequence gaps/TER/insertion codes, ARG pi-motion replay and invalid
ligand masks have regressions. These are local CPU results, not measurements of
defect prevalence in the 34,881 real build candidates. The full server build,
new Dynamic integration/trajectory and RL reward/update are not claimed.

Final local data_v2 regression: 203 passed, 3 skipped; focused semantic tests
26 passed; executable schema contract and changed-file compilation PASS.
Windows native startup instability and exact skip reasons are recorded in `06`.

Existing selection manifests/223 exclusions, source AIDocking, seeds, ESM,
Trunk/checkpoints and completed experiment files were not changed or deleted.
Previous mixed64 PASS remains evidence only for its old protocols. `00` owns
the current next action; `06` owns exact new protocol identities and validation.

## 2026-09-02 PT V2 production selection frozen on server

User-supplied terminal transcript (attachment
`de952c61-c954-459f-ba55-60a0e6c8848f/pasted-text.txt`) reports both root-bound
production freezes PASS and both manifest SHA256 checks OK. APObind admits
10,358 and excludes 156; Apo2Mol admits 24,523 and excludes 67. This closes
35,104 = 34,881 + 219 + 4 without double-counting the V7 profile blockers.
The exact reported roots and hashes are owned by `06`. Evidence level is
locally inspected server transcript, not an independent local rehash of the
server manifests. No full PT payload, ESM or seed was generated by this step.
The next operation is the selected full PT build, strict verification and full
scientific audit; no repeat mixed gate, Trunk change or new Dynamic claim.

## 2026-09-02 PT V2 mixed gate closed on real frozen Trunk

Evidence archive `pt_v2_scientific_continue_20260902_182427_308649_evidence.tar.gz`
has verified SHA256
`fcf01381a5faff4fa77a66b94ec9118585453356b2325aab75dc2a026cd71871`.
It hash-verifies/reuses the already-reviewed 41+23 scientific v3 PASS reports,
then executes the repaired native endpoint path on the exact frozen E2 Trunk
checkpoint (SHA256 `50983c...cc2b5e`) using CUDA with no optimizer update.

All 64 samples pass. Every row consumes the canonical seed and native V2
endpoint sources, has nonempty Sparse edges/Z_lr, finite positive loss and
finite positive gradient over 1,437 gradient tensors. Loss range/mean is
1.1689/2.3713/7.0809; gradient-norm range/mean is 6.4682/33.4405/299.3477;
Sparse edges range/mean is 300/1195.7/2048. These are execution diagnostics,
not a matched V1-vs-V2 quality comparison or optimizer stability result.
The torch.load FutureWarning is not a data/model failure because the checkpoint
is a protected project artifact, but safe-load modernization remains ordinary
maintenance outside this gate.

The mixed PT gate is now closed: positive64 publication, expected negative64
fail-closed behavior, unsupported4 capability boundary, scientific replay and
Frozen-Trunk forward/loss/backward all have evidence. The next authorized step
is production-manifest freeze, not another mixed diagnostic. Full Dynamic is
still PLANNED_ONLY and full PT publication remains unexecuted.

## 2026-09-02 Scientific v3 server PASS; native PT endpoint bridge repair

Verified uploaded 165850_308581 archive hash
`7ae5f0c95d8a702305dc9973a0ea8fdfeeee331afb0cf6d3970b1bb201f27b6e`
and internal scientific output hashes. Contract/mapping/mask checks pass 64/64;
coordinate chi errors <=4.14e-7 rad; sidechain replay improves on 63/64, one is
unchanged/no evaluable chi. APObind means frame-only/frame+chi=1.1896/0.5229 A;
Apo2Mol=1.1285/0.4407 A. APObind peptide >2 A counts are holo 8/17613 and
replay 8/17411; different denominators mean these are NOT proof of identical
fractured pairs. Apo2Mol has zero in both. Ligand reachability >2 A cases
1a4h/1a7x remain report-only, no automatic exclusion. This is endpoint replay,
not a learned protein trajectory or perfect DOF reachability claim.

The first Trunk sample 10gs then fails `FROZEN_TRUNK_GRAD_EMPTY`. The old
endpoint selector only recognized V1 schemas/meta; V2's valid canonical holo
coordinates therefore had invalid loss labels and produced zero losses. The
minimal adapter now stamps V2 provenance only in TARGET-visible views and
accepts exact canonical targets only with matching ligand identity/order and
TARGET-only gauge. No fabricated V1 metadata, broad catch or zero-gradient
waiver. Audit reports endpoint validity/source and no-eligible-supervision
explicitly before backward. A real local producer/adapter/collate/model/loss
regression passes; data_v2 187 pass / 2 Windows skips. Real checkpoint/CUDA
compatibility remains pending. New continuation option reuses hash-verified
same-root scientific PASS reports; full PT and new Dynamic remain unexecuted.
No model tensor, target, PT UID/schema, seed or AIDocking change occurred.

## 2026-09-02 Scientific audit v2 -> v3 (no PT rebuild)

Uploaded 161803 launcher log confirms 41+23 positives verified and 49+15
negative controls rejected for their frozen reasons. The subsequent scientific
diagnostic archive SHA256 is
`ab47589098eb01f8949518a27140737cabf6e62d0527c86ca4f68d98c1382b52`.
Its old audit reports 61/64 contract passes: 1gni/1lyx/2bfy__1__1.A__1.E trigger
incorrect mapping/frame checks. A missing N/CA/C frame does not imply an
unmapped residue; masked frame-origin zeros need not equal graph CA/centroid.

Old sidechain oracle means (frame-only -> frame+chi) were APObind
1.1896 -> 1.5223 A and Apo2Mol 1.1285 -> 1.4204 A, worsening on 63/64 cases.
Do NOT use those numbers to reject the protein DOF design: real-producer local
replay shows a sign mismatch at the PT-dihedral -> legacy Rodrigues boundary
(physical +0.7 gives target delta -0.7, old replay max atom error 1.2884 A).
Audit v3 converts the angle at that boundary and measures final-coordinate
dihedral closure. Existing arithmetic closure tests missed this bug.

Mapping denominators and atom-label scope now use the common-residue mapping;
valid frame-origin corruption remains a hard failure. Only scientific audit,
its tests and the continuation command change. No target/schema/seed/Trunk or
legacy Dynamic change; actual server PT tensors are not mounted locally.
Corrected 64-case geometry and Frozen Trunk checks remain pending. Do not claim
full PT or new Dynamic promotion from synthetic tests alone.
Local verification: data_v2 171 passed / 2 Windows platform skips, mandatory
schema/coordinate executable PASS, continuation Bash syntax and embedded Python
compile PASS. PT producer, loader and legacy protein rotation files match the
original positive PT code snapshot hashes. The Linux continuation itself still
requires the server's PT/checkpoint files and has not been claimed as executed.

## 2026-09-02 Repair: mapping admission before seed, preserve positive PTs

The v4 rawfix mixed run suffix `20260902_153424` reached negative controls.
Root0 reported 49/49 rejection, but `5hlm` failed embedding before the intended
mapping-ratio gate. Neither a new bad-data decision nor permission to accept any
failure follows from this. Reuse the actual mapper and unchanged 0.80/20 /
injectivity gate before seed/ESM; keep strict expected-reason matching.

Successful v4 PT tensors/build identities do not change. A fresh mixed audit
may reuse verified positive roots via `MFD_REUSE_POSITIVE_RUN`; it stores both
original producer code evidence and current audit code evidence, preserves old
negative failures and runs fresh negative controls. Existing v3 artifacts are
not eligible. Mandatory contracts pass; local data_v2 162 pass / 2 skips. The
server-specific corrected rejection and remaining oracle/Trunk stages remain
pending. Frozen Trunk, Dynamic, seed policy and AIDocking were not changed.

## 2026-09-02 Repair: apo raw residue names must not come from canonical atom names

The post-UID-fix server read-only verification of mixed run suffix
`20260902_142119` failed on `prot_res_resname_raw` within INPUT. This is not an
allowed metadata collision. The atom sidecar intentionally publishes canonical
`prot_atom_resname`, while the residue graph retains raw PDB names separately.
The protein geometry producer incorrectly treated the canonical atom name as raw.
A local SEP fixture reproduced graph raw=SEP/modified=1 versus atom raw=SER/
modified=0, including an incorrectly enabled chi action.

The repair reuses the graph's apo parser for raw/canonical identity and modification
flags, checks index/identity closure, and applies the existing conservative chi
action rule. No modified-residue flexibility policy is newly introduced. The
loader's equality gate is also reused before publication. Protein geometry
producer protocol v4 binds the change into sample/root build UIDs. Failed old
artifacts are protected evidence, not inputs to be silently repaired or admitted.
The required next action is a fresh same-selection mixed run, not a full rebuild
of AIDocking, a new scientific experiment, or new Dynamic training.

Local regression outcome: mandatory schema executable PASS; `tests/data_v2`
152 passed / 2 skipped, including real graph/atom-sidecar serialization tests.
The exact affected server residue IDs/count remain unmeasured; server mixed
execution under the repaired protocol is pending.

## 2026-09-02 Repair: shared protein order UIDs are metadata, not target inputs

After the target-chemistry repair, APObind reported 41/41 positive publications
and zero sample failures; Apo2Mol had reported 23/23. Post-build verification
then exposed a loader mismatch: the real endpoint carries the two apo-owned
protein order UIDs but the test endpoint omitted them. The loader incorrectly
rejected these shared index-space attestations as INPUT/TARGET collisions.

The repair admits only identical, nonempty string `protein_residue_order_uid`
and `protein_atom_order_uid` from `protein_endpoint_target`. Their merged owner
remains INPUT; target coordinates, masks and other metadata cannot overwrite or
populate INPUT. All other collisions still fail. The producer-backed mandatory
schema check and serialized loader regression now cover this boundary. Existing
PT payloads and build UIDs are unchanged and can be reverified in place without
rewriting them. No full PT or downstream training is authorized by this repair.

Verification: mandatory schema executable PASS; loader tests 34 PASS; complete
data_v2 tests 141 PASS / 2 skips in an isolated local CPU dependency overlay.
The complete suite also exposed and fixed a test-only pre/post-SDF identity
fixture mismatch. Real server post-build verification remains to be run.

## 2026-09-02 Repair: PT target is a coordinate carrier, not chemistry authority

The post-seed-fix mixed rerun published 63/64 positive samples. Its sole failure
was APObind `3uph`, rejected because the PT builder independently canonicalized
the target SDF and compared its stereo-sensitive identity UID with the identity
artifact. This contradicted the already-frozen AIDocking manifest-6 contract:
the paired identity SDF owns chemistry, while the target SDF carries coordinates
in the verified identity artifact order after exact ordered non-stereo checks.

The durable repair is to reuse the AIDocking admitted-pair reader and move only
target XYZ through the explicit artifact-to-PT-canonical permutation. The
builder still requires the AIDocking identity UID, artifact order UID, a full
permutation, finite target coordinates and canonical atom-count closure. No
target-derived chemistry, best-match remapping, first-match fallback or sample
special case is allowed. The failed rerun remains audit evidence; a fresh mixed
run is required.

## 2026-09-02 Decision: keep seed pragmatic; keep supervision strict

The first real manifest-5 mixed build did not pass: 31 of 68 attempted positive
rows published and 37 failed. The failures resolved into 30 RDKit
symmetry-pruning/RingInfo cases, four metal-coordination seed-chemistry cases,
one finite but non-converged MMFF case, one observed-residue-order case and one
hydrogen-inclusive target-atom indexing case. The negative, scientific and
Frozen-Trunk stages did not execute, so the run is retained only as failure
evidence.

The durable policy is the mainstream ML docking boundary: a ligand seed must be
deterministic, finite, topology/order/stereo preserving and holo-independent; it
does not have to prove force-field convergence or global minimum energy. The
historical ETKDGv3 route stays first, followed by bounded deterministic
fallbacks. Metal/cofactor chemistry not supported by the ordinary RDKit
seed/force-field route is preserved upstream and reported as
`FULL_PT_UNSUPPORTED_SEED_CHEMISTRY`, not special-cased into the training set.

By contrast, protein residue/atom ordering, heavy-atom index closure, peptide
topology, frame/chi targets and INPUT/TARGET visibility remain fail-closed.
Observed PDB order and explicit covalent peptide bonds are authoritative; no
numeric re-sort, target truncation/padding, hydrogen mismatch or fabricated gap
bond is allowed. The mixed gate is now 64 positive builds + 64 fail-closed
negative controls + four unsupported-seed evidence rows. This changes PT build
identity and requires rebuilt PT; it does not change model tensor shapes,
Frozen-Trunk weights, Dynamic, DOFs or the immutable AIDocking roots.

## 2026-09-02 PT V2 pre-smoke review: confirmed failures repaired

Independently reproduced the external review's three test failures: two
collinear SER chi fixtures and one obsolete protein-coordinate key. Additional
code inspection confirmed the missing Frozen-Trunk seed aliases and the audit's
incorrect uniform 2*pi wrap. Fixed these without relaxing target/no-leak checks,
and added strict inverse/content-bound artifact-to-canonical mapping validation.
The new regressions cover malformed maps, missing/invalid seed provenance,
actual packed Static seed consumption, pi/2*pi replay and invalid periods.

The isolated Windows CPU run reports 126 passed, 2 platform skips, 0 failures;
schema-v5 executable contract and audit CLI import also pass. This replaces the
previous compile-only confidence, not the missing server mixed132 evidence.
No trained model, optimizer, source AIDocking or historical PT was changed.
Scientific contract PASS and finite Trunk forward are not geometry/quality
promotion. Matched V1/V2 quality, ligand rigid-pose decomposition, and binding a
code snapshot into production build identity remain pre-full-PT decisions;
mixed132 records code hashes but does not itself settle those gates.

## 2026-09-02 Historical decision: initial manifest-5 mixed132 gate

This section records the pre-execution contract and is superseded by the
post-failure pragmatic-seed decision above. In particular, fixed4 are now
unsupported-seed evidence rather than positive build candidates.

The corrected V1 field inventory and frozen V7 AIDocking evidence were resolved
into one strict manifest-5 PT path rather than a second data framework. The
formal builder no longer invokes the legacy endpoint producer that could
truncate, pad or zero-fill malformed frame/chi targets. Canonical-heavy ligand
mapping, five Static chemistry inputs, apo-only all-valid frame/chi action
topology, observed peptide continuity and target-only aligned frame/chi/full-atom
endpoints are explicit artifacts with fail-closed validators. Legacy field names
exist only in the Frozen-Trunk compatibility adapter.

This decision is `IMPLEMENTED_NOT_SERVER_EXECUTED`. The minimum promotion gate
is exactly 132 cases: frozen positive64, disjoint negative64 fail-closed
controls and fixed4 Torsion-v3 regressions. Positive/regression builds must pass
scientific replay and Frozen-Trunk forward/loss/backward; all negative controls
must fail without root publication. No full PT cache and no new Dynamic are
authorized before that evidence is reviewed.

## 2026-09-01 PT V1 inventory decision: canonical-heavy V2 requires explicit rebind

The corrected 64-sample PT V1 inventory used 32 APObind and 32 Apo2Mol rows
from the historical-cache/frozen-AIDocking intersections and bound the frozen
Static checkpoint SHA256
`50983c7412448d9a4f9141fbb4226b9eb3cf095f480e0b791e6b4e7d34cc2b5e`.
Retry4 completed 64/64 reads with zero sample failure and immutable upstream
root hashes. NumPy-aware model-domain inference found 31 exact V1/AIDocking
ligand-count matches and 33 non-exact rows. For every non-exact row, the V1
model count equals the AIDocking raw source count and the difference to the
published heavy-artifact count equals the authoritative dropped-source count.

The durable decision is that these are not bad samples and must not be deleted.
They expose a real historical V1 raw/all-atom versus V2 canonical-heavy index
migration. V2 remains canonical-heavy; the builder must publish an explicit,
validated rebind instead of copying legacy indices or maintaining an implicit
first-wins view. Retry3's earlier apparent mapping PASS was invalid because its
audit did not recognize NumPy graph arrays. Retry4's 256 generic shape warnings
were separately identified as edge-space/N+1-pointer audit false positives and
do not represent sample corruption.

## 2026-09-01 Decision: E2 passes matched fixed512 and freezes Static Trunk

The epoch-2 component from the three-epoch cap-2048 recall-safety adaptation
was evaluated on the exact historical fixed512 authority
(`manifest sha256=8e2cfdc00b33e8ea12bbdac51998c85726ed77e138a2e9a5b11181d86503a76e`).
The calibration/evaluation split, `tau_low=-1` and cap 2048 were frozen; no
held-out tuning was performed. The evidence archive hash passed and the replay
used checkpoint SHA256
`50983c7412448d9a4f9141fbb4226b9eb3cf095f480e0b791e6b4e7d34cc2b5e`.

On the 254 valid held-out rows, E2 achieved 87.40% Sparse-given-Broad pair
recall and 84.30% end-to-end U8 pair recall, versus 86.96% and 83.89% for the
pre-adaptation E9. Apo2Mol/APObind/high-cost conditional recall changed from
93.36%/83.05%/77.44% to 93.91%/83.41%/78.11%; 7-8 A pair recall changed from
77.96% to 78.44%; >=10 A pollution changed from 49.81% to 49.71%. Broad pair
ceiling remained effectively unchanged, conditional residue recall and ligand
atom coverage remained 100%, and high-cost cap-hit remained 87.5%.

These matched improvements validate E2 without supporting further epoch
stacking: gains are consistent but small, and the remaining high-cost deficit
is principally cap-bound under the current recall-first contract. Static is
therefore frozen as `TRAINED / FIXED512_VALIDATED / DOWNSTREAM_READY` at:

```text
/home/dataset-local/data_local/wuzheyu/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt
```

This decision promotes the Static artifact for downstream integration, not a
completed docking system. Dynamic interface loading, generated-coordinate use
and blind closed-loop docking remain unvalidated and must not be inferred from
the Static fixed512 result.

## 2026-09-01 Result: cap-2048 recall-safety three-epoch adaptation completed

The E9 same-architecture weights-only adaptation completed three full epochs,
23,373 optimizer updates and 31,164 selected samples per epoch. Runtime used
the 247,105-parameter Workspace8 Head, repaired recall-safety route,
`tau_low=-1`, cap 2048 and Sparse target weight 0.05. It ended rc=0 with no
OOM restart, traceback, nonfinite/catastrophic skip, AMP overflow or
anchor-cap infeasibility. Peak observed allocation was about 63.9 GiB.

Epoch-pooled trends were modest but coherent: Global/PF/Sparse distance losses
all decreased, Workspace logit gap increased, overall and shell pair recalls
increased slightly, >=10 A pollution and selected-pair count decreased
slightly, while residue recall and ligand-atom coverage stayed 100%. This
supports stable joint adaptation but not a claim of held-out improvement or
Trunk completion. The fixed512 replay of epoch 2 is the required next decision
point, especially for APObind and the high-cost quartile. No further epoch is
authorized before that comparison.

## 2026-08-31 Decision: E9 recall-safety cap 2048 selected and smoke passed

The formal ten-epoch Phase-II run completed, but its primary runtime diagnostics
prove that the actual Broad-to-Sparse selector was `threshold_v1`, not the
`recall_safety_v1` value present in its YAML/args metadata: residue and ligand
safety-anchor counts and core/boundary provenance remained zero. The root cause
was not the selector implementation or the YAML. The trainer omitted
`static_workspace8_selector_protocol` and `static_workspace8_tau_low_logit`
while constructing the integrated field configuration, which silently selected
constructor defaults.

The run is therefore valid training evidence for the 247k Head, jointly updated
Pairformer and Sparse stack under threshold routing, but it is not evidence for
recall-safety routing. Its E9 component checkpoint is preserved as a useful,
shape-compatible warm start. The integration is repaired by forwarding the two
fields and fail-closed validation of protocol, thresholds and cap.

The repaired fixed512 E9 replay then completed with server CUDA contracts,
manifest/hash verification, four-GPU evaluation and nonzero anchor provenance.
At cap 1024, recall-safety improved conditional residue recall from 82.44% under
threshold routing to 100%, but conditional pair recall improved only from
72.36% to 74.16%. End-to-end pair recall was 71.55%; APObind and the high-cost
quartile reached only 65.72% and 54.54% conditional pair recall. The high-cost
quartile hit the cap on every valid row. This closes the executable routing bug
but does not pass the pair-recall promotion gate. The next authorized action is
the same-manifest, weights-frozen 1024/1536/2048 cap sweep. If training follows,
it is a routing-semantics migration with weights-only loading and fresh
optimizer/scaler/counters, never an exact resume.

The subsequent frozen-weight cap sweep compared 1024, 1536 and 2048 using the
same calibration/held-out split. Calibration selected 2048; held-out
conditional pair recall rose from 74.22% to 86.96%, end-to-end pair recall to
83.89%, and 7-8 A pair recall to 77.96%. The mean selected graph grew from 908
to 1,324 pairs and >=10 A pollution from 41.81% to 49.81%. APObind improved
from 65.75% to 83.05%, while high-cost improved from 54.60% to 77.44% but
remained cap-bound on 87.5% of rows. Cap 2048 is therefore the smallest tested
point that reaches the owner's overall 85-90% recall-first target. It is
selected for one bounded memory/gradient smoke and is not claimed sufficient
for every high-cost case.

The subsequent 200-update smoke completed normally over 800 samples. Runtime
configuration and provenance confirmed a same-architecture E9 weights-only
start, 247,105-parameter Workspace8 Head, `recall_safety_v1`, `tau_low=-1`,
cap 2048, and Sparse loss ramping from zero to 0.05. All 200 optimizer steps
executed; there were zero OOM, catastrophic, bad-step and AMP-overflow events;
peak allocation was about 33.8 GiB; and a run-local Trunk checkpoint was
written. Mean Workspace U8 pair recall was 89.20%, residue recall 100%, and
ligand-atom coverage 100% on the smoke stream, but these are training-stream
diagnostics rather than held-out promotion evidence. The smoke therefore
closes the engineering gate and authorizes one natural full-dataset adaptation
epoch from the original E9 source, followed by fixed512 evaluation.

## 2026-08-14 Decision: promote 247k Workspace8 Head to formal Phase II

The owner accepted the matched fixed64 C/D outcome as sufficient to stop
additional Workspace8 diagnostics.  Formal Phase II now uses the
247,105-parameter `capacity_upper_bound_v1` readout and jointly trains the local
Pairformer; the 13,281-parameter `small_v1` readout is no longer the formal
Phase-II choice.  The first attempted long run (`20260814_155440`) retained the
old small-Head overlay and is rejected as a configuration launch, not a
scientific result.  It must remain as evidence and must not be resumed.

Promotion changes only the Workspace8 Head state-dict shape.  E6 loading is an
intentional Head-only weights migration with fresh optimizer/scaler/counters:
all non-Head Static tensors are exact-load authority, while only
`static_trunk.workspace8_pair_head.*` may be skipped/reinitialized for shape
change.  Routing, targets, losses, PT/cache inputs and Dynamic-off semantics are
unchanged.  A 300-update engineering smoke is the sole remaining gate before
the formal ten-epoch run.

## 2026-08-13 Result: fixed64 A/B rejects current rank loss and authorizes C

The matched dropout-free A/B completed 2,048 optimizer updates per arm over the
same 64 rows. Both runs and post-replays completed normally with no runtime
skip, and only the six existing Workspace8-head tensors changed. Arm A used
balanced BCE; arm B differed only by adding the frozen hard-positive/far-negative
ranking loss at weight 1.0.

At the strict threshold-zero/cap-1024 replay, A improved the E6 source from
0.6811 to 0.7413 conditional pair recall and reduced >=10 A pair pollution from
0.3841 to 0.3145. B reached higher conditional residue recall (0.9554 versus
A's 0.8954) but lower pair recall (0.7202), higher >=10 A pollution (0.3863),
and much higher cap-hit (0.7031 versus 0.4063). B's threshold-free pair AP was
only 0.0087 above A, while top-1024 U8 recall was 0.0391 lower and its U8-vs-far
mean-logit gap was 2.1920 versus A's 5.1531. Hard-margin violation remained
about 99% in both readouts.

Neither arm reached the strict memorization requirements of 0.95 conditional
pair recall, 0.98 conditional residue recall, <=0.10 >=8 A pollution and <=0.05
>=10 A pollution. The result rejects the current rank loss as the next mainline
change, but does not prove that `pf_z` lacks the needed information. A larger
BCE-only Head C on the identical frozen fixed64 protocol is the smallest next
diagnostic. It is frozen as a 247,105-parameter pointwise capacity upper-bound
probe rather than a small incremental expansion. A clear C success supports a
readout expressivity bottleneck. A healthy but failed C supports insufficient
separability for the frozen-`pf_z` plus pointwise-MLP readout; it does not by
itself prove that `pf_z` has no useful information. Phase-II Sparse remains
deferred.

The first final audit failure was metadata-only: an old compact checkpoint cfg
omitted `static_ligand_geometry_dropout`, while immutable runtime args recorded
the effective value as zero. This did not affect training. The checkpoint
metadata whitelist and legacy audit fallback are hardened without changing
model shapes, losses, data, or completed checkpoints.

## 2026-08-12 Decision: Workspace8 fixed64 diagnostic before Sparse

The fixed512 replay did not justify immediately enlarging Workspace8 or blaming
`pf_z`: observed U8 pair recall combines representation, head capacity, BCE
supervision and ordering/threshold effects. The smallest decisive experiment is
two matched 64-sample overfit arms. Arm A keeps the current 13,281-parameter
head and balanced BCE; arm B changes only by adding hard-positive versus far
negative ranking. `pf_z` is detached in both. Before execution, review found
that detach alone did not freeze its values because train-mode Static feature
dropout remained active. The maintained v2 diagnostic therefore disables the
three configured Static dropout paths in both arms and adds threshold-free
ranking diagnostics alongside the strict threshold-zero gate. A larger head C
is contingent on both dropout-free arms failing and is not implemented yet.
The denoiser and Phase-II Sparse training remain deferred until this result.

The initial server launch reached no optimizer step. Both rank-0 processes
loaded the explicit manifest but failed to publish the canonical per-run DDP
manifest; rank 1 polled for that file while rank 0 entered the barrier. This was
an execution bug rather than a Workspace8 result. The explicit-manifest path
now atomically materializes `selected_ids_manifest.json` before the done marker,
with a regression contract. The failed output root is diagnostic evidence only
and must not be interpreted as an A/B outcome.

## 2026-08-12 Decision: checkpoints are permanently module-separated

The owner retired mixed Trunk+denoiser model checkpoints for all new training.
The durable rule is `train who, save who`: Trunk-only and denoiser-only runs
save only their own component; genuinely joint training may use one explicitly
named joint checkpoint. Names encode `trunk-only`, `denoiser-only`, or
`joint`. `static_fusion.*` is owned by the denoiser
because it adapts Static outputs into the state-dependent path.

Periodic checkpoints stay under the run that created them. The shared
`outputs/ckpt/{trunk,denoiser}` tree receives only the terminal checkpoint from
normal completion, graceful stop, or a successful emergency save. Historical
`ckpt_interrupt_E6_S63228.pt` is a protected legacy mixed source and may be
split non-destructively, but is not precedent for future serialization.

## 2026-08-12 Result: historical E6 component split passed

The protected source checkpoint SHA256
`0a4c09eed5d144ac29bbf6fb1979e81fe713e3c68723bec42c88b7d18654faa0`
was split without modifying or deleting the source. The Trunk artifact contains
1,447 `static_trunk.*` tensors and has SHA256
`869139612590a74fa3265053e858f0a5077d23dc577aff119269dba883bfe780`.
The denoiser artifact contains the 466-key complement, including
`static_fusion.*`, and has SHA256
`fc8900066a0077d18f7c67660bee60ac94ff83f5ed1cb0f49338fd4cc4bff504`.
Both carry pair UID
`2a9fbbae723869b7f3c3afe5000abc63b19027cd2043f28b7b1bdb2768714064`.
Reloading and merging the pair reproduced the complete 1,913-tensor source
state bit-for-bit. These two files are intentionally weights-only and do not
authorize restoration of optimizer, scaler, RNG, counters, or exact-resume
state.

## 2026-08-12 Decision: Workspace8 becomes recall-first Phase-II proposal

After FRONT was stopped at `ckpt_interrupt_E6_S63228.pt`, the project froze the
Phase-II role split: Workspace8 proposes a deliberately high-recall local graph;
Sparse Cross/recycle/Distance refines it into `Z_lr`. `recall_safety_v1`
protects one prediction-only best pair per Broad residue and ligand atom,
unions core and boundary score bands, never fills unused capacity, and fails
closed if anchors alone exceed the cap. GT/holo geometry is audit/loss-only and
cannot rescue forward edges. Pair recall remains an empirical training
question; only conditional residue preservation is structurally guaranteed
when the anchor cap is feasible. Status is `IMPLEMENTED / LOCAL_TESTED /
SERVER_REPLAY_EXECUTED / PHASE2_SMOKE_NOT_RUN`.

## 2026-08-12 Result: Phase-II fixed512 routing replay

The replay used E6 checkpoint SHA256
`0a4c09eed5d144ac29bbf6fb1979e81fe713e3c68723bec42c88b7d18654faa0`
and a deterministic 512-row cost-stratified manifest (256 rows per PT-V1
cache root) with SHA256
`8e2cfdc00b33e8ea12bbdac51998c85726ed77e138a2e9a5b11181d86503a76e`.
The first 256 rows alone selected `tau_low=-1.0, tau_core=0.0, cap=1024`;
the remaining 256 were evaluated once without tuning. Of 512 rows, 510 were
evaluable, one was coverage-ineligible and one had no U8 positive.

On held-out evaluable rows, `recall_safety_v1` achieved 1.0
Sparse-given-Broad residue recall, 0.7345 Sparse-given-Broad pair recall,
0.9418 end-to-end U8 residue recall and 0.7087 end-to-end U8 pair recall.
The 7--8 A residue/pair recalls were 0.9000/0.6225. The same-cap historical
threshold selector reached only 0.7672 end-to-end residue recall. The chosen
selector deliberately accepts pollution (0.4300 of evaluable selected pairs
were >=10 A) to satisfy the recall-first requirement.

The anchor-constrained oracle at cap 1024 reached 0.9783 conditional pair
recall on calibration, while the predicted selector reached about 0.73. Thus
1024 capacity is not the principal aggregate limitation; current Workspace
ranking is. APObind and the high-cost tail remain the main risk: held-out
conditional pair recall was 0.6489 for APObind and 0.5323 for the high-cost
quartile, with cap-hit 0.9141 and 1.0 respectively. This authorizes one
bounded Phase-II training smoke, not a formal long run. Evidence archive
SHA256:
`4d55f2320692672df658dc66adde8ea5c7c9b49776e1e9578fe858e226a03125`.

## 2026-08-12 Result: PT V2 V7 full lightweight preflight frozen

The formal V7 preflight traversed both immutable AIDocking V2 roots in full:
10,514 APObind plus 24,590 Apo2Mol samples. It used 24 bounded workers and
completed 35,104/35,104 sample audits with zero timeout, zero worker crash and
129 normal worker recycles. All root manifests were unchanged across traversal.
The evidence archive SHA256 is
`51c1bae5ede5d90831638c2e9e7516199ccba8755b577540f8b95260ac94a59f`;
the deterministic semantic tree SHA256 is
`c42ec4d4ac7923edabc4e2286976bd9ff5325c6d1ff1b50e2fa9ecd38e186662`.

This run closes the earlier 68 preflight-only RDKit shared-molecule mutation
false failures and the four metal-coordination non-separating rotor cases.
Torsion protocol `coflowdock_ligand_torsion_v2_protocol_v3` passed all 35,104
rows with one frozen signature, zero invalid actions and zero topology/UID
contract failures. The four fixed regression samples remain valid ligands;
only candidate axes that fail to separate the selected heavy graph are omitted
from action construction.

The final lightweight positive pool is 34,885. The 219 unique current-builder
blockers consist of 135 mapping-only, 80 C-alpha-only no-frame rows, three rows
with both conditions and one mapping-plus-too-few-common-residues row. These are
profile/admission findings, not AIDocking deletion decisions. The 0.80 mapping
gate remains frozen, and holo atoms must not be used to synthesize missing apo
frame/chi geometry.

The deterministic selector emitted 64 positive mixed-smoke rows and 64
disjoint negative fail-closed controls. The next gate is not another lightweight
preflight: it is completion of the four PT builder hardening contracts followed
by a mixed deep PT smoke, explicitly appending the four fixed Torsion-v3
regressions. Full PT publication remains unauthorized until that smoke passes.

## 2026-08-09 Decision: train Static front before Sparse takeover

After the V6C Workspace8 head-only S500 and S1000 probes, the user changed the
next milestone. The earlier automatic A1->A2->B takeover remains implemented
for reproducibility but is superseded for the current run. The current Phase I
jointly consolidates Global/Route/Broad, Global/PF distance and Workspace8,
while Sparse Cross and Dynamic are excluded. This isolates the question
"where is the binding region and which U8 atom-residue pairs form a clean local
workspace?" before asking Sparse Cross to encode that workspace as `Z_lr`.

This is a training-design decision, not evidence that Workspace8 is already
accurate or superior to the old selector. Promotion to Phase II requires a
post-training audit of Broad shell recall, Global/PF distance, Workspace8
pair/residue recall and precision, >=8/10 A pollution, selected-size
distribution, cap-hit and emergency behavior.

## 2026-08-09 Gate12 decision and V6C Workspace8 implementation

The fixed-512 Gate12 audit found mean Broad size 117.11, Broad U8 recall 93.59%
and current Sparse U8 recall/precision 75.40%/55.79%. Reusing the unchanged
mandatory-fill selector with GT-ranked Broad and GT-perfect selector scores
still produced 29.12% outside-U8 residue fraction and 35.70% outside-U8 pair
fraction. The 768 cap was not active in the oracle. This is evidence for a
selector-structure floor, not evidence that Distance, Pairformer, or Broad
capacity should be removed.

Durable decision: V6C introduces a separate heavy-aware Workspace8 admission
readout and variable-size selection while preserving the continuous C-alpha
distogram geometry backbone. Broad capacity remains frozen. Route remains a
coarse whole-protein proposal mechanism and loses mandatory final-Sparse quota
authority only after readiness-gated takeover.

The migration source is the V6B PT-V1 checkpoint at E17/S192441. Preflight
confirmed all old model tensors are reusable but the serialized Adam groups do
not contain parameter names. Therefore the honest migration is exact reuse of
all old model weights plus new-head initialization and a fresh optimizer. An
unverifiable optimizer-index remap is explicitly rejected.

Status: design evidence `EXECUTED`; V6C code `IMPLEMENTED` and locally compiled;
server contracts, smoke, training and fixed-manifest post-training validation
remain pending.

## 2026-08-05 Result: APObind Manifest-6 Mixed Smoke Passed

The fresh dataset-validation root
`APObind_v3_AIDocking_V2/validation/apobind_mixed_smoke_manifest6_20260805_164918`
published 59/59 selected samples under
`coflowdock-aidocking-v2-manifest-6`: 16 RAW-preserved, 16 unique recovery,
16 stereo recovery and 11 repair11. The post-build audit reported zero build
failures and no published explicit hydrogens. This validates the
`RemoveAllHs` heavy-only repair across every APObind production authority
class represented by the frozen selection. It supersedes the failed
manifest-5 mixed smoke as the promotion decision, while retaining that failed
run as root-cause evidence. It authorizes a full frozen AIDocking V2 build,
not PT V2 publication or model training.

## 2026-08-05 Result: APObind Mixed Smoke Found Explicit-H Contract Drift

The first frozen-workspace APObind mixed smoke selected 59 samples: 16
RAW-preserved, 16 unique recovery, 16 stereo recovery and all 11 repair11.
Every recovered/repair sample published (43/43); every RAW-preserved sample
failed (16/16) with `ARTIFACT_HEAVY_ATOM_MAPS_TO_RAW_HYDROGEN`. A focused
read-only diagnostic proved that RDKit `RemoveHs` retained all mapped/protected
explicit H in those samples, while `RemoveAllHs` retained zero. The authority
manifest, recovered chemistry and evidence moves were not implicated.

The durable decision is to enforce the intended heavy-only contract with
`RemoveAllHs` in source-order identity, canonical identity and temporary
conformer cleanup, and to bump AIDocking to manifest-6 plus the affected
torsion/conformer protocols. The failed manifest-5 validation directory is
historical evidence; it is not edited or promoted. A fresh manifest-6 mixed
smoke is required.

## 2026-08-05 Result: First APObind Official-CCD Fixed16 Run Found An Altloc Enumerator Defect

The run `apobind_fixed16_official_ccd_revalidation_20260805_094230` passed
14/16 samples through exact entry/CCD hashes, 0 A coordinate mapping,
historical mapping agreement, official-CCD strict sanitization and stereo
validation. `1ado` and `1ajq` failed with `ATOM_ID_AMBIGUITY` because the
generic entry enumerator combined repeated atom-site rows from alternate
conformations. This is not evidence of a CCD chemistry, valence, mapping or
stereo failure. The evidence archive SHA256 is
`3cb0644eb3fe489557d4c218e4a835dd6c54d01b2569bff8a9c102df546445b7`.

The all-pass contract behaved correctly and did not publish an authority
manifest. The replacement compiler path selects the exact historical author
instance and evaluates models and whole-residue altlocs separately, with no
per-atom A/B mixing. It preserves the 0.05 A coordinate gate and every
downstream chemistry/mapping check. Status is `RESOLVED_IN_CODE`, pending a
fresh server rerun; the 14/16 root remains non-promotable.

## 2026-08-04 Result: APObind Official Authority Source Smoke Prepared

The fixed APObind authority-source smoke
`apobind_authority_smoke16_20260804_233705` selected 16 deterministic
`RECOVERABLE_UNIQUE` rows from the 7,522-row P0 table. It reused
16 existing, gzip-valid entry mmCIF files from the server cache rather than
redownloading the historical entry set, and prepared an immutable source
bundle with `entry_index.tsv` plus 24 CCD component blocks.

The consolidated CCD snapshot was verified against SHA256
`474b5c03cf8dcc1f6d4ebba4d331627c3cb4a31fe885b66f47dd48b28c396214`.
All 16 entries were reported as `reused=true`. The evidence archive SHA256 is
`70c2bd556647090e0a6fd02f9cd8a73a7298d558d6193e5adc225c36f7c6ae69`.

This is only source preparation and provenance binding. The selection command
did not yet apply the raw-apo eligibility field, so this is not the formal
2,306-row raw-apo recovery smoke. The extracted CCD subset includes every
non-polymer component in each entry; target selection must still use the
historical `component_code`/instance/mapping evidence. Official CCD chemistry
revalidation has not yet been completed, and no production APObind authority
manifest or full AIDocking/PT build is authorized.

## 2026-08-04 Result: APObind Raw-Apo Source Smoke Corrected

The corrected run
`apobind_authority_rawapo_smoke16_20260804_234348` applied the explicit
`is_raw_apo=true` filter. It reproduced 2,306 raw-apo
`RECOVERABLE_UNIQUE` rows; 2,301 had cached mmCIF files and 5 remained
PDB-or-missing fallbacks. A deterministic 16-row subset was prepared from the
2,301 mmCIF rows. All 16 entry files were reused and validated, and the pinned
official CCD snapshot was accepted. The archive SHA256 is
`aaa729c77718acfd87dcd5c0628bc89492797c2283a9761ec40d36af552da633`.

This closes the raw-apo selection denominator and source-cache reuse only.
Historical component identity, atom mapping, and chemistry still require the
next official CCD revalidation step; no production APObind authority manifest
or full AIDocking/PT build is authorized.

## 2026-08-04 Audit Correction: APObind Raw Role Naming

The full raw inventory archive
`apobind_raw_full_inventory_20260804_235154` independently confirmed 17,652
sample directories, 13,139 unique raw-apo files, 4,513 without raw apo, zero
apo ambiguity, and one SDF per sample. Its SHA256 is
`c0fe1247eb06274f32084c9248e66bbe2acc65576efa07d9b15ccdf74818e342`.

The first inventory's `holo_unique=0` result was caused by an incorrect
`*_holo.pdb` matcher, not by missing holo structures. The official APObind
repository documents `_protein.pdb` as the original holo protein,
`_protein_nowat.pdb` as the water-stripped holo derivative, and
`_apo_added.pdb` as the completed apo derivative. Holo-role counts must be
recomputed with these names.

The corrected role reclassification
`apobind_role_reclassification_20260805_090846` is `RUN_PASS`: all 17,652
samples have exactly one `_protein.pdb` and one `_ligand.sdf`; 13,139 have
one `_apo.pdb` and one `_apo_added.pdb`; 4,513 have neither; 16,610 have
`_protein_nowat.pdb`; and 1,042 require the explicit `_protein.pdb` fallback.
No role ambiguity or unclassified file was found. The archive SHA256 is
`a86f1456526b9e80d528c3c317090c7a97f31d97e1c408e96df378fff9645565`.

The fixed16 authority-input preflight
`apobind_fixed16_authority_input_audit_20260805_091238` is `RUN_PASS`: all
16 raw ligand sources, entry hashes, CCD component files, and mapping JSON
payloads are present and readable. Its archive SHA256 is
`7269f116f8324673c137a457e9b678946d5348228793cddbf7fe698e539c5a9f`.
This proves input completeness only; mapping bijectivity, chemistry
equivalence, stereo compatibility, and strict sanitization remain unverified.

## 2026-08-04 Result: Apo2Mol Full Strict Audit Closed Historical Counts

The read-only candidate audit
`data_v2_apo2mol_full_strict_audit_20260804_232543` processed all 24,601 RAW
sample directories with 24 CPU workers and zero timeouts. Its machine-readable
closure exactly matched the historical counts: 24,600 `STRICT_OK` and one
`LAX_ONLY`. The single sample is `7t36__1__1.A__1.B`; its audit row confirms
strict parsing failed while lax parsing succeeded, with 22 atoms and 24 bonds,
but the archive does not preserve the detailed RDKit strict exception.

The archive SHA256 is
`e9e229225bea875ca0265b48b916bd638bf0887bf2227e1cb4c1f17e9047bdc5`.
This closes the count evidence only. The candidate audit explicitly remains
non-production and did not choose keep/exclude, perform CCD recovery, build a
full AIDocking root, or touch PT/training data. The owner then chose to exclude
this one sample from future Apo2Mol selection while retaining its RAW files;
the active next workstream is APObind official entry/CCD authority
revalidation.

## 2026-08-04 Result: AIDocking Manifest-5 Apo2Mol Real16 Smoke Passed

The fresh server run
`aidocking_v5_apo2mol_real16_smoke_20260804_231334` exercised the manifest-5
RAW-to-AIDocking path only; it did not build PT or change training data. All 16
fixed Apo2Mol samples published with zero failures. Root verification checked
16 sample manifests and 80 artifacts. Independent archive review reproduced the
declared SHA256
`76e5421a164c132b5341664fa456fa83267f0cff857531cf81b264bdcd1cea3f`,
rehash-verified every sample manifest and artifact, and found no contract issue.

All samples retained the exact V1-compatible `raw_sample_id` directory name,
used `RAW_PRESERVED_STRICT_VALID`, declared apo input plus holo target, and
preserved mapped RAW ligand target coordinates with maximum error 0 A. The run
discovered the full 24,601-directory RAW root but selected only the frozen 16;
it therefore does not establish the full strict-valid/invalid distribution.
Neither input nor target protein sources in this fixed set contained water or
unrelated HETATM records, so the real-data component-removal branch was not
activated. The next evidence gate is a full read-only Apo2Mol strict audit, not
a full AIDocking publication or PT/training migration.

## 2026-08-04 Result: Apo2Mol Full Strict Audit Closed Historical Counts

The read-only candidate audit
`data_v2_apo2mol_full_strict_audit_20260804_232543` processed all 24,601 RAW
sample directories with 24 CPU workers and zero timeouts. Its machine-readable
closure exactly matched the historical counts: 24,600 `STRICT_OK` and one
`LAX_ONLY`. The single sample is `7t36__1__1.A__1.B`; its audit row confirms
strict parsing failed while lax parsing succeeded, with 22 atoms and 24 bonds,
but the current archive does not preserve the detailed RDKit strict exception.

The archive SHA256 is
`e9e229225bea875ca0265b48b916bd638bf0887bf2227e1cb4c1f17e9047bdc5`.
This closes the count evidence only. The candidate audit explicitly remains
non-production and did not choose keep/exclude, perform CCD recovery, build a
full AIDocking root, or touch PT/training data. The next action is a focused
read-only trace of `7t36__1__1.A__1.B`, followed by an explicit exclusion or
authority-recovery decision.

## 2026-08-04 Decision: Supersede Hash-Named Data V2 Roots

The successful fixed16 manifest-3 roots remain immutable historical evidence,
but their physical sample directories used opaque `sample_uid` hashes. This
breaks the established V1/raw-ID operator contract and makes existing
raw-sample exclusion lists difficult to inspect and apply safely. Manifest-4
therefore uses the exact validated `raw_sample_id` as `sample_directory` while
retaining cryptographic sample/source/artifact/build UIDs in the manifests.
Older V2 roots must not be renamed in place; a fresh build is required.

The same review confirmed that protein INPUT atoms preserve PDB order while
legacy apo/holo target assembly sorted atom names within each residue. Because
persisted chi action indices refer to INPUT order, manifest-4 reindexes all
protein atom-level TARGET arrays to the exact INPUT atom order before target
and ColdBridge endpoint construction, and fails if atom keys are not a
bijection. A bounded fixed16 rebuild plus the scientific audit is required
before Data V2 promotion. Model/state-dict shapes are unchanged; switching to
the rebuilt data remains a schema/data-distribution migration, not exact
training resume.

## 2026-08-04 Result: First Real Apo2Mol Fixed16 Build Exposed Mapping Bug

The first bounded real Apo2Mol build published 16/16 AIDocking V2 samples but
only 10/16 PT V2 samples.  Because PT publication is fail-closed, no PT root
manifest was published and the partial root is not a valid training dataset.
The evidence archive SHA256 is
`d56e0f326f68c8fad00d4c18a60b4c611626eb3d0891733021c52b563b6da1da`.

All six failures were traced to the same apo/holo mapping bug.  Partial exact
residue-number matches reserved the same-named holo chain even though the apo
chain was still unresolved, leaving no chain available for sequence alignment.
The fix defers exact-chain reservation until the exact mapping meets the 80%
target contract and replaces partial exact matches on an unresolved chain with
one injective sequence assignment.  Replay against the six archived apo/holo
pairs recovered 99.04--100% of graph residues with no duplicate target residue.
The fresh server rebuild
`data_v2_apo2mol_real16_mappingfix_20260804_181124` subsequently passed:
16/16 AIDocking publication, 16/16 PT publication, zero failures, strict
supervised/input-only verification for all 16, and zero target opens from the
input-only loader.  Do not lower the 0.80 target gate and do not classify these
six samples as bad.  This promotes only the bounded fixed16 execution gate;
full-data prevalence and scientific-quality conclusions remain unverified.
The successful evidence archive SHA256 is
`3cbe12e41e82d3fd9419a9a7cb87f8e9ec936ce3a346c1dd09950bcadd4ddb46`;
independent archive review rehashed all 32 sample manifests and 224 artifacts
without mismatch.

## 2026-08-04 Result: Data V2 Synthetic End-To-End Contract Passed

The fresh server smoke at `data_v2_contract_smoke_fixed_20260804_174637`
verified the complete synthetic path from RAW through AIDocking V2 and PT V2
to strict input-only/supervised loading and current PackedBatch collation.
Both immutable roots published one sample with zero failures; input-only opened
zero target artifacts; three supervised target artifacts were opened; and
target/root-index tampering was rejected.  The evidence archive SHA256 is
`bf3b8e6a4020a29b79445eb37c9b9cab8f2690dd21955ec883d4b21a2728da47`.

This result closes the synthetic runtime gate.  It does not establish
real-data authority recovery, keep/exclude policy, success rate, torsion
reachability distribution, or protein target quality.  The next gate is a
fresh, fixed-manifest Apo2Mol small build; full production remains prohibited.

## 2026-08-03 Decision: Integrate Data/Torsion V2 And Retire Coarse Response

Three externally audited candidates were reconciled against the current tree
and integrated with additional project hardening. The resulting production
candidate path is one opt-in command surface:

```text
RAW -> AIDocking V2 INPUT/TARGET split -> PT V2 -> strict profile loader
```

Durable decisions:

- APObind component and source selection requires explicit authority; no
  filename, first-file, HETATM, apo-added or crystal fallback is authoritative.
- one validated canonical chemistry/mapping identity owns the seed, ordered
  torsion actions, target mapping and reachability audit;
- canonical seed originally required the lowest-energy converged conformer under
  the pinned AddHs/ETKDGv3/MMFF94s-or-UFF/RemoveHs protocol; the 2026-09-02
  protocol-v3 decision above supersedes convergence as a hard gate while keeping
  determinism, finite geometry and identity/order/stereo preservation;
- apo ESM is a required hashed INPUT artifact;
- target artifacts are physically separate and an `input_only` loader never
  opens or hashes them;
- formal roots are immutable and manifests are published last;
- the compatibility-named lowrank/domain-like coarse response path is retired,
  while fullres frame, all-residue chi and Dynamic anchor remain;
- legacy-to-V2 data or Dynamic architecture transitions are not exact resume.

Code implementation is complete enough for the server contract smoke, not for
a full-data promotion claim. Full production remains gated by synthetic
PT/PackedBatch runtime validation and bounded real-data failure taxonomy.

## 2026-08-02 Decision: Retire Static Pocket-Center Anchor

The Static branch now optimizes residue-pocket recovery directly and no longer
returns or supervises a pocket-center Anchor. This is an intentional break from
the V5 Rank-1 Anchor experiment, not evidence that the historical V5 run was
invalid. V5 checkpoints/logs remain experiment provenance.

Durable boundaries:

- preserve Global/PF/Sparse representative-distance supervision;
- derive Final Broad by overwriting only Sparse-selected Pairformer pairs;
- derive residue pocket logits deterministically, with no new learned head;
- use heavy-atom pocket identity only in losses/metrics after forward;
- do not synthesize a replacement center Anchor from the new residue scores;
- do not claim Fusion/Dynamic/Decoder linkage until those consumers are
  explicitly redesigned and trained.

The earlier Top-K Anchor pocket-recovery observer and Stage-3A Anchor metrics
are superseded for new V6 rows. They remain valid only as historical V5
diagnostics and must not be pooled with V6 residue-budget metrics.

## 2026-08-02 Static Pocket-Recovery Metric Correction

The first pocket-recovery observer was loss/forward/checkpoint compatible, but
its AP implementation ranked residues inside exact score ties by packed index.
Because Anchor/Gate/Full support is exactly zero outside selected anchor
neighborhoods, this could report perfect AP for an empty support set.  The
metric was corrected to group equal scores, and spatial oracle-size diagnostics
now select only explicitly supported residues rather than filling with
zero-score residues.  Contract-valid empty Broad sets now contribute recall
zero.  Pre-correction Anchor/Gate/Full AP and oracle-size values are historical
diagnostic artifacts and are not promotion evidence; training losses and
gradients were not changed by either observer version.

The subsequent V6 audit found two additional contract defects and several
semantic ambiguities. AP now returns unavailable for any NaN/Inf score instead
of producing a plausible value, and the DDP contract test now asserts fixed V6
residue raw keys rather than retired Anchor/recycle fields. The residue readout
was also named explicitly as Broad-only Local versus whole-protein Final
(Global fallback plus Local overwrite). Evaluation records both exact
(shell penalized) and strict (shell excluded) metrics, plus Broad-only Local AP
and best/worst/P10/P25/P50 positive-to-far gaps. These are observability/output
contract corrections; no learned parameter, distance target, or PT schema was
changed. Local-to-Global gradient flow remains enabled pending an experiment,
not silently detached as part of metric repair.

## 2026-07-27 Static V5 Promotion And Severity Decision

The current engineering action is the Static Trunk V5 static-only long run.
The July 16 chi/V3/fixed-100 rollout chain recorded later in this file is now
historical provenance. It must not override the following decision:

```text
finish V5
-> fixed-manifest Static and recycle evaluation
-> promote/freeze best V5
-> close blind-evaluation contracts
-> adapt Fusion + Dynamic Locator to the new Static distribution
-> design and implement complete protein integration
-> predicted-pocket full-DOF refinement
-> small-LR joint fine-tune
-> recalibrate terminal scorers
-> RL last
```

Severity is assigned by the stage actually blocked:

| Class | Durable decision |
|---|---|
| `CURRENT_STATIC_TRAIN_BLOCKER` | None confirmed. Continue the run; do not modify clipping, center/rank, or sparse behavior from audit signals alone. |
| `CLOSED_LOOP_EVAL_BLOCKER` | Repair Static ESM delivery in the upper-bound/trace path; forbid holo-derived stable-core in blind mode; establish a canonical blind model-ranked sampler. |
| `FULL_DOF_PROMOTION_BLOCKER` | All-residue chi and domain-like coarse response lack coordinate writeback; integration hierarchy, overlap, order, continuity, and predictor-corrector behavior must be designed first. |
| `CONTRACT_HARDENING` | Fail fast when Static apo coordinates are absent; make `high_gate` apply a real threshold or remove/rename that scope. |
| `HYPOTHESIS_REQUIRING_EXPERIMENT` | Sparse unmatched conditioning, clipping saturation, and center/rank competition remain experiments, not established defects. |

The field historically called lowrank is a **domain-like coarse response
head**, not a demonstrated low-rank/domain-motion implementation. It emits
per-residue coefficients but has no shared cross-residue mode basis, domain
assignment, or explicit factorization. Preserve old public names for
checkpoint compatibility, but use the precise phrase in current claims.

`tools/infer_usfmdock_upperbound_trace_audit.py` remains an upper-bound/trace
audit utility. Its true-RMSD candidate selection is oracle-only, and repository
search did not establish another canonical multi-step blind model-ranked
sampler.

Before promoting full protein generation, compare three integration designs:

1. coarse-first plus fullres/local residual hierarchy;
2. mutually partitioned coarse/fullres/local action scopes;
3. a joint constrained proposal followed by chain-geometry projection.

All three must resolve coarse/fullres double counting, local/all-res chi
de-duplication, frame/chi order, peptide continuity, Euler/Heun consistency,
apo-only stable core, and cumulative displacement limits. No direct “wire the
heads into coordinates” change was approved by this audit.

Last updated: 2026-07-14

## R0 Oracle-Pocket Refinement Smoke Decision

Durable implementation decision as of 2026-07-05:

```text
stop treating wrong/far-global relocation as the main full-DOF objective
do not combine full-DOF refinement with pocket_locator_joint forced-zero mode
first run oracle-pocket local full-DOF refinement smoke
judge readiness by pref_* context coverage plus decoder/protein-head gradients
only then move to good-pred-local / hard-pred-local refinement
```

Implementation surface:

```text
configs/train_coflowdock_pocket_refine_R0_oracle.yaml
pocket_refine_joint / pocket_refine_mode=oracle
pref_res_cover / pref_atom_cover / pref_atom_contact_res_cover
pref_inter_pair_coverage / pref_full_dof_weight
strict decoder aux local_prot_atom_index for atom-level coverage diagnostics
```

This is checkpoint-compatible. It adds no model parameters and does not change
PT/cache schema. The code change touches training config, dynamic loss weighting
and monitoring only. At that stage, R0 was required for 500-1000 steps before
any long refinement run; its coverage and gradient results determined whether
local context, candidate budgets, loss weights, or decoder learning rates were
adjusted.

## P3 Top1 Pred-Pocket Locator Decision

Durable implementation decision as of 2026-06-27:

```text
historical next locator continuation at that stage = P3 top1-pred-pocket strengthening
train Static Trunk + Static Fusion route adapters + Backbone pocket belief
keep strict decoder / full-DOF refinement frozen in this phase
shift current-state mix toward pred-pocket rather than wrong/far-global
use top1-biased pred-pocket sampling, not topK-uniform sampling
add loss-only top1 center/ranking objectives for Static and Backbone belief
```

Implementation surface:

```text
configs/train_coflowdock_top1_pred_locator.yaml
pocket_locator_pred_top1/top23/hardneg_prob
w_static_center / w_static_rank
w_belief_center / w_belief_rank
top1 good/usable/bad and score-margin diagnostics
static-dynamic center/top1 agreement diagnostics
```

This is a target/loss/sampler/monitoring change only. It adds no model
parameters, does not change PT/cache schema, and preserves checkpoint
loadability. The training question is no longer just whether true pocket is in
top-K; it is whether the single selected predicted pocket is good enough to
initialize ligand starts for later pocket-local full-DOF refinement.

## Gate-Free Strict Protein DOFs

Durable implementation decision:

```text
protein frame / chi outputs use direct state-conditioned
coefficients or velocities, not multiplicative learned gates
legacy gate output fields remain neutral-one compatibility placeholders
strict protein heads receive lr_mult_full_dof_heads
protein nonzero targets receive a weak under-amplitude penalty
closed-loop inference must not multiply protein frame outputs by a gate again
```

The gate-free frame/chi decision remains durable. The compatibility-named
lowrank/domain-like branch was subsequently retired and is not covered by this
decision. Old Dynamic checkpoints may be used only through explicit shape-safe
weights migration with retired keys removed and fresh optimizer/scaler state;
exact resume across the deletion is forbidden.

This file keeps only durable decisions from the debugging/training history.
Old run diaries, obsolete small-subset status, and early checkpoint
recommendations have been removed from the main guidance path.

## Terminal Affinity Value Scorer Decision

Durable implementation decision updated as of 2026-06-28:

```text
affinity labels are matched online by inferred PDB ID
no affinity sidecar is generated
Kd/Ki labels are preferred; IC50 is used only as fallback
default loss does not use APObind/Apo2Mol root weighting
default loss does not use ligand-identity match-quality weighting
affinity type labels are targets only, never forward inputs
old in-flow affinity head has been removed from the generator
new affinity value scorer trains separately on terminal / near-bound geometry
```

The current replacement is
`multiflowdock/models/terminal_affinity_scorer.py` plus
`scripts/train_terminal_affinity_scorer.py`. It freezes a pretrained Static
Trunk context, reads terminal candidate ligand-residue and ligand-protein
atom/site geometry, and trains an under-30M scorer from scratch. The scorer now
uses Static Trunk `z_lr` pair priors, route-weighted residue single readout,
contact/distance/NCI/uncertainty pair semantics, chi/resframe relevance priors,
protein atom/site top-K attention, a local equivariant atom-site direction
encoder, ligand chemistry features, and a ligand seed-to-candidate
conformational deformation proxy before residual spatial-chemical pair fusion.
Outputs are `p_affinity`, optional `affinity_sigma`, and binary `Kd/Ki-like`
versus `IC50-like` `affinity_type_logits`. Binding Likelihood /
bind-vs-nonbind is reserved for a future separate ~10M module and is not
implemented. Runs should not be described as affinity training unless this
separate terminal scorer script is the actual command/log path.

Safety update: the terminal scorer now defaults to PDB-ID deduplication,
initializes the value-head bias from matched pAffinity labels when cold-started,
warms up NLL/sigma off for the first epoch, and refuses to reuse
`prot_atom_feat` / atom flags with cold holo-aligned atom coordinates unless
`trust_cold_prot_atom_feature_order=1`. Monitor coverage/sanity metrics for
whether atom-site, ligand chemistry, deformation proxy, torsion quads, and
coordinate-distance fields are truly active. No validation split was added in
this branch by current user decision.

## Historical Static NCI Label-Mask Fix

At the 2026-06-25 route-first Trunk stage:

```text
static NCI supervision reads inter_pair_type_mask as the canonical multi-hot
target
inter_pair_type_bits remains only a fallback decoder for old/partial sidecars
static_nci_matched_n remains the backward-compatible matched-edge metric
new diagnostics report label source, label-pair count, matched-edge fraction,
and matched positive type count
```

Root cause:

```text
sidecar/collate schema:
  inter_pair_type_bits: 1D compact bit mask, shape [E]
  inter_pair_type_mask: 2D multi-hot label mask, shape [E, T]

old Static NCI loss:
  read inter_pair_type_bits but required labels.ndim == 2
  therefore valid NCI sidecars could return zero loss and zero matched count
```

That fix changed loss target/mask handling and monitoring only. It is retained
here as experiment history. The current route-free global-distogram Trunk has
removed its parameterized NCI head and rejects nonzero `w_static_nci`; NCI type
learning now belongs to the separate Terminal NCI scorer. Do not use the old
Static NCI metrics as current training instructions.

## 1. Original Modeling Question

The project goal is:

```text
input:
  ligand SMILES / ligand graph
  apo protein

output:
  holo-like protein-ligand complex
```

The active answer is not a one-shot endpoint regressor. CoFlowDock learns a
state-dependent velocity field over ligand and receptor degrees of freedom.

## 1.1 Strict Decoder Architecture Decision

The current architecture upgrade keeps the trained equivariant backbone as the
reusable checkpoint component and replaces the old decoder/head stack with an
interface-preserving strict SE(3) decoder:

```text
load from old decoder checkpoint: backbone.*
do not load from old decoder checkpoint: old decoder/head tensors
new trainable branch: strict_se3_decoder.*
load from strict_se3 checkpoint: full model state
```

The first Stage A launch started from the old weak-NCI `ckpt_latest.pt` as a
backbone-only source. The Stage A3 run at that time was a full strict continuation
from a Stage A2 strict checkpoint; auto-resume must preserve the strict decoder
rather than cold-starting it again.

This is an engineering implementation decision. Training effect still needs to
be measured by active DOF metrics, weak-NCI coverage, gradient norms, and
validation/inference checks rather than by assuming the architecture change is
automatically better.

## 2. Torsion Failure And Root Cause

Observed early failure:

```text
ligand torsion prediction too small
ligand internal conformation barely moved
```

Forensics showed:

```text
FM target self-check:
  current=fm_b.lig_pos_t -> holo matched fm_theta_dot

old CoFlow target self-check:
  current=coflow_decoy.lig_pos_t -> holo did not match sidecar target
```

Conclusion:

```text
old CoFlow ligand torsion sidecar target was state-mismatched
```

It was not primarily:

```text
global sign bug
quad orientation bug
FM torsion formula bug
need for a new torsion head
```

### 2.1 Strict Torsion Direction Continuation

The 2026-06-24 S2-A diagnostics found that FM torsion amplitude remained
nonzero while aggregate torsion direction/sign was close to random. The first
response is not a new decoder or CoFlow activation. The strict decoder already
emits `theta_dot` through `strict_se3_decoder.torsion_head`, but this head had
previously fallen into the broad strict-decoder optimizer group.

The durable correction is:

```text
dedicated strict_se3_torsion_head optimizer group
  -> strict_se3_decoder.torsion_head.*
  -> strict_se3_decoder.static_torsion_prior_coeff.*
default project multiplier -> 4.0

FM direction-focused continuation
  -> retain main FM torsion loss
  -> reduce amplitude auxiliary after amplitude recovers
  -> strengthen sign/margin supervision on >=10 degree targets
  -> sample mixed hard RDKit conformers without enabling CoFlow
```

This changes optimizer behavior and training defaults only. It adds no model
parameters, does not alter cache schema or FM target construction, and keeps
all strict checkpoints loadable. Reset optimizer state when switching to the
new group layout.

### 2.2 Durable Denoising Difficulty-Curriculum Decision

Record this as a future command gate, not as a change to the current Static V5
run. Static-only training bypasses Flow Matching, Dynamic Backbone, and Strict
Decoder, so this decision does not alter its forward, loss, or checkpoint.

In Dynamic V3 training, the cached Static seed remains fixed, while the
denoising state may independently vary:

```text
RDKit-pool conformer source
time/noise t
torsion magnitude bucket
ligand rotation
ligand translation
oracle-local / good-pred-local / hard-pred-local start quality
protein chi / residue-frame / domain-like response
```

These axes must not all become strong at the first restored denoising stage.
The durable promotion order is:

```text
1. fixed or lowest-energy conformer, oracle-local start, small ligand torsion
2. verify torsion direction/sign/amplitude by torsion-count bucket
3. introduce multi-conformer local/medium torsion
4. introduce a bounded fraction of hard conformers
5. strengthen rotation/translation and predicted-pocket start difficulty
6. introduce protein DOFs in separately monitored layers
```

Only one major difficulty axis should change in a matched comparison.
Multi-conformer sampling is retained as useful robustness augmentation, but it
is not the initial capacity test. Before approving a denoising/full-DOF command,
record the conformer sampling mode, torsion curriculum, `t` range,
translation/rotation distribution, pocket-start mode, active protein DOFs, and
the fixed-state checkpoint/evaluation used to justify the transition.

## 3. Current-Geom Rule

Formal training must use:

```text
--coflow_lig_tor_target_mode current_geom
--coflow_res_tr_target_mode current_geom
```

Meaning:

```text
compute target from the actual current state seen by the model
```

For ligand torsion:

```text
theta_target = wrap(theta_holo - theta_current_from_actual_ligand_coords)
```

The old sidecar torsion target is allowed only for diagnostics or ablation.

## 4. FM-CoFlow Conflict Rule

After `current_geom`, FM and CoFlow are each self-consistent but can still
disagree because they supervise different current states.

This rule applies when CoFlow is enabled. In the historical Stage A3 gate-free
strict continuation run, CoFlow online decoy, CoFlow losses, and CB bridge are
intentionally off.

Correct handling:

```text
keep FM torsion as the main ligand torsion teacher
keep CoFlow ligand torsion low-weight
use conflict damping
monitor conflict fraction/cos/sign agreement
```

Incorrect handling:

```text
global sign flip
turning CoFlow ligand torsion into full-strength teacher immediately
removing state consistency
```

## 5. Historical Data And Cache Decisions

Historical clean full caches (deleted after v0.2 replacement):

```text
HISTORICAL PATH — DELETED — DO NOT RUN: CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all
HISTORICAL PATH — DELETED — DO NOT RUN: CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all
```

Historical recovered ligand-sanitize caches (deleted after v0.2 replacement):

```text
HISTORICAL PATH — DELETED — DO NOT RUN: CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered
HISTORICAL PATH — DELETED — DO NOT RUN: CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered
```

Decision:

```text
recovered roots are valid additional training roots
they must stay separate from clean roots
their contribution and quality should be monitored independently
```

The repaired ligand workflow is training-read compatible. It does not imply all
recovered chemistry is equally trustworthy as clean cache chemistry.

## 6. Full-DOF Upgrade Decisions

The active model line keeps these receptor paths enabled:

```text
full-residue receptor frame translation/rotation
K=4 low-rank/domain-like receptor motion
all-residue chi head
local active chi/frame refinement
weak NCI / interaction pair and geometry losses
ColdBridge-CoFlow path-guided protein current-state fusion is available but off
in Stage A
```

Decision:

```text
do not describe the current model as pocket-only
do not claim MD-level dynamics
do train full-DOF branches gradually with explicit monitoring
```

## 7. Training Handoff Decisions

Historical Stage A3 continuation source:

```text
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA2_noCoFlow_noCB_protein_inter_glocal_10ep_4gpu0123/ckpt_step95200.pt
```

Historical Stage A3 output directory:

```text
/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stageA3_gatefree_noCoFlow_noCB_protein_amp_10ep_4gpu0123
```

Default new commands should not use old smoke/debug checkpoints. Use historical
checkpoints only when the user explicitly asks for an ablation.

## 8. OOM And Resume Decisions

Use the auto-OOM wrapper for unattended full-data training:

```text
scripts/train_auto_oom_resume.py
```

Keep:

```text
one continuous run.log
auto_resume_events.jsonl
auto_oom_blacklist.txt
resume from newest checkpoint
resume_exact_within_epoch=1
```

Known command pitfall:

```text
--save_latest_every_steps accepts 0/1 in the current script
--resume_force_decoder_cold_start 1 will repeatedly discard the Stage A decoder
after auto-resume; it was kept at 0 for the historical Stage A command
```

Do not use `--save_latest_every_steps 10`.

## 9. Inference Alignment Decision

For current v05 checkpoint probing, use the formal training-aligned inference
profile when running upperbound/audit inference:

```bash
tools/infer_usfmdock_upperbound_trace_audit.py --upperbound-profile formal_v05
```

Reason:

```text
old generation profiles used weaker refine torsion/rotation restart settings
than the current formal v05 training distribution
```

## 10. RL Decision

The paper abstract now uses recognition-path RL guidance. Engineering decision:

```text
RL is a post-training controller plan
base CoFlowDock generator should be frozen for the first RL version
RL first actions route/explore, allocate global/local context and refinement
budget, and make accept/stop decisions
RL must preserve current_geom and conflict guards
RL must not directly output coordinates
RL must not restore learned multiplicative gates on raw DOF updates
```

See:

```text
PAPER_RL_Posttraining_Mainline.md
```

## 11. Registered Future Full-DOF And Local-Physics Audit

On 2026-06-19, the project registered:

```text
CoFlowDock_FullDOF_Local_Physics_and_Conservative_Bias_Audit_Plan.md
```

Durable decision:

```text
possible conservative bias remains a hypothesis during early Stage A3
continue the unchanged baseline for at least 2-3 complete epochs
first future implementation is detached Phase 0 diagnostics only
do not raise all amplitude/protein weights from early averages
do not treat one shared scale as the final output hard bound
do not reconnect old torsionflow_v2/torsion_refiner paths
require direction + alpha_opt + basis + target + closed-loop evidence
separate weak-NCI pair coverage from ligand-protein atom micro-edge activity
do not treat empty direct inter_inst outputs as absent geometry supervision
separate passive physchem, soft repulsion, and overlap-only clash
require energy-teacher/FM-target alignment and pocket-retention evidence
do not add atom-pair heads before label/schema/coverage evidence exists
```

## 11. Dynamic Routing And Interface Semantics

Durable decision registered on 2026-06-22:

```text
task output is a predicted holo-like protein-ligand complex
the iterative forward operates on the current joint state x_t
p_anchor/p_res provide broad belief-guided pocket routing
the local interface is a current candidate interface and may be wrong in search
candidate-pair interaction/geometry outputs are target-contact recovery
guidance, not a direct same-forward coordinate controller
pair coverage, atom micro-edge activity, routing recall, and terminal candidate
quality must be measured separately
the future closed loop is generator -> trajectory bank -> confidence/CoLDDT ->
terminal affinity/ranking -> optional offline controller
```

Before a learned controller is introduced, test a deterministic, inference-safe
Route-Interface policy that changes exploration and context budgets only. Any
controller or adapter must preserve existing generator checkpoints by default
and prove it does not suppress raw DOF amplitudes.

Phase 0 is checkpoint-compatible, changes no target/mask/cache/model state, and
should be run in a separate audit output directory. Any later loss, target,
scale, energy, or architecture experiment must record source checkpoint,
configuration delta, active sample counts, closed-loop result, and rollback.

Energy/local-interface code review established these durable boundaries:

```text
active per-complex E_rep is soft near-contact repulsion, not strict clash
E_clash currently aliases E_rep and must not be overinterpreted
passive steric context also has a nonzero softplus baseline
negative-gradient alignment is a weak directional teacher, not escape-proof
chi trust fallback is ambiguous but not proven to be a frequent current bug
direct instance outputs are empty while candidate-pair geometry still receives instance-label supervision
```

## 12. Questions Still Worth Testing

```text
four-root clean+recovered training stability over longer epochs
clean-only vs recovered-inclusive validation
protein full-DOF amplitude catch-up without ligand degradation
whether apparent under-amplitude remains after Stage A3 has enough active data
lowrank complex-mean target cancellation and K-mode activity
basis reachability/cancellation versus optimization-driven small coefficients
CoFlow ligand torsion weight ramping after conflict metrics improve
closed-loop inference after major checkpoints
interaction/energy reward shaping before RL rollout
```

## Static Constraint Trunk Decision (2026-06-23)

The Static Constraint Trunk migration is implemented in one code change rather
than deferred feature slices. It adds apo/seed-only invariant representations,
label-free sparse candidate construction, `E_forward/E_loss_broad/E_loss_refined`
separation, static recycling, a current-state generalized-DOF projector, and
additive fusion. The 2026-06-23 static-review follow-up made the trunk more
explicit: ligand-residue chemistry compatibility templates are now in broad
scoring and `z_lr` initialization; sparse cross blocks consume ligand/protein
intra-pair context; torsion priors pool controlled fragments; projector weights
are non-negative; route bias uses a fixed scale rather than a time/noise
schedule; and strict-decoder static generalized-DOF priors have direct
zero-last residual paths for translation, rotation, torsion, chi, residue-frame
rotation, and low-rank rotation. The historical Stage A3 base configuration
remains unchanged because implementation completion is not evidence of training
quality. Old strict checkpoints load `backbone.*` and `strict_se3_decoder.*`
normally with shape-safe resume; only the new static modules/direct-prior
residuals cold-start.
The static loss surface includes pocket, factorized broad compatibility,
pre-existing-edge contact/distance/constraint-reliability/NCI, plus endpoint-only
torsion, chi, and residue-frame relevance. Static distance is now supervised as
distance-bin CE aligned with the distogram projector. Interaction sidecar
labels never select Static Trunk forward edges.

Static preflight on the server caught two implementation-level startup issues
before real training: PyTorch rejected overlap-prone `valid[valid] = ...`
assignments in static pair lookup/matching, and the added static subsystem
reported `45.871M` parameters, above the 45M budget. The matching code now uses
separate in-bounds/matched masks, and sparse cross block pair FFN width is 768
to bring the subsystem back under the required budget without changing public
checkpoint or output contracts.

2026-06-24 S2 launch also fixed two startup-only issues. The Python package
directory is now lowercase `multiflowdock/`, matching the code imports and
removing the need for a Linux symlink from `multiflowdock` to `MultiFlowDock`.
For frozen-Trunk joint training, `static_trunk_trainable=0` is now applied only
after the trainer warmup materializes LazyLinear shapes, so pretrained
`static_trunk.*` can be frozen while `static_fusion.*` remains trainable without
triggering `UninitializedParameter.requires_grad_` failures.

## Joint Pocket Locator Decision (2026-06-26)

Training analysis identified a structural ambiguity in the previous blind
full-DOF continuation: long-range pocket discovery, global ligand translation,
and pocket-internal refinement were all being optimized through one generator
loss surface. The model has `p_anchor` / `p_res` and Static Trunk route priors,
so pocket localization should be trained and diagnosed explicitly before asking
the strict decoder to solve fine DOF refinement.

Implemented support:

```text
configs/train_coflowdock_joint_pocket_locator.yaml
pocket_locator_joint / pocket_locator_only_forward
mixed true-pocket / pred-pocket / wrong-pocket / far-global x_t states
static anchor route CE: w_static_anchor_route
static_anchor_* DCC/topK metrics
belief_anchor_* and belief_res_* localization metrics
optional p_anchor recenter -> second locator-only forward
```

Default trainable modules in this phase are:

```text
static_trunk.*
static_fusion.*
backbone.*
```

In the current conditioning architecture, locator-only forward trains every
Backbone-side token, pair, and route adapter; Decoder-only pair adapters remain
frozen because the strict decoder is loaded but
bypassed/frozen by default so its full-DOF weights are preserved for a later
pocket-internal refinement phase. The trainer force-zeros FM
pose/torsion/protein DOF losses, interaction losses, energy/clash losses,
and CoFlow/CB losses whenever
`pocket_locator_joint=1`.

The label remains the true holo pocket and is used only in losses/metrics. It
does not enter Static Trunk forward-edge construction or dynamic model forward
inputs. This mode is not RL and does not make `p_anchor` / `p_res` a ground-
truth oracle; it trains a pocket-belief proposal/calibration mechanism that can
later initialize pocket-local refinement.

2026-06-26 DDP locator fix: optional step2 recenter previously used per-rank
random triggering, which could make one rank run an extra locator-only forward
while another skipped it. That can produce NCCL collective sequence mismatch
(`BROADCAST` versus `ALLREDUCE`) rather than an OOM. The trigger is now
rank-synchronized by broadcasting rank 0's sampled boolean to every rank.

## Pocket-Guided Inference And Refinement Decision (2026-06-27)

The accepted project direction is now documented in:

```text
CoFlowDock_pocket_guided_inference_and_refinement_training.md
```

Decision:

```text
Do not use full-DOF training capacity to make the model pull arbitrary
wrong/far-global ligand starts back into the binding pocket.
Use Static Trunk + Backbone to determine the candidate pocket/range first.
Then place ligand starts inside the selected predicted pocket and train/refine
with pocket-local noise.
```

Operational interpretation:

```text
Static Trunk          -> apo/seed global pocket proposal
Backbone p_anchor/p_res -> current-state pocket calibration and pocket range
Strict decoder        -> pocket-local full-DOF refinement after ligand placement
```

Wrong/far states remain useful as diagnostics, context-coverage probes, and
future rejection/ranking examples, but they should not receive strong
translation/rotation/torsion/protein full-DOF losses. The next refinement
training design should use oracle-local, good-pred-local, and hard-pred-local
starts, with full-DOF loss weighted by predicted-pocket quality/coverage.
Bad/wrong/far starts should have `full_dof_weight=0` until a separate
confidence/rejection scorer exists.

## 2026-07-05 R0a code-review decision

Accepted from the external code review: the original R0 config was too close to an R0/R1 hybrid. The project now treats the first refinement run as R0a oracle-local coverage smoke. The config disables DOF scheduling, hard refine, Static auxiliary losses, and receptor fullres/lowrank losses. The trainer now logs stricter contact coverage diagnostics at 4.5/6/8A plus active-chi contact-residue coverage and cap-hit flags. Rejected/deferred: using interaction-pair coverage as a main FM loss gate, because exact `pref_inter_pair_coverage` is produced after flex loss construction; for R0a it remains a required diagnostic rather than a control signal.

## 2026-07-06 Atom-Aware Local-Residue Rescue Decision

Accepted from R0d/R0e analysis: interaction-pair misses in pocket-local
refinement should not be treated as an interaction-head failure until the
upstream local context is proven to contain the positive residues. R0c/R0d
showed candidate-pair caps were not the main bottleneck; `local_res_index`
coverage was. The code now supports optional, checkpoint-compatible
atom-aware `local_res` rescue. It is label-free, uses current ligand atom to
protein atom proximity, maps protein atoms back to residues, and merges rescued
residues with active residues and residue-center context before local atom,
active-chi, and interaction candidate selection. The change touches selection,
masks, monitoring, CLI, and config defaults only; it adds no model parameters
and requires no cache migration. At that stage, before long refinement, the
required action was to run an R0e smoke with
`flex_atom_rescue_enable=1` and check source-specific local-residue coverage,
rescue counts, cap-hit flags, and final `pref_inter_pair_coverage`.

R0e outcome and follow-up decision:

```text
R0e oracle atom-rescue smoke:
  output: pocket_refine_R0e_oracle_atomRescue_1000step_from_P5final_latest_2gpu12
  status: finished, 1000/1000 steps
  OOM / RuntimeError / Traceback: none
  final checkpoint: ckpt_step711000.pt / ckpt_epoch0.pt

Positive-only interaction coverage:
  pref_inter_pair_coverage mean            about 0.333
  pref_inter_pair_coverage_raw mean        about 0.345
  pref_inter_pair_coverage_before_cap mean about 0.345
  pref_inter_pair_local_res_coverage mean  about 0.561
  pref_inter_pair_local_lig_coverage mean  about 0.973
  micro matched/total                      2237 / 6601 = about 0.339
```

Interpretation:

```text
R0e did not beat the earlier expanded-context R0d result.
Pair candidate cap was not the main bottleneck.
The atom-rescue branch found residues, but merge/source-cap policy did not
protect enough rescued residues against active/context residues.
Further fixes would require changing local_res bucket quota/merge policy,
not merely raising interaction pair caps.
```

At that stage, the decision was:

```text
Do not block the project on perfect online interaction candidate coverage.
For the next generator phase at that stage, keep interaction losses as weak
auxiliary target-contact recovery guidance and start R1a oracle-pocket
ligand-first full-DOF warmup.
```

This decision is historical and was superseded by the torsion target audit,
v0.2 migration, V3 corrective training, and the reported long5000 run.

R1a boundary:

```text
active main objectives:
  ligand translation / ligand rotation / ligand torsion

weak auxiliary:
  protein local side-chain chi
  interaction pair/distance/geometry guidance at very small weights

inactive in R1a:
  fullres residue-frame translation/rotation
  lowrank/domain-like receptor motion
  energy/clash losses
  CoFlow online decoy and ColdBridge
  affinity and terminal NCI scorer training
```

R1a should be judged by ligand direction and amplitude metrics first:
`cos_t`, `cos_r`, `cos_th`, `torsion_sign_acc`, `torsion_amp_ratio`,
`loss_t/r/th`, plus `pref_res_cover` and `pref_atom_cover` to ensure the
decoder still sees the pocket-local context.

## 2026-07-06 Terminal NCI Compact Full-LigRes Decision

Accepted from full-ligres OOM analysis: Terminal NCI coverage should not return
to sparse hand-tuned radius candidates, but pure `full_lig_res` is also not a
safe long-training path because large complexes can send 50k-100k ligand atom x
residue edges through the heavy pair blocks before loss-side PU/OHEM sampling.
The project now uses `nci_candidate_mode=full_ligres_compact` as the dense NCI
training path. It builds the full ligand-residue universe for audit and
valid-positive matching, applies a label-free selector based on terminal
geometry and Static Trunk role/static-prior signals, then unions all valid
positive labels before forward through the scorer. Labels are not edge features
and are used only to preserve supervised positives and compute losses. Pure
`full_lig_res` remains an audit/debug mode. Required smoke metrics are
`full_universe_edge_n`, `compact_edge_n`, `edge_compression_ratio`,
`selector_pair_recall_before_positive_union`, `train_positive_pair_recall`,
`train_positive_missing_n`, and finite dense PU/OHEM/ranking losses.

## 2026-07-07 Broad Interface Crop / Hierarchical Protein DOF Decision

Accepted from the local-interface and protein-DOF design review: the generator
refinement bottleneck should not be handled only by more hand-tuned
interaction-pair candidates. The higher-level issue is that the local
interface crop can be too narrow and too residue-center-biased for
ligand-pocket co-adaptation.

Implemented decision:

```text
configs/train_coflowdock_broad_interface_crop.yaml
```

This overlay is checkpoint-compatible:

```text
new model parameters: no
state_dict shape change: no
cache/PT schema migration: no
old checkpoints loadable: yes
resume_shape_safe required only by the existing resume policy, not by this change
```

Behavioral change:

```text
local interface selection:
  ligand atom -> protein atom broad shell -> protein residue

ligand side:
  keep all ligand atoms for pocket-local refinement by default

protein side:
  select broad local protein atoms from atom-shell geometry
  allow local-residue chi action set in refinement when configured

candidate pairs:
  build from broad ligand atom x local residue universe with per-ligand balance

protein supervision:
  shell-aware receptor weights:
    interface strong
    near shell medium
    outer shell weak
    far shell very weak/off
    lowrank/domain-like uses separate less-local weights
```

Interpretation:

```text
This does not restrict protein motion to the pocket.
It makes the ligand-induced interface the high-resolution supervised region,
while whole-protein context/correlation remains available through Static Trunk,
Dynamic Backbone, all-residue proposal paths, and low-rank/domain-like motion.
Broad shell distances and chi/flex caps are based on ligand-atom to protein-atom
residue minimum distance, not residue-center distance, so long side-chain
contacts remain high-resolution interface residues.
```

At that stage, the next smoke was required to check:

```text
pref_broad_crop_enable
pref_broad_res_raw_n / pref_broad_res_final_n / pref_broad_res_cap_hit
pref_broad_atom_raw_n / pref_broad_atom_final_n / pref_broad_atom_cap_hit
pref_broad_candidate_pair_raw_n / pref_broad_candidate_pair_final_n
pref_broad_candidate_pair_cap_hit
pref_res_cover / pref_atom_cover / pref_atom_contact_res_cover
full-DOF component losses and strict decoder/protein-head gradients
```

## 2026-07-10 Strong-Torsion Plateau And Diagnostic Gate

The R1b broadfix strong-torsion continuation reached a stable but incorrect
torsion plateau. Increasing the formal torsion weights was active, but did not
produce a meaningful direction/sign improvement:

```text
epoch torsion cosine: approximately 0.01-0.04
epoch sign accuracy: approximately 0.52
prediction / target amplitude ratio: approximately 0.38-0.40
7+ torsion complexes: direction approximately random
```

Decision:

```text
do not continue the same strong-torsion long-run configuration
do not increase torsion loss weights again
do not reconnect legacy torsionflow_v2 / torsion-refiner paths
do not add a multi-hypothesis head before target and observability audits
```

At that stage, the active strict torsion output was the scalar
`strict_se3_decoder.torsion_head` plus the existing static residual. Current
ligand coordinates do reach the Dynamic Backbone, so torsion state is not
completely absent; however, the direct per-bond readout has no explicit current
quad angle, oriented outer-atom geometry, rotating-fragment representation, or
dynamic fragment torque. This is a high-confidence architectural limitation,
but it must be separated from target/schema and multi-torsion coupling errors.

The required gate at that stage, before any new torsion architecture or long
training, was:

```text
scripts/audit_torsion_failure.py --mode target_audit
scripts/audit_torsion_failure.py --mode sign_probe
```

`target_audit` uses single-torsion replay as the schema decision metric. A
full multi-torsion current-state dihedral residual is reported only as a
coupling diagnostic, because other torsions can change the same measured quad.
`sign_probe` derives the correct recovery sign from the measured dihedral
response after applying +/- perturbations; it does not assume the graph quad
orientation from the requested rotation sign.

Both audit modes require the matching `run_config_detailed.json` and cross-check
its common fields against checkpoint compact metadata. Probe plans are fixed
before the checkpoint loop, so every checkpoint sees the same complexes,
torsion indices, deltas, time, and context. Geometry-invalid probes are excluded
from model sign metrics, and `delta_deg` denotes the full FM displacement rather
than the already-scaled current-state angle. The target audit also independently
compares graph-quad crystal angles with sidecar crystal theta values.

Only if target replay agreement passes and the current head fails the
single-bond sign probe should a checkpoint-compatible, zero-last
fragment-aware torsion residual head be implemented. Multi-torsion curriculum
and clean/recovered source separation follow after the single-bond overfit test.

### 2026-07-10 Target-audit result and v0.2 migration decision

The clean-root audit evaluated 384 complexes and 2092 graph torsions. All 2092
passed schema-aligned single-torsion replay, finite geometry response, target
sign, and velocity reconstruction. There were no invalid quads, non-finite
targets, or ineffective denominators. This rejects a systematic graph schema,
rotating-group, `apply_torsions_inplace`, or `theta_dot=-dtheta0` sign bug.

The audit did confirm a separate target semantic defect. For every audited
torsion, the legacy stored crystal angle obeyed:

```text
theta_crystal_sidecar = wrap(pi - theta_crystal_graph)
```

Normal conformer pool rows were generated with RDKit signed dihedrals. The
trainer directly evaluated `wrap(theta_pool - theta_crystal_sidecar)`, mixing
the two conventions. Therefore the historical RDKit conformer displacement is
incorrect even though its downstream application/replay is internally
self-consistent. This is a confirmed training-label bug. It is not yet proven
to be the only cause of the strong-torsion plateau.

Implemented decision:

```text
v0.1 crystal: project_custom_pi_minus_rdkit
v0.1 normal pool: rdkit_signed_dihedral

v0.2 crystal: rdkit_signed_dihedral
v0.2 pool: rdkit_signed_dihedral
```

`scripts/migrate_rdkit_torsion_sidecar_v01_to_v02.py` performs a non-destructive
cache-root migration. It converts crystal theta and preserves normal RDKit pool
theta. Legacy `crystal_theta_fallback` / emergency fallback pool rows are the
exception: they copied the old crystal angle and must also be converted. The
trainer now rejects old, unknown, or mixed metadata instead of guessing from
values.

At that stage, the required order was: migrate the two clean roots, rerun target audit with the
same sampling seed, require crystal and pool reconstruction rates >=0.995, then
run a 1000-5000 optimizer-step fixed-target diagnostic from a pre-strong-
torsion checkpoint. Recovered roots, new torsion heads, curriculum changes, and
new long training remained blocked until that comparison was available. This
paragraph records the pre-V3 migration decision and is not current policy.

Migration execution completed on 2026-07-11:

```text
total/ok/failed = 31372 / 31372 / 0
Apo2Mol graph + v0.2 sidecar = 23365 / 23365
APObind graph + v0.2 sidecar = 8007 / 8007
Apo2Mol crystal fallback = 88
APObind crystal fallback = 53
```

Every output sidecar reports v0.2 and RDKit signed-dihedral conventions for
crystal and pool theta. This completes migration coverage, not the final target
contract: the next evidence must come from the updated same-seed legacy
bad-vs-fixed audit and v0.2 conformer-reconstruction audit.

Both audits completed successfully. The historical selected-conformer records
provide the strict paired causal comparison:

```text
bad/fixed sign agreement = 0.53861
bad/fixed wrapped MAE = 1.92981 rad
historical/fixed raw |delta| mean = 1.69627 / 1.39601 rad
historical/fixed 110-degree cap fraction = 0.45459 / 0.38241
7+ torsion bad/fixed sign agreement = 0.52388
APObind bad/fixed sign agreement = 0.43574
Apo2Mol bad/fixed sign agreement = 0.66346
```

Thus about 46% of evaluable historical targets had the wrong direction under
the corrected convention; APObind was worse than chance and 7+ torsion cases
were nearly chance. The v0.2 audit independently passed
`sidecar_v02_contract_ok`, `pool_reconstruction_contract_ok`, and
`target_application_contract_ok`; crystal/pool/capped reconstruction rates were
1.0 with approximately 5e-7-rad MAE, and invalid/non-finite counts were zero.

Audit sampling originally included the full cache-root path, so adding the
`_torsion_v02` suffix changed the 384-complex sample plan. This does not affect
the paired legacy bad/fixed result or v0.2 contract pass. The audit tool now
canonicalizes migrated root suffixes so future A/B sampling remains stable.

The decision at that stage was to permit a 1000-5000 optimizer-step clean-v0.2
fixed-target run from a pre-strong-torsion checkpoint while keeping recovered
roots, additional torsion-weight increases, head redesign, and long training
disabled until direction/cosine improved across 1-2, 3-6, and 7+ torsion strata
without damaging pose/protein DOFs.

## 2026-07-12 Torsion StateFlow V3 Implementation

The clean-v0.2 correction removed the confirmed target semantic bug, but the
legacy strict torsion readout still lacked sufficient explicit current-phase
and fragment-coupling structure. A checkpoint-compatible V3 branch is now
implemented. It preserves public `theta_dot`, freezes the retired torsion head,
adds endpoint/paired losses and a balanced real-RDKit curriculum, and persists
its warmup origin across continuation checkpoints. This is an implementation
milestone, not an efficacy result. At that stage, the required next evidence
was a GPU contract, 200-step smoke, and external fixed sign probe; those gates
were later superseded by the July 13 handoff-reported corrective and long run.

The subsequent P0 review found and fixed two implementation-invalidating
details before GPU training: componentwise axis products were replaced by true
rotation-invariant dot-product features, and zero-LR optimizer groups now have
their gradients cleared/excluded from clipping during V3-only warmup. Strict
schema/state validation, endpoint-loss `s_min` consistency, retired-head bypass,
and first-migration versus same-run optimizer/scaler resume semantics were also
hardened. These are contract fixes only; they do not yet establish improved
torsion accuracy.

The first real clean-v0.2 V3-only 500-update run subsequently established a
partial positive result. Sign-flip improved from the legacy roughly 0.019 to
0.183, and endpoint-derived velocity reached 0.199, but both-correct remained
0.073 and antisymmetry error 0.909. The direct residual became one-sided
positive and slightly degraded the endpoint-derived sign response; the endpoint
itself remained close to current-phase identity. The decision at that stage was
to keep the shared decoder/backbone frozen, run one checkpoint-compatible
500-update corrective warmup with direct mix zero and stronger paired
objectives, and then repeat the fixed external probe. That corrective stage is
historical and must not be repeated as the current next action.

## 2026-07-13 Handoff-Reported V3 Corrective And Long Run

The project handoff reports that corrective training with direct residual mix
zero improved the direction probe, followed by a roughly 5.7k-relative-update
V3-focused run with low-LR shared adaptation. Reported matched-probe results:

```text
checkpoint     sign flip    both correct    antisymmetry error
808700         0.2653       0.1640          0.868
813165         0.3623       0.2440          0.747
818150 final   0.3732       0.2496          0.733
```

These results are recorded as handoff evidence, not locally verified run
evidence: the current workspace does not contain the server checkpoint or log
pack. The reported long run is a torsion-V3 main objective plus conservative
shared backbone/decoder adaptation; fullres and lowrank receptor objectives
were not strongly trained. Decision remains conditional: compare 808700 and
the final checkpoint by closed-loop rollout before promoting the final model to
the generator mainline. Do not infer docking improvement from sign probes only.

## 2026-07-16 Fixed-100 All-DOF Capacity Test

The V3 final checkpoint subsequently warm-started a fixed 100-complex,
oracle-pocket all-DOF diagnostic using 50 Apo2Mol clean and 50 APObind clean
complexes. The run completed 15,000 optimizer updates without OOM, non-finite
failure, or sample skipping. The archive adds the two diagnostic overlays:

```text
configs/train_coflowdock_overfit100_all_dof.yaml
configs/train_coflowdock_overfit100_capacity_optim.yaml
```

Reported server artifacts:

```text
manifest:
  /home/dataset-local/data_local/wuzheyu/outputs/overfit100_all_dof_manifest_clean2root_20260714_run1/selected_ids_manifest.json
  sha256=d2483e05f44b85085d92e6f08405f5845a78b753e77e4a3f7175d4bb3d741453

step5000:
  /home/dataset-local/data_local/wuzheyu/outputs/overfit100_allDOF_5000_clean2root_from_step100_gpu3_run1/ckpt_step5000.pt

step15000:
  /home/dataset-local/data_local/wuzheyu/outputs/overfit100_allDOF_continue100ep_from_step5000_gpu3_run1/ckpt_step15000.pt

matched evaluation:
  /home/dataset-local/data_local/wuzheyu/outputs/overfit100_fixed4t_matched_eval_gpu23_run4
```

The first same-seed attempt was not a valid matched comparison because restoring
checkpoint RNG state changed the sampled states. A corrected evaluation removed
RNG/optimizer payloads and reported `[FIXED_STATE_MATCH_PASS]` for 400 identical
states per checkpoint (`100 complexes x 4 t values`). Handoff-reported matched
results were:

| Metric | Start | Step 5000 | Step 15000 | Start to 15000 |
|---|---:|---:|---:|---:|
| Total step loss | 0.589604 | 0.542494 | 0.510182 | -13.47% |
| Ligand translation loss | 0.007994 | 0.007843 | 0.007902 | -1.14% |
| Ligand rotation loss | 0.213299 | 0.210527 | 0.208026 | -2.47% |
| Ligand torsion loss | 0.151094 | 0.138507 | 0.123675 | -18.15% |
| Local chi loss | 0.027264 | 0.027275 | 0.027337 | +0.27% |
| Full-res residue translation | 5.332761 | 4.784603 | 4.460131 | -16.36% |
| Full-res residue rotation | 0.414909 | 0.377749 | 0.370675 | -10.66% |
| Full-res chi | 0.718618 | 0.705229 | 0.701251 | -2.42% |
| Low-rank translation | 1.094562 | 0.876196 | 0.778288 | -28.90% |
| Low-rank rotation | 0.135589 | 0.124176 | 0.121888 | -10.10% |
| Translation cosine | 0.349207 | 0.371478 | 0.364925 | +4.50% |
| Rotation cosine | 0.274318 | 0.279434 | 0.307476 | +12.09% |
| Torsion cosine | 0.091514 | 0.110572 | 0.125682 | +37.34% |
| Torsion amplitude ratio | 0.914284 | 0.932683 | 0.891037 | moved below 1 |
| Torsion sign accuracy | 0.550125 | 0.562986 | 0.569480 | +1.94 points |

The durable conclusion is narrower than “the model overfits 100 complexes.”
The generator has real one-step capacity for torsion, protein frames, and
low-rank motion. Local chi is the clearest failure, full-res chi is weak,
translation is near a plateau, and torsion amplitude calibration regressed.
The branch does not prove complete pose improvement or justify promoting
step15000. At the July 16 handoff, the next diagnostic was chi-only controlled
overfit followed by a standard matched closed-loop rollout. The 2026-07-27
Static V5 promotion decision supersedes that action.

## 2026-08-05 APObind Official CCD Fixed16 Altloc Repair

The first official-CCD fixed16 revalidation passed 14/16 samples; `1ado` and
`1ajq` failed at entry atom enumeration because alternate-conformation rows
were combined into an ambiguous pseudo-instance. The compiler-local selector
was repaired to keep the historical component instance, separate PDB models,
and evaluate each coherent blank-plus-single-altloc candidate without mixing
conformations.

The rerun
`apobind_fixed16_official_ccd_altlocfix_20260805_100415` passed all 16/16
samples under the all-pass policy. Both repaired samples selected model 1,
altloc A and had 0.0 A coordinate RMSD. Across all 16 rows, official CCD
strict sanitization, official stereo validation, and agreement with the
historical mapping were true; no failure rows were published. The evidence
archive SHA256 is
`86be1cf990de249cbeac62d734d7cf4226b1d2e9dfcdc800a62e9e2fefadb407`.

This closes the fixed16 authority gate and validates the altloc/model fix. It
does not establish full APObind recovery statistics or authorize a full
AIDocking/PT rebuild. The next controlled experiment is a bounded expansion
over the eligible raw-apo `RECOVERABLE_UNIQUE` candidates, followed only after
that result by a full authority build.

## 2026-08-05 APObind Authority Expansion256: v2 Stereo Classification Superseded

The first 256-row expansion reused the repaired compiler and the pinned CCD
snapshot. It selected 256 raw-apo `RECOVERABLE_UNIQUE` rows with cached entry
mmCIF, prepared 256 entries and 251 CCD components, and ran with 24 workers.
The all-pass result was correctly `FAIL`: 242 rows passed and 14 rows failed,
so no authority manifest was published.

All 14 failures were emitted by the v2 stereo gate. Five atom observations and
two bond observations were opposite assigned descriptors; three atom
observations were `UNASSIGNED`, and four bond observations were
`STEREONONE`. No new alternate-location ambiguity, coordinate mapping failure,
CCD strict-sanitize failure, or runtime error was observed.

Subsequent code audit found that v2 used the legacy approximate RDKit CIP path
and incorrectly collapsed absent perception into mismatch. That is a compiler
semantic defect, not a reason to accept the 14 or weaken the gate. Compiler v3
uses the accurate CIP labeler and records `PASS`, `CONFLICT`, or `UNRESOLVED`;
both latter cases remain unpublishable. Therefore the v2 `242/14` split is
historical evidence only and must not be used as a production keep/exclude
decision. The same fixed manifests must be rerun under v3.

The follow-up disposition audit matched zero of the 14 rows to the historical
P0.5 table (which contains 825 rows); all 14 are newly exposed rows without
an existing historical adjudication. The disposition package hash
was verified as
`5b823f0a6517722320d2529395ccc71d418c1842f8fc694ac71622d6440c22c7`.
# 2026-08-05 APObind full official-CCD authority evidence

The immutable compiler-v4 full run selected the closed `2,306 + 630 = 2,936`
recovery candidates and published 2,872 rows: 2,257 historical unique rows and
615 P0.5 stereo-validated rows. It recorded 36 stereo conflicts, 12 unresolved
stereo rows, five entry-instance failures, six PDB/mmCIF byte-hash differences
and five historical/current CCD numeric-index differences. Archive, internal
evidence, compiler evidence, row-count and ID-partition hashes passed. The 11
format/index differences are superseded as exclusion reasons by compiler v5;
the original v4 run remains immutable evidence and is the base of a bounded
repair/merge rather than being overwritten.

## 2026-08-06 Static V6b PF Selector Rank: V1 smoke audited, V2 objective required

The historical two-GPU V1 smoke
`static_trunk_v6b_pfselector_smoke200_2gpu23_from_E9_fix_staticcfg_run1`
completed 200 optimizer updates from the V6b E9 checkpoint with restored Static
optimizer state.  Its evidence archive SHA256 is
`f8e308bc34ead251ee514986dc26bd4633890b38118a7166864d2755ae7bfed2`.
It established that the parameter-free PF atom-wise selector RankNet path was
finite and connected end-to-end; it did **not** establish an improvement in
Sparse context quality.

The independent audit found that V1 mixed rank-local Global/PF/Sparse
distance/coverage fields with DDP-reduced selector and Sparse diagnostics.  It
also reported an epoch `mean` obtained by averaging step-derived ratios rather
than a raw-sum pooled Static summary.  More importantly, pre-existing
coverage-weighted distance and pocket losses were rank-local before DDP
averaging.  With one complex per rank, the local coverage denominator cancels;
a rank with zero valid labels also dilutes the other rank's gradient.

The immutable V1 run is retained for historical reproduction.  The next
objective is therefore
`v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp`: same V6b
parameters/state-dict, architecture ID, LR, scalar weights, Sparse cap, Route
quota, sampler, cache/PT and downstream paths, but all Static
coverage-weighted distance and pocket losses use global numerator/global
denominator DDP reduction.  V2 adds only diagnostics: DDP raw-sum/pooled epoch
logging, final Sparse `atomwise_only` / `route_quota_only` / `both`
provenance, flat scalar contribution fields, and external fixed-manifest and
isolated-gradient evaluators.  It is a new objective version, so it must take a
fresh 200-update smoke from E9 before a new ten-complete-epoch run.  It is not
an objective-identical continuation of V1.
## 2026-08-13 fixed64 Head C versus Pairformer-joint decision experiment

To avoid inferring a frozen-`pf_z` limitation from a readout-only failure, the
Head C launcher now has a matched `pairformer_joint` mode. The frozen arm asks
whether a 247,105-parameter pointwise readout can decode existing E6 `pf_z`;
the joint arm asks whether the same readout succeeds when only the local
Pairformer is allowed to reshape `pf_z`. All data, seed, loss, dropout, batch
and update-budget variables remain matched. Neither arm is a production model
promotion, and a joint-arm success does not by itself establish held-out
generalization.

## 2026-09-04 PT V2 semantic repair server and real16 gates

The corrected PT V2 covalent-authority, ARG-chi4 period and ligand torsion
validity contracts passed the server executable contract. The uploaded log
SHA256 is `e7f3a2768710827fa4c267ecbb954c423d87b0c5c86cc9de1130cda265db3b9d`.

The following bounded real-data build used the current source hashes and new
protocol identities. APObind and Apo2Mol each published, strictly loaded and
scientifically replayed 8/8 samples with zero contract failures. Archive
SHA256 is `66bbac4303907d68d31f49f690ff48f3c8fa3d914e96a29d976eefd9a6aea2b1`;
both internal scientific hash trees passed. Protein chi coordinate replay was
within 4.13e-7 rad. The known ligand reachability tails remained diagnostics.

This run closes the normal real-sample semantic build gate and permits the
frozen selected full build. It does not establish category prevalence for
ARG chi4, explicit crosslinks/disulfides or invalid ligand torsion geometry,
because selection was not feature-targeted. Those distributions belong to the
full-root audit, not another mixed-smoke loop.
# 2026-09-06 practical PT failure repair

User authorized nonessential quality relaxation without changing the FM mainline.
Implemented canonical stereo-probe copy fix and zero-with-validity provenance
for unavailable Gasteiger INPUT features (existing legacy convention). Verified
8 identity and 10 charge real archived inputs locally with RDKit 2025.09.3;
7 focused unit tests pass. Finite-charge payloads unchanged. No target, seed
energy, mapping, checkpoint or production-selection relaxation. Independent
dataset jobs now finish independently on ordinary dataset failure. Full server
PT verification is pending; 19 metal seed/bond failures were not declared fixed.
