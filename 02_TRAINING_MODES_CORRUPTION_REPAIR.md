# 02 Training Curriculum, Stability, And Continual Learning

Last updated: 2026-09-12

## Dynamic V3 ligand endpoint target policy (2026-09-12)

New training may explicitly use `best_legal_reachable_v1`.  For each sample,
the measured-angle endpoint A and stored same-seed optimized witness B are
replayed by the current Torch decoder and fitted to measured holo coordinates.
B is selected only when its stored projection has parity, its metadata is
legal, both rigid fits are identifiable, and its canonical RMSD improves over
A by more than 1e-4 A.  Otherwise A is retained.  The selected internal
conformer is the single source for ligand torsion, rotation and translation
q1 teachers.  The source distribution, FM interpolation, model, six losses and
inference state are unchanged.

## Dynamic V2 startup-aware FM measure (2026-09-09)

Review amendment: the time mixture below now accompanies `apo_near_v1`.
Exact-zero draws use exact apo; positive-time draws sample independent
INPUT-only apo-near protein translation, rotation and chi sources. Thus the
protein velocity teachers change to source-to-fixed-endpoint velocities.
Ligand source/teacher and all endpoint labels are unchanged. The old exact-apo
path is retained only through the explicit `exact_apo` source policy for
matched evaluation and historical reproduction.

The standalone Dynamic trainer now defaults to `startup_mixture_v1`:

```text
25%  exact t = 0
25%  t ~ Uniform(0, .05)
50%  t ~ Uniform(0, 1)
```

The time sampler alone changes only the regression sampling measure; the
source-policy amendment above additionally changes protein q0/path/teachers.
It preserves q1, masks, units and six FM objectives. Exact
start and near-start mass are required by the observed V4 failure at rollout
startup; full-path mass is retained to learn the complete vector field. The
legacy `uniform_v1` policy remains explicit for historical reproduction.

Architecture V2 is checkpoint-incompatible at four readout prefixes and the
frame-state input. V4 reuse is a controlled weights-only initialization with a
fresh optimizer/scaler/counters and a new output directory, never exact resume.

## Dynamic V2 constrained protein path (updated 2026-09-08)

V4 supersedes the translation-only correction below: physical residue frames
receive coupled translation and SO(3) rotation corrections. Independent raw
frame velocities remain the supervised variables; corrected physical frames
are derived, never fed back as raw state. This is needed to close crosslinked
cycles that admit no fixed-rotation solution. Tolerances and head masks remain
unchanged. Full stereochemistry is not guaranteed by bond-length constraints.

Protein frame heads and losses still act only on
`prot_res_frame_action_valid`. A frame-valid residue excluded for a disulfide
or other crosslink is instead a deterministic dependent state: its current
rigid transform is transported from the nearest connected independent frame,
then whole-residue translations are corrected against authoritative peptide
and other inter-residue covalent INPUT lengths. Both q(t) and every free
integration step call this same INPUT-only construction. Independent raw frame
variables follow the linear translation/fixed-axis rotation path; their
velocities are the FM targets. Physical frames are decoded from these raw
variables without feeding projected frames back into integration. Holo
coordinates, target validity and measured target lengths are not inference
projection inputs.

The correction uses bounded coupled Newton/matrix-free CG iterations and
requires a converged length residual (float32 1e-4 A, float64 1e-8 A), otherwise
it raises a diagnostic error. Real residual, timing and
peptide/crosslink geometry remain promotion evidence; iteration count does not
prove convergence or full bond-angle/planarity/stereochemical validity. The
former target-corrected coordinate auxiliary is disabled and nonzero requests
fail until it is reformulated on the constrained rollout. No PT rebuild or
model shape migration is required, but this changed vector field requires a
fresh optimizer/scaler/counter training run.

## 1. Why This Model Needs Staged Training

CoFlowDock is not a simple rigid docking head. It learns a coupled flow over:

```text
global ligand translation / rotation
ligand torsion
full-residue protein frame translation / rotation
all-residue and local side-chain chi
auxiliary endpoint / mechanism signals
```

These tasks have different difficulty and different signal-to-noise ratios.
They also have different frequency character: translation and coarse pocket
placement are low-frequency/global signals, while ligand torsion, side-chain
chi, contact geometry, clash removal, and residue-frame pocket response are
high-frequency/local signals. Neural generative models often learn the low
frequency/global part first, so high-frequency binding geometry needs explicit
curriculum, active metrics, and closed-loop checks.

Training all of them at full strength from the beginning is risky because:

1. Global pose errors can dominate local torsion labels.
2. Torsion can become under-amplified and the ligand internal conformation does
   not move enough.
3. CoFlow and FM can supervise the same `theta_dot` from different current
   states, so equal-strength torsion supervision can create direction conflict.
4. Protein flexibility labels are sparse and noisy compared with ligand pose
   labels.
5. Closed-loop inference can fail even when teacher-forced loss decreases.

Therefore the practical route is staged, but not because the final task is
staged. The final task is still one joint blind flexible docking process. The
staging is a training curriculum to make the vector field learnable.

## 2. Coarse-To-Fine Or Fine-To-Coarse

For this project, the right default is coarse-to-fine with early torsion
protection.

```text
coarse first:
  learn pocket-scale translation / rotation and nonzero torsion response

fine next:
  strengthen torsion direction and amplitude

joint later:
  after BRSE3/e3nn decoder stabilizes, reintroduce CoFlow/CB gradually
```

Pure fine-to-coarse is not suitable as the main route because local torsion and
side-chain response only make physical sense once the ligand is near a plausible
pocket state. However, torsion and protein DOF cannot be delayed too long. The
previous failure mode was exactly that torsion stayed too small and too weak,
and the new full-protein heads start from checkpoint-safe near-zero outputs.
So Stage 1 already needs torsion amplitude/sign losses, and later stages must
monitor whether full-res/low-rank/all-res protein outputs are truly nonzero.

## 3. Recommended Training Stages

### Historical Stage A: BRSE3/e3nn strict decoder cold-start

At that historical stage, this route superseded older CoFlow-on continuation
commands. It is not the July 13 active handoff action.

Goal:

```text
reuse the old weak-NCI checkpoint backbone
cold-start the new strict SE(3) decoder
train full-data FM/full-DOF outputs plus weak interaction supervision
keep CoFlow online decoy, CoFlow losses, and CB bridge off until the decoder is stable
```

Recommended character:

- source checkpoint:
  `/home/dataset-local/data_local/wuzheyu/outputs/coflowdock_4roots_from_step281600_to_epoch21_fulldof_weaknci_gpu23/ckpt_latest.pt`
- output directory:
  `/home/dataset-local/data_local/wuzheyu/outputs/brse3_e3nn_tplite_stage1_noCoFlow_noCB_interloss_10ep_4gpu0123`
- use `--load_backbone_only 1`
- use `--resume_force_decoder_cold_start 0` so wrapper restarts preserve new
  Stage A decoder weights
- keep CoFlow/CB disabled and all CoFlow loss weights zero
- keep weak interaction pair/geometry losses active
- start from an empty auto-OOM blacklist unless the user asks otherwise

Exit criteria:

- backbone load report shows old backbone reuse and no accidental old decoder
  reuse
- strict decoder gradients and output amplitudes are finite for active DOFs
- FM pose/torsion and protein frame/chi metrics remain stable
- weak interaction coverage has nonzero active windows
- no persistent OOM/NaN/DDP stalls

The older staged notes below are curriculum context for future runs and
ablations, not the current command default.

### Stage 0: chain smoke

Goal:

```text
prove the code path, DDP, cache loading, checkpoint loading, sidecars, and logs work
```

This stage does not prove model quality.

Exit criteria:

- no crash
- no NaN/Inf
- sidecar counts are correct
- `coflow_lig_tor_target_mode=current_geom` appears when CoFlow online is on
- checkpoint saves

### Stage 1: small-subset global FM plus torsion alive

Goal:

```text
prove the model can overfit a small dataset and produce nonzero ligand torsion
```

Recommended character:

- small controlled subset only
- `use_coflow_online_decoy=0` or CoFlow very weak
- main FM torsion on
- torsion amplitude and sign auxiliary on
- moderate global pose difficulty

This answers: can the model learn the basic current-state velocity map?

Exit criteria:

- total loss and main FM pose components trend downward
- torsion prediction amplitude is nonzero
- torsion valid mask is not mostly empty
- sign/cos metrics are not stuck at random or negative forever
- no exploding rotation/torsion losses

### Stage 1b: torsion-focused overfit on a controlled subset

Goal:

```text
push ligand torsion amplitude and direction harder on a controlled subset
```

This stage exists because the earlier model under-rotated torsions.

Recommended character:

- continue from Stage 1 checkpoint
- keep global pose present, but emphasize torsion amplitude/sign
- use hard/refine states enough to expose larger torsion residuals
- do not add high-weight CoFlow ligand torsion yet

Exit criteria:

- `theta_dot` no longer collapses near zero
- torsion amp ratio improves
- sign agreement improves or at least does not degrade
- loss decrease is not only from easy zero-mask batches

### Stage 2: CoFlow all-on, low-weight ligand torsion

Goal:

```text
add protein/chi/frame CoFlow supervision while avoiding theta_dot conflict
```

Recommended character:

- `use_coflow_online_decoy=1`
- `coflow_lig_tor_target_mode=current_geom`
- CoFlow ligand torsion low weight
- CoFlow protein residue frame and chi kept as weak auxiliary signals
- ColdBridge-CoFlow fusion can be on, but its weight/schedule should ramp
  smoothly instead of abruptly replacing the FM teacher

This stage answers: can the joint model consume CoFlow sidecars without damaging
the main FM ligand pose field?

Exit criteria:

- CoFlow self-consistency diagnostics remain good if forensic dump is run
- main FM torsion does not collapse
- CoFlow losses are finite and nonzero when masks exist
- no new branch dominates total loss

### Stage 3: full-data formal training

Goal:

```text
train on full caches, with root selection explicit
```

Recommended character:

- continue from the current handoff checkpoint named in `README.md` and
  `coflowdock_training_guidance.md`
- use `--epochs_add N`
- use `--steps_per_epoch 0` so every sample is consumed each epoch
- keep CoFlow ligand torsion off or low weight depending on the current stage
- keep full-DOF heads enabled by default:
  `enable_fm_protein_fullres_path=1`, `enable_fullres_outputs=1`,
  `enable_allres_chi_head=1`; the lowrank/domain-like coarse response path is
  retired and must not be restored
- use schedule ramps for global/local/CoFlow/ColdBridge loss strengths
- monitor every epoch and keep checkpoints

For that historical Stage A run, CoFlow/CB were off and weak interaction
supervision was on. The staged plan allowed CoFlow only after the strict decoder
stabilized.

Legacy-v1 active data decision (not a PT V2 admission rule):

```text
default formal line:
  Apo2Mol clean + Apo2Mol recovered + APObind clean + APObind recovered

controlled ablation:
  Apo2Mol clean + Apo2Mol recovered
```

Exit criteria:

- every epoch completes all dataloader steps
- no dataset root silently contributes zero samples
- total loss does not show persistent upward drift
- torsion amplitude stays alive after moving from subset smoke to full data
- fixed controlled-subset anchor evaluation does not catastrophically regress

### Stage 4: longer training and ablations

Only start this after Stage 3 is stable.

Useful ablations:

- clean roots only versus clean plus recovered roots
- CoFlow ligand torsion weight 0.0 / low / default
- CoFlow protein-only auxiliary
- current_geom versus sidecar only for diagnostic comparison
- different refine/search schedules

Do not run long training to answer a basic target-semantics question. Run
forensics first.

## 4. How To Judge Training Stability

Do not judge stability from total loss alone. Use four layers.

### Layer A: data and runtime stability

Stable means:

- no NaN/Inf
- no OOM retry loop
- checkpoint saves
- DDP ranks do not diverge
- `steps_per_epoch` is what you expect
- sample counts per cache root are nonzero

For formal full training, `--steps_per_epoch 0` should auto-resolve to the full
dataloader length. This is the setting for "every sample is eaten".

### Layer B: teacher-forced loss stability

Stable means:

- smoothed total loss trends down or plateaus reasonably
- main FM translation/rotation/torsion are not fighting wildly
- no component is permanently zero only because masks are empty
- auxiliary losses do not dominate the objective

For this project, a lot of zeros can be normal because many auxiliary masks are
sparse. The question is not "are there zeros" but:

```text
when valid targets exist, are predictions nonzero and improving?
```

### Layer C: torsion health

This is the most important layer after the previous weak-torsion failure.

Healthy signs:

- torsion valid count is nonzero on a meaningful fraction of steps
- target torsion amplitude is nonzero
- predicted torsion amplitude is not stuck near zero
- amp ratio trends upward from severe under-rotation
- sign agreement/cos improves over time or at least does not collapse
- CoFlow ligand torsion uses `current_geom`

Risk signs:

- `theta_dot` mean and p95 remain tiny while targets are large
- sign agreement stays around random with high target magnitude
- CoFlow ligand torsion has high weight and conflicts with FM
- sidecar target mode appears in a formal run

### Layer D: closed-loop behavior

The model is trained as a velocity field, so teacher-forced loss is not enough.
You need periodic inference/trace checks:

- does multi-step integration move ligand toward holo-like pose?
- does torsion actually change in generated trajectories?
- does refinement improve instead of freezing?
- are failures concentrated in large ligands, many rotatable bonds, or repaired
  ligand samples?

Closed-loop checks should be run on:

- controlled-subset anchor set
- clean full-data validation subset
- recovered-cache subset separately

## 5. How To Judge Continual Learning

Here "continual learning" means continued training from an earlier checkpoint
keeps improving on new/full data without forgetting the small-set ability that
was already learned.

Use these checks:

| Check | Good sign | Bad sign |
|---|---|---|
| Epoch numbering | continuous with `--epochs_add` | resets unexpectedly to epoch 0 |
| First100 anchor loss | stable or slowly better | sudden large regression |
| Full-data loss | improves after adaptation | persistent upward drift |
| Torsion amplitude | remains alive | collapses after adding CoFlow/full data |
| CoFlow branch | finite weak auxiliary | dominates or destabilizes total loss |
| Closed-loop trace | motion improves | teacher loss down but inference frozen |

A short-term increase in loss after adding full data can be normal. It becomes a
problem if it persists after enough steps and is accompanied by torsion collapse,
NaNs, or anchor-set forgetting.

## 6. When To Move To The Next Stage

Move forward only when the current stage answers its question.

```text
Stage 0 -> Stage 1:
  code path works

Stage 1 -> Stage 1b:
  overfit begins, torsion is nonzero but still too weak

Stage 1b -> Stage 2:
  torsion amplitude/direction are alive

Stage 2 -> Stage 3:
  CoFlow current_geom branch and full-DOF heads run without damaging FM torsion

Stage 3 -> Stage 4:
  full data is stable for multiple checkpoints
```

Do not advance just because the command finished. Advance because the diagnostic
question was answered.

## 7. PT V2 seed/corruption contract

PT V2 establishes one ligand origin for Static, Dynamic training and
inference: the pinned canonical RDKit conformer stored in
`input_graph.lig_atom_pos_seed`. Protocol v3 tries the historical ETKDGv3 route
first, then deterministic bounded fallbacks. It selects the lowest finite
bounded-refinement result while preferring converged candidates when available;
optimizer convergence remains provenance, not an ordinary-organic admission
condition. The seed is not crystal-selected and is not a claim of the
molecule's global minimum. Unsupported metal/cofactor seed chemistry is outside
the current generator-training profile.

Dynamic corruption remains target-directed supervision: the holo-like target
is used to construct the training state and vector-field target, but is not a
forward conditioning input. The PT V2 target also contains a projection of the
crystal pose into the validated V2 rigid-body/torsion action space. This
projection is a reachability diagnostic/teacher artifact; it does not select
the canonical seed or define torsion bonds.

For the first clean Dynamic restart:

- freeze the promoted Static Trunk;
- use the PT V2 canonical seed for both Static and Dynamic;
- use only V2-derived torsion actions/compatibility aliases;
- keep corruption within/near the supervised pocket curriculum rather than
  adding an unvalidated full-protein far-placement task;
- keep the crystal complex as the terminal target;
- audit rigid-only versus V2-action reachable RMSD and explicitly exclude or
  stratify high-unreachable samples before changing the model's DOFs;
- do not restore the retired lowrank/domain-like targets.

Switching a running checkpoint from legacy PT to PT V2 is a data-distribution
migration, never exact resume. Static weights may warm-start under the explicit
shape/architecture contract; Dynamic training must use the documented
weights-only/fresh-optimizer migration boundary where applicable.
