# 01 Dataflow, Architecture, And No-Leak Boundary

## 2026-09-11 Dynamic V3 angular readout boundary

V3 changes only two downstream readouts.  Ligand rotation combines centered
current directions and existing l=1 features through four restricted
SO(3)-covariant channels.  Protein chi retains one canonical action per valid
chi and adds a current-state 6 A bond-axis environment readout.  Its ligand
branch may be empty without disabling chi; its protein branch excludes only
the queried chi's distal rotating group.

The external chi graph uses current coordinates, INPUT atom chemistry, INPUT
topology and Dynamic representations.  Local atoms have atom-level Equiformer
features; remote atoms inherit their owning all-residue representation instead
of joining the expensive atom backbone.  It does not use holo distances,
target pockets or target-derived move masks.  Static and pocket-search
ownership are unchanged.

## 2026-09-09 Dynamic V2 geometric-readout boundary

The current standalone Dynamic architecture consumes the current joint state,
time and an externally supplied training/inference pocket. It does not search
the whole protein for a pocket. Its SE(3)-equivariant state path includes both
the independent raw protein frame variables and their INPUT-covalent-
constrained physical decode. Raw and physical values are separate information;
only raw frame variables are integrated.

The ligand rotation head uses centered current ligand coordinates, invariant
radial gates and equivariant direct/cross moments. Protein frame translation
and rotation use separate scalar-conditioned l=1 readouts. Protein chi remains
one canonical scalar action per valid chi and now consumes chi order, symmetry,
period, axis, rotating-group geometry and contextual residue/group features.
No target coordinate, holo pocket or target-derived move mask enters these
forward features. Optional Frozen Static context remains optional; it is not
required for standalone Dynamic execution.

## 2026-08-09 V6C FRONT training-only boundary

`static_workspace8_stage=FRONT` is a training-only Static-front execution
boundary. It reads the same apo-safe Static inputs, runs Global/Route/Broad and
Pairformer, predicts Workspace8 over Broad atom-residue pairs, and returns
before legacy Top-K selection and Sparse Cross. Holo heavy-atom U8 labels are
used only in loss/diagnostics and never enter the forward selector.

For schema compatibility this stage returns empty selected-edge tensors and an
empty `Z_lr`; the canonical local distance endpoint is Pairformer distance.
Consequently FRONT output is not a valid Dynamic context and must not be used
for production docking inference. Existing A1/A2/B_PROBATION/B execution is
preserved for historical reproduction and later Phase-II work.

## 2026-08-09 V6C Workspace8 Static boundary

V6C adds a Pairformer-pair Workspace8 admission score. Static forward may use
only `pf_z`, packed ligand/residue indices, Broad membership and finite tensor
availability to form candidate validity and variable-size Sparse edges. It may
not receive holo coordinates, heavy-atom U8 labels, target-valid masks, current
dynamic pose, or time. The authoritative heavy-aware `<8 A` target and its
validity mask are built after forward by
`multiflowdock/train/static_workspace8_geometry.py` and consumed only by
training/evaluation. No target-valid field exists in
`StaticApoLigandPriorOutput`.

The 768 value is a maximum pair capacity, not a fill target. When thresholding
admits more pairs, the cap protects one best pair per admitted residue before
filling remaining slots by pair score. When thresholding admits none, one
inference-valid global-best pair is retained and the emergency event is logged.

## 2026-08-02 Anchor-Free Static V6 Boundary

The current Static-only source no longer predicts or returns a pocket-center
Anchor. It reads only apo receptor features/coordinates, ligand graph/chemistry,
and seed internal geometry. Global and Broad selection remain label-free.

```mermaid
flowchart TD
  I["apo protein + ligand graph/seed invariants"] --> G["Global full ligand-atom x residue distogram"]
  G --> R["deterministic whole-protein residue retrieval"]
  R --> B["label-free Broad residue context"]
  B --> P["complete Broad Pairformer A x R"]
  P --> S["Sparse selected-pair refinement"]
  S --> M["overwrite selected pairs into Final Broad"]
  M --> Q["Broad-only local_pocket_logits_res"]
  R --> F["whole-protein Global fallback"]
  Q --> F
  F --> O["final_pocket_logits_res"]
  H["holo heavy atoms"] --> L["loss and metrics only"]
  Q --> L
  O --> L
```

The original representative-distance supervision is unchanged. Heavy-atom
pocket labels do not construct forward edges, masks, Broad sets, Sparse pairs,
or residue scores. They are created only inside the loss/diagnostic module.

Score ownership is explicit. `route_logits_res` is the whole-protein Global
retrieval view. `local_pocket_logits_res` is valid only inside the predicted
Broad mask and is consumed by Broad-local ranking/calibration. The deterministic
`final_pocket_logits_res` starts from Global Route and overwrites Broad residues
with Local PF/Sparse pooling; `pocket_logits_res` is retained only as a
compatibility alias of this Final score. Consequently Final whole-protein AP is
an end-to-end metric, while Local AP isolates ranking inside Broad.

The loss graph remains joint: Local PF/Sparse representations depend on Global
features, so a Local pocket loss may update Global parameters. That is an
intentional probe contract, not proof that gradients are conflict-free. A
future detach requires measured loss-wise gradient cosine or demonstrated
Global-distance/Broad-recall regression.

Downstream boundary: `StaticTrunkFusion`, learned Dynamic `p_anchor`, and the
Decoder are not migrated here. Graph/PT Anchor fields still exist for those
legacy consumers. Joint/closed-loop execution with V6 is forbidden until a
new residue-based conditioning/action contract is designed; the field raises
an explicit error rather than fabricating an Anchor from residue scores.

## 2026-07-27 Audited Forward And Blind-Evaluation Contracts

The active Static Trunk V5 run is apo/seed-only and no forward label leak was
confirmed in its static-only path. Its legal inputs are apo protein,
ligand graph/chemistry, and seed-ligand internal geometric invariants. Holo
coordinates, true-pocket/target labels, `x_t`, time, and seed-ligand placement
relative to the apo frame are forbidden. Crystal/holo data may construct loss
targets only.

Static and dynamic routing must be separated:

```mermaid
flowchart TD
  A["apo + ligand/seed invariants"] --> S["Static V5 full A x R distogram"]
  S --> SR["rule-derived Static residue/anchor route"]
  SR --> BP["predicted broad pocket"]
  BP --> F["Static Fusion/Adapter"]
  X["current x_t + time"] --> DB["Dynamic Backbone"]
  F --> DB
  DB --> PB["learned p_anchor / p_res belief"]
  PB --> C["bounded dynamic context selection"]
  X --> R["current-pose distance rules"]
  T["chi topology"] --> R
  R --> M["chi_enable_mask / local_chi_index"]
  C --> L["Local Interface Builder context"]
  M --> L
  L --> D["Strict Decoder action proposals"]
```

`p_anchor` and `p_res` are learned beliefs. `chi_enable_mask` and
`local_chi_index` are rule-based action topology derived from the current pose
and legal chi definitions; they are not Backbone predictions. `local_res` is a
context set and must not be equated with residues whose coordinates move.

Three confirmed boundaries apply before blind closed-loop evaluation:

1. `tools/infer_usfmdock_upperbound_trace_audit.py` is an upper-bound/trace
   audit utility. Its temporary forward configuration omits Static ESM, causing
   a train/inference conditioning mismatch. This does not affect current
   static-only training.
2. Holo-derived stable-core masks are loss/diagnostic information and must be
   disabled in blind evaluation. Any future stable-core selection must be
   apo-only, using apo geometry/secondary structure/input confidence or a model
   prediction.
3. Static-enabled inference must fail fast if `prot_res_pos_apo` or equivalent
   apo residue coordinates are missing. Falling back to current dynamic
   receptor coordinates would violate the Static contract.

True-RMSD candidate choice is an oracle upper bound, not blind production
ranking. The audit found no other established multi-step sampler that provides
canonical blind model-ranked Top-1. A production contract therefore still
needs: blind generation, model confidence/ranking, and model-ranked selection.

These are `CLOSED_LOOP_EVAL_BLOCKER` / `CONTRACT_HARDENING` findings, not
`CURRENT_STATIC_TRAIN_BLOCKER` findings.

Last updated: 2026-07-14

For the full forward/interpolation/loss system design, see
`08_SYSTEM_DESIGN_FORWARD_SCHEDULE_LOSS.md`.

## 1. Problem Definition

The current CoFlowDock task is flexible blind docking:

```text
input:
  ligand identity / SMILES-derived graph
  apo protein structure
  -> construct or sample a seed ligand conformer

target:
  holo-like ligand pose
  holo-like hierarchical protein conformational response

generated terminal output:
  predicted holo-like protein-ligand complex
```

The model is not just a rigid docking scorer. It learns a state-dependent flow
field over ligand and protein degrees of freedom.

`holo-like` is deliberate: a generated complex is not the experimental holo
reference. `Ligand-bound structures` may name a plural candidate set, but is too
narrow for the joint ligand-plus-protein output.

## 2. Main Degrees Of Freedom

The model/loss system currently treats these as separate but coupled outputs:

| Degree of freedom | Meaning | Main use |
|---|---|---|
| Ligand translation | Move ligand center in 3D | global search and pocket placement |
| Ligand rotation | Rigid body SO(3) orientation | global orientation |
| Ligand torsion `theta_dot` | Internal rotatable-bond velocity | conformer correction and pose refinement |
| Protein full-residue frame translation | residue-level receptor displacement | global/local apo-to-holo response |
| Protein full-residue frame rotation | residue-level receptor orientation | backbone/frame response target |
| Protein all-residue chi | K=4 side-chain torsion slots per residue | broad side-chain response |
| Local active protein chi/frame | pocket-focused residual refinement | induced-fit pocket adaptation |
| Endpoint / mechanism auxiliaries | recognition and region signals | weak supervision and diagnostics |

The compatibility-named K=4 lowrank/domain-like coarse response branch is
retired and is not a current degree of freedom. Retired checkpoint/config keys
exist only in explicit migration audit code; they must not recreate the branch
or be reinterpreted as full-residue frame motion.

In the strict decoder, ligand and protein DOFs now share the same modulation
principle: invariant state-conditioned signed coefficients over equivariant
geometric bases for vector outputs, and direct bounded scalar velocities for
torsions. Protein frame/chi updates do not use multiplicative learned
gates. Legacy gate-named output fields are neutral compatibility placeholders.

Important: `theta_dot` is one shared model output. If two losses supervise it
from different current states, they can both be individually correct while still
pointing in opposite directions. This is why target-state consistency matters.

## 3. Current State And Target Semantics

The project has two important current states during training:

```text
FM current state:
  fm_b.lig_pos_t
  fm protein full-residue path state when full-res targets exist
  target = FM current -> holo

CoFlow online current state:
  coflow_decoy.lig_pos_t
  coflow_decoy protein residue state
  optional ColdBridge path-fused protein state
  target = CoFlow current -> holo
```

The old CoFlow ligand torsion target used a sidecar delta that was not computed
from the actual online decoy coordinates. That created a target-state mismatch.

The correct default is now:

```text
coflow_lig_tor_target_mode = current_geom
```

This recomputes ligand torsion residual from:

```text
actual coflow_decoy.lig_pos_t current torsion
actual holo ligand torsion
wrapped angular residual
```

Legacy `sidecar` mode is only for ablation or forensic comparison.

For protein, the same principle now applies:

```text
coflow_res_tr_target_mode = current_geom
```

After CoFlow noise and optional ColdBridge fusion change the current protein
state, the residue-frame target must be recomputed from that actual current
state toward the holo endpoint.

### 3.1 Current Candidate Interface And Belief-Guided Routing

Each forward step distinguishes broad routing from local interface selection:

```text
broad routing:
  p_anchor / p_res -> belief-weighted anchor and residue context

local candidate interface:
  current ligand coordinates in x_t
  -> bounded nearby residues, protein atoms, flexible chi entries, and
     ligand-atom/residue candidate pairs
```

The local object is a **current candidate protein-ligand interface**, not a
known binding interface. It is recomputed as `x_t` changes and can be wrong in
early blind-search states. This is expected: when the ligand is at a wrong
surface region, the local path sees that provisional neighborhood rather than
the target pocket. Broad anchor/residue routing remains available so a local
miss is not intended to erase all global pocket information.

The candidate-pair branch exposes one shared multi-output interaction/geometry
projection: interaction-type logits, pair distance, and geometry distance,
angles, and offset. When supervised by holo interaction sidecars, these are
target-contact recovery or native-compatible contact guidance. Their gradients
shape the shared representation during training; `inter_pair_*` outputs are not
fed back as a direct same-forward coordinate force or update. Factual current
interaction prediction would require labels computed from the current geometry.

The strict candidate-pair mode retains `inter_inst_*` fields for output
compatibility, but direct instance predictions are empty. Trainer-side matching
can still supervise candidate-pair geometry from matched instances.

## 4. No-Leak Forward Boundary

Formal inference input is apo protein plus ligand identity. Therefore anything
derived from holo labels must not be fed into the forward pass as model input.

Allowed:

- sidecars used to build loss labels
- sidecars used for post-hoc diagnostics
- current-pose-derived masks that can be computed from the current state
- apo protein features
- ligand graph/RDKit features available before docking

Not allowed:

- holo flexible-region masks as forward inputs
- interaction labels as forward inputs
- target endpoint coordinates as model conditions
- precomputed current->holo velocities as model input

The current config keeps this boundary explicit:

```yaml
strip_interaction_from_forward: 1
strip_flex_label_masks_from_forward: 1
use_current_pose_flex_masks_forward: 1
allow_label_interaction_forward: 0
```

Inference/validation must keep the same boundary. For current v05 checkpoint
audits, use `tools/infer_usfmdock_upperbound_trace_audit.py` with
`--upperbound-profile formal_v05`: this changes only the sampling/refine profile
to match training better; it does not permit holo labels as forward inputs.

## 5. Required Cache Artifacts

For Stage2/v05 training, each valid sample should contain:

```text
graph.pt
protein_esm_sidecar.pt
protein_atom_static.pt
protein_flex_topology_sidecar.pt
rdkit_torsion_sidecar.pt
energy_sidecar.pt
interaction_sidecar.pt
coflow_flex_endpoint_sidecar.pt
coflow_region_mechanism_sidecar.pt
coflow_path_probe_sidecar.pt
coflow_bridge_sidecar.pt
coflow_global_anchor_sidecar.pt
coflow_loss_mask.pt
```

Available cache roots:

```text
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02
/home/dataset-local/data_local/wuzheyu/datasets/cache/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02
```

Use recovered roots explicitly. Do not silently merge them over the clean roots.
The formal broad-data line uses all four `_torsion_v02` roots: Apo2Mol clean,
APObind clean, Apo2Mol recovered, and APObind recovered. The reported counts are
23,365 / 8,007 / 1,235 / 5,123 with zero overlap; recheck them on the server
before command generation. Any two-root line must be labeled as a controlled
ablation or diagnostic and is not the default formal policy.

## 6. Core Architecture In Words

The useful paper-level description is:

```text
CoFlowDock represents flexible docking as a coupled flow over ligand rigid-body,
ligand internal torsion, full-residue receptor frame motion, low-rank/domain-like
protein motion, all-residue chi, and local pocket refinement degrees of freedom.
The model observes an apo-conditioned current state and predicts velocities that
move the joint protein-ligand system toward the holo endpoint.
```

The most important design choice is that velocities are state-dependent. A
target is only meaningful relative to the current state that produced it.

Training decoys are not model rollouts. The CoFlow online decoy is constructed
by the trainer from cached sidecars, interpolation/noise, and optionally the
ColdBridge path. Inference rollout is a separate closed-loop process that uses
the model's own predicted velocities step by step.

At inference, the implemented inner loop is therefore:

```text
x_t -> belief-guided routing + current candidate interface
    -> multi-DOF update -> x_(t+1)
    -> recompute routing and local context
```

This is state-conditioned dynamic inference, not yet a learned high-level
search/refine planner or an RL policy. Candidate-bank confidence, terminal
affinity, and a future recognition controller belong to later outer-loop stages.

## Route-Free Static Trunk Boundary

The Static Trunk is a separate apo/seed-only prior path:

```text
apo protein + seed ligand internal geometry
  -> independently invariant protein/ligand intra recycling
  -> lightweight full ligand-atom x residue global distogram
  -> distogram-derived residue/anchor pocket belief
  -> label-free predicted broad pocket (default 96-192 residues)
  -> dense local Pairformer over all ligand atoms x broad residues
  -> pair-confidence/diversity sparse interface selection
  -> recycled sparse Cross Blocks produce precise Z_lr
  -> lightweight zero-last adapter maps S/Z/distogram into dynamic widths
  -> Backbone repeatedly conditions current-state representations
  -> Strict Decoder alone predicts actual multi-DOF velocity
```

The Static Trunk forward must never accept `x_t`, time/noise, current
protein-ligand geometry, holo coordinates, interaction labels, or label-selected
edges. Crystal/holo endpoint geometry is introduced only after forward by the
global/sparse distogram loss. It cannot change route, Top-K, recycling, or
`Z_lr`.

Global recycling refines only protein/ligand intra singles. Local Pairformer and
sparse cross states never feed back into global pocket prediction. Heavy
triangle multiplication/attention and pair transition are bounded to the
predicted broad pocket; the full-protein branch never allocates dense
`A x R x pair_hidden`, `A x R x R`, or `A x A x R` states. Sparse recycling
operates only after Pairformer pair confidence has selected a candidate
interface. The conditioning adapter
does not inspect `x_t`, emit equivariant force bases, or add a direct coordinate/
DOF update. Current-state dependence remains in Backbone and Strict Decoder.

Canonical Static outputs are singles, sparse `Z_lr`, and the global distogram.
Route/contact/legacy-distance/uncertainty fields are deterministic
compatibility projections from that shared geometry belief. Independent
broad/contact/uncertainty heads and selected-edge-only distance supervision are
retired. Bond attributes and seed-internal distance RBFs enter the ligand intra
path with covalent/spatial edge types; geometry dropout makes the seed conformer
a weak invariant condition rather than a binding-pose cue.

The downstream dynamic route bridge ranks sparse Static pairs by a
pair-specific product of refined distogram proximity and residue-route
confidence. Its bounded quota reserves confidence-ranked ligand-atom and
residue diversity before global score fill; packed index order is never a
selection criterion.

Retired Static NCI uses an explicit `nci_available` contract. When false, raw
NCI features, probability summaries, and candidate-score contributions are
exact zero. Consumers must not reinterpret neutral logits through
`sigmoid(0)=0.5`.

## 7. Practical Failure Modes

| Symptom | Likely cause | First check |
|---|---|---|
| ligand torsion remains tiny | target amplitude/valid mask/weight issue | torsion target self-consistency and amp ratio |
| CoFlow and FM torsion disagree | different current states | do not flip global sign |
| CoFlow torsion loss looks active but harmful | wrong target mode or too high weight | use `current_geom`, lower CoFlow torsion weights |
| many zero fields in dashboard | inactive auxiliary branch or masks empty | check valid counts, not only scalar zeros |
| good loss but bad closed-loop | train/infer integration mismatch | run trace/inference audit |

## 8. Data V2 physical no-leak boundary

The executable V2 boundary is earlier than model forward:

```text
AIDocking V2 INPUT
  apo.pdb + ligand_identity.sdf
        -> PT V2 INPUT
           canonical ligand seed/internal invariants
           validated Torsion V2 topology/actions
           apo residue/atom/chi topology
           apo ESM residue embedding

AIDocking V2 TARGET
  holo.pdb + ligand_holo_target.sdf
        -> PT V2 TARGET
           apo-aligned crystal ligand
           V2-action reachability projection
           apo/holo protein and CoFlow supervision
```

The strict loader requires an explicit profile. `input_only` opens only INPUT
artifacts; supervised training opens the registered TARGET set. Root/sample
indexes, hashes, artifact UIDs and payload keys are checked before values are
merged. Strict `input_only` never injects crystal/projection names. A separate,
explicit legacy-PackedBatch adapter may add seed-valued placeholders carrying
mask zero and non-target semantics; no model forward may interpret them as a
target. The strict V2 reachable projection is written in the apo/target frame,
not the canonical seed's arbitrary internal frame.

Static and Dynamic now share the same canonical ligand seed and V2-derived
torsion action set in PT V2. Static consumes only seed-internal invariants;
Dynamic may use the seed as the initial/current geometry for training or
inference. Holo target coordinates never choose the seed, torsion actions,
Static broad set, Dynamic route or protein action topology.

The active lowrank/domain-like coarse response branch is retired. Dynamic
anchor, local/all-residue chi and full-residue frame contracts remain distinct;
their closed-loop promotion requirements are unchanged.
