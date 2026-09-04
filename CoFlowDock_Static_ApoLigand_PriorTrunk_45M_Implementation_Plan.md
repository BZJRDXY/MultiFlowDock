# CoFlowDock Route-Free Global-Distogram Static Trunk

## Status

This document defines the current V5 Static Trunk architecture. V5 retains the
trained final-capacity V4 computation and adds migration-safe Global Belief
Recycle. The former
route-first implementation, independent broad/contact/distance/uncertainty
heads, and selected-edge-only distance training have been retired.

The V5 implementation is checkpoint-migratable but not V4 same-architecture:

- the complete V4 protein/ligand intra, global mixer/distogram, six-block local
  Pairformer, sparse Cross-Block, and conditioning tensors retain names/shapes;
- Backbone, Strict Decoder, Terminal Affinity, and Terminal NCI trained tensor
  shapes are unchanged;
- retired Static Trunk head tensors are skipped;
- only chunked pair/distogram/route feedback adapters and three small residual
  scales cold-start;
- migration must use shape-safe loading and reset optimizer/scaler state.

## Purpose

Given only:

```text
apo receptor structure
+ ligand identity/graph
+ seed ligand conformer internal geometry
```

the Trunk must learn two coupled capabilities:

1. locate the coarse ligand-specific pocket over the whole apo protein;
2. build a precise pose-free ligand-atom x pocket-residue representation for
   Fusion, Dynamic Backbone, Strict Decoder, Affinity, and NCI.

It must not read current `x_t`, diffusion/flow time, holo coordinates, crystal
ligand coordinates, interaction labels, or any label-selected forward edge.

## Mature-Design Basis And Adaptation Boundary

This redesign follows the transferable part of AlphaFold 3 and Boltz rather
than copying their task setting:

- AlphaFold 3 evolves single/pair representations and uses a distogram as a
  structural auxiliary/readout consumed alongside those representations by the
  diffusion path.
- Boltz likewise treats pairwise geometric representation as shared structural
  context instead of defining geometry through many unrelated task heads.
- CoFlowDock adapts that principle to blind apo-ligand docking by predicting a
  full ligand-atom x apo-residue distogram before sparse cross selection, then
  refining a bounded high-resolution interface for the dynamic full-DOF model.

The V5 causal sequence is fixed:

```text
recycled protein/ligand singles
-> full A x R pair initialization
-> sparse-axis Global Factorized Pair Mixer
-> pass0 global distogram and residue/anchor route
-> detached chunked pair/distogram/route-uncertainty feedback
-> pass1 and final-pass global distogram/route
-> predicted broad pocket
-> six-block local Pairformer
-> confidence/diversity sparse selection
-> recycled sparse Z_lr
```

The global mixer/recycle never constructs dense `A x R x R` or `A x A x R`
activations. Its protein axis uses a chunk-built apo-coordinate 24-NN graph;
its ligand axis uses covalent and reliability-gated seed-internal spatial
edges. Dense triangle and attention operations remain bounded to the predicted
96-192 residue broad pocket.

Intra/Global/Sparse execution counts are `3/3/3` for migration safety. Earlier
global passes run under `no_grad`; their feedback is detached. The final global
pass alone is differentiable through the V4 global modules and the V5 feedback
adapters. Setting all three feedback scales to zero must reproduce one-pass V4
canonical outputs and broad/sparse edge indices within BF16 tolerance.

The adaptation is deliberately not an all-token structure predictor copy:
protein and ligand remain independently rigid-transform invariant; seed
cross-geometry, current `x_t`, time/noise, holo coordinates, and loss-selected
edges are forbidden from the Static Trunk forward.

Primary references:

- AlphaFold 3 paper: https://www.nature.com/articles/s41586-024-07487-w
- AlphaFold 3 official output contract:
  https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md
- Boltz official repository: https://github.com/jwohlwend/boltz
- Boltz-1 paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11601547/
- Boltz-2 paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12262699/

## Canonical Outputs

The canonical outputs are deliberately small:

```text
S_lig       ligand atom singles
S_res       protein residue singles
S_anchor    anchor singles
Z_lr        sparse high-resolution ligand-atom x residue pairs
D_global    full ligand-atom x protein-residue distogram logits
```

The existing public fields below remain compatibility views:

```text
route_logits_res / route_logits_anchor
contact_logits / distance_logits / uncertainty_logits
```

They are derived from the same distogram and sparse interface state. They are
not independent Trunk tasks or independent competing heads.

The old NCI and generalized-DOF relevance heads are physically removed. Their
public fields are parameter-free neutral tensors so trained terminal scorer
shapes remain loadable while those scorers are recalibrated to canonical `S/Z`
and distogram-derived compatibility fields. NCI type prediction belongs to the
separate Terminal NCI scorer; DOF relevance belongs to the dynamic model.

## Forward Architecture

```text
protein apo intra graph              ligand seed intra graph
          |                                    |
          +------- shared-weight intra recycling -------+
                               |
                     S_res_global, S_lig_global
                               |
       full ligand atom x protein residue low-rank distogram
                               |
                   D_global[A, R, distance_bins]
                               |
             +-----------------+------------------+
             |                                    |
      distogram-derived                      top-m ligand
      pair proximity                         residue belief
             |                                    |
             +---------- residue/anchor route ----+
                               |
              label-free predicted broad pocket
                  (default 96-192 residues)
                               |
       dense triangle multiplication / triangle attention /
          pair transition / pair-biased single updates
                               |
      pair-confidence + atom/residue-diversity sparse selection
                               |
                 sparse Cross Blocks + recycling
                               |
                    Z_lr and refined singles
                               |
           small residual refinement of selected D_global
```

### Global recycling

Global recycling repeats shared protein and ligand intra blocks. Recycled
single states are stop-gradient by default. Local Pairformer and sparse cross
states never feed back into the global distogram phase, so an early incorrect sparse pocket
cannot become a self-confirming global route.

### Full global distogram

The global branch evaluates every ligand atom x protein residue pair before
any cross Top-K. It uses a factorized per-bin projection to avoid allocating a
dense `A x R x pair_hidden` representation. Default distance centers cover
2-48 Angstrom.

The global pair logits depend on:

- recycled ligand/protein single representations;
- static ligand/residue chemistry compatibility;
- no ligand-protein cross coordinates.

This preserves independent rigid-transform invariance of apo protein and seed
ligand.

### Pocket routing

Pair proximity is an expectation under `D_global`, not a learned route head.
Residue route is top-m pooled across ligand atoms so ligand size does not
artificially inflate scores. Anchor route is a normalized aggregation of
residue route probabilities; there is no independent anchor MLP.

### Broad-pocket Pairformer and sparse precision stage

The complete Pairformer is deliberately local: it receives every ligand atom
and only residues selected by the distogram-derived broad route. It maintains
cross, ligand-intra, and residue-intra pair tables and applies full triangle
multiplication, triangle attention, pair transition, and pair-biased single
updates. Chunked attention bounds activation memory. The full-protein global
stage remains factorized and never constructs heavy `A x R x R` or
`A x A x R` tensors.

Ligand intra geometry uses bond attributes, seed-internal distance RBFs, and
covalent/spatial edge types. Spatial-geometry dropout is active during training
so one RDKit conformer is only a weak invariant condition.

Sparse edges are selected only from predicted distogram proximity and
distogram-derived residue route. No positive labels are forced into forward.
Sparse `Z_lr` receives:

- ligand and residue singles;
- global ligand/residue contexts;
- the selected full distogram distribution;
- route/proximity scalars;
- chemistry compatibility.

Shared sparse Cross Blocks then recycle and refine `Z_lr`, `S_lig`, and
`S_res`. A small non-zero initialized residual maps refined `Z_lr` back to the
same global distance-bin semantics, ensuring Cross Blocks receive gradients
from the first optimizer step.

## Training Objective

Default Static Trunk training has one hierarchical representation objective and
one small coarse-pocket objective:

```text
L_static_distance =
    L_balanced_global_distogram
  + lambda_sparse * mean(
      L_balanced_broad_pairformer,
      L_balanced_sparse_refinement
    )

L_static = L_static_distance + 0.08 * L_anchor_route_CE
```

with default `lambda_sparse = 0.25`.

Both terms use the same distance bins and endpoint geometry. This is one
hierarchical objective, not two unrelated heads.

The loss uses:

- all ligand-atom x residue pairs per complex;
- adjacent-bin soft targets;
- per-complex normalization;
- capped inverse-frequency bin weighting;
- near/mid/far region balancing.

This prevents far pairs from dominating merely because they are numerous.

Training must be judged at both required semantic levels:

```text
coarse pocket range:
  static_anchor_dcc_*
  static_anchor_topK_hit
  static_route_pocket_res_recall20

precise pocket representation:
  static_sparse_contact_recall_4p5
  static_sparse_near_recall_6A / 8A
  static_global_distance_expected_mae
  static_sparse_distance_expected_mae
  static_sparse_distance_ce_near / mid / far
```

Global CE decreasing without route/DCC and sparse native-neighborhood recall
improving is not sufficient evidence that the Trunk learned its intended job.

Anchor-route CE is the only default explicit coarse-pocket classification loss.
Optional locator fine-tuning may add anchor center/ranking supervision, but
the default Trunk pretraining objective does not enable broad/contact/
uncertainty/NCI/relevance losses.

## No-Leak Boundary

Forward is label-free:

```text
allowed:
  apo residue features/coordinates/intra graph
  seed ligand features/coordinates/intra graph
  static chemistry and ESM features

loss-only:
  crystal ligand coordinates
  holo-aligned endpoint residue coordinates
  pocket/contact/interaction labels
```

Endpoint geometry is consumed only by
`multiflowdock/train/static_trunk_losses.py` after forward returns. It cannot
alter distogram logits, route scores, sparse edges, recycling, or `Z_lr`.

## Downstream Integration

### Static Conditioning / Dynamic Backbone / Strict Decoder

Existing shapes are preserved:

```text
S_lig/S_res/S_anchor: 256
Z_lr:                 160
legacy distance view: 8 bins
```

The former large Fusion/projector is retired. A lightweight zero-last adapter
maps static token and pair channels into Backbone and Decoder widths; a run9 V2
migration reuses this adapter while a route-first legacy source may not.
Backbone and Strict
Decoder trained tensors remain exact-load targets. The 8-bin distance, contact,
and uncertainty fields are deterministic views of the refined global
distogram, so they no longer disagree by construction.

Backbone receives adapted scalar token conditions at initialization and after
each message layer. Every dynamic ligand-residue cross pair queries the full
global distogram; a matching sparse `Z_lr` is an additional high-resolution
condition. Decoder consumes the same pair semantics at its own hidden width.
There is no static force/torque projector and no direct static DOF residual.

The downstream Local Interface Builder keeps its separate
`static_trunk_route_quota`; this quota is not a Trunk forward selector.

### Terminal Affinity / Terminal NCI

Their scorer architectures and checkpoint schemas remain independent and
unchanged. They may continue from trained scorer checkpoints, but they must be
paired with a trained new Static Trunk checkpoint and fine-tuned to the new
Static representation distribution.

Terminal training fails fast if an old route-first Static Trunk checkpoint is
supplied. Silent freezing of random global-distogram tensors is forbidden.
The old NCI/relevance input slots remain neutral during scorer migration; no
random or stale Trunk head is silently treated as a meaningful prior.

## Parameter Budget

V3 adds 6,167,434 parameters over the V2 run9 Trunk: 6,070,376 in the default
four-block local Pairformer and 97,058 in ligand-geometry/bridge parameters.
Seed noncovalent geometry does not alter the reused ligand topology blocks: it
uses a small gated residual branch. Pairformer ligand-intra RBFs are masked
outside the configured radius and attenuated across rotatable-bond paths.
The exact materialized total must come from the server PyTorch environment;
stale pre-rewrite Fusion counts are not authoritative.

The canonical server contract on 2026-08-02 materialized the final V5/V6
default Trunk at **51.871M parameters**. V6 adds no learned residue-pocket
head, so its count remains identical to V5. Contract checks use a 50-54M guard
window to catch accidental module growth or loss while allowing only minor
environmental materialization differences. The historical 35-48M test window
predated the final Global Mixer/Pairformer/Recycle capacity and is retired.

## Active Config

Use:

```text
configs/train_coflowdock_static_trunk.yaml
configs/train_coflowdock_static_trunk_only.yaml
configs/train_coflowdock_static_trunk_global_distogram.yaml
```

The retired
`configs/train_coflowdock_static_trunk_distance_only_continue.yaml` must not
be used.

For a V2 run9 or legacy route-first Static Trunk checkpoint:

```text
static_arch_migration=1
resume_shape_safe=1
resume_load_optimizer=0
resume_load_scaler=0
resume_reset_optimizer_if_partial=1
```

## Required Verification

Run before server smoke:

```text
python -m compileall -q multiflowdock scripts tools
python scripts/check_static_trunk_training_contracts.py
python scripts/check_static_trunk_v5_contracts.py --device cuda
python scripts/check_static_ddp_contract.py
python scripts/check_static_only_logging_contract.py
```

The contract must verify:

- full `A x R` global pair count;
- independent protein/ligand rigid-transform invariance;
- no holo/label forward inputs;
- sparse edges unchanged by independent rigid transforms;
- global, broad-Pairformer, and sparse distogram gradients;
- Pairformer attention chunk/shape bounds and pair-confidence ordering;
- exact-zero NCI contribution when `nci_available=False`;
- no retired route-first heads;
- exact new-module and total parameter counts;
- exact loading of every non-static dynamic tensor during static migration.
- fixed-key DDP-global rescue/harm aggregation even when a rank has no valid
  local endpoint label;
- internal V5 one-pass/three-pass zero-feedback canonical output and
  broad/sparse edge equivalence after loading V4 weights; this is not an
  external V4 golden-output claim;
- cost-stratified fixed-256 matched V4/V5 and V5 pass0/pass1/final CE, MAE,
  top1 DCC, topK, recall20, conditional/strict rescue and harm, with fail-fast
  promotion thresholds;
- high-cost-32 forward audit with optional OOM-blacklist exclusion.
