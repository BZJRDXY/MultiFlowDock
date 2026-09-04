# BRSE3 e3nn Tensor-Product Lite Upgrade Changelog

## 2026-06-18 Gate-Free Protein DOF Modulation

- Removed multiplicative strict-decoder gates from residue-frame, all-residue
  chi, local chi, and low-rank receptor updates.
- Repurposed the old response channels as signed basis/velocity coefficients
  without changing parameter tensor shapes.
- Kept gate-named public fields as neutral-one compatibility placeholders.
- Removed protein-frame gate multiplication from closed-loop inference.
- Made `lr_mult_full_dof_heads` apply to strict protein heads.
- Added weak protein under-amplitude penalties and corresponding diagnostics.

## Scope

This patch upgrades the interface-preserving BRSE3 decoder with a real e3nn tensor-product / spherical-harmonics Equiformer-lite block while keeping the public training contract unchanged.

Kept unchanged:

- `backbone.*` reuse semantics.
- Forward input schema.
- `SE3TorsionFieldOutput` field names.
- Trainer loss field access.
- `current_geom` target logic.
- weak-NCI sidecar / masks / candidate-pair semantics.
- local-flex selection / candidate-pair construction.
- OOM resume / dashboard / metrics compatibility.

Changed:

- Added compact e3nn TP-lite block inside `strict_se3_decoder`.
- Added true spherical-harmonics + `o3.FullyConnectedTensorProduct` message passing on sparse ligand atom ↔ protein atom edges.
- e3nn scalar updates consume only invariant quantities: scalar messages and vector norms.
- e3nn vector messages are returned as equivariant basis cues and added to ligand/protein atom force contexts.
- Added CLI/config flags for e3nn TP-lite.
- Default `strict_se3_hidden_dim` changed from `1792` to `1632` to keep total parameters around 85M after adding TP-lite.

## Parameter target

With `field_hidden=128`, `strict_se3_hidden_dim=1632`, `strict_se3_e3nn_tp_scalar_channels=64`, `strict_se3_e3nn_tp_vector_channels=16`, and two TP-lite blocks:

```text
backbone params          ≈ 41.932M
strict decoder no e3nn   ≈ 40.259M
e3nn TP-lite estimate    ≈ 2.215M
estimated total          ≈ 84.4M
```

This keeps the model under the requested 85M target while adding real tensor-product equivariant capacity.

## New CLI flags

```bash
--strict_se3_use_e3nn_tp 1
--strict_se3_e3nn_tp_scalar_channels 64
--strict_se3_e3nn_tp_vector_channels 16
--strict_se3_e3nn_tp_lmax 2
--strict_se3_e3nn_tp_radial_hidden 192
--strict_se3_hidden_dim 1632
```

## Equivariance audit

The audit script now supports the e3nn path:

```bash
python tools/check_full_dof_equivariance.py \
  --mode both \
  --hidden 128 \
  --decoder-hidden 1632 \
  --use-e3nn-tp 1 \
  --tol 1e-3
```

On machines without e3nn installed, use `--use-e3nn-tp 0` only for syntax/geometric-basis regression testing.

## Implementation notes

The TP-lite block is intentionally compact:

- input scalar irreps: `64x0e`
- spherical harmonics: `0e + 1o + 2e`
- output irreps: `64x0e + 16x1o`
- dynamic tensor-product weights from an RBF radial MLP

It is not a full EquiformerV2 stack, but it is a real e3nn tensor-product block suitable for the current interface-preserving decoder.
