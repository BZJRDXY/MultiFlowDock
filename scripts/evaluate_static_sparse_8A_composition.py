#!/usr/bin/env python3
from __future__ import annotations

"""Read-only Static V6B Sparse residue composition audit around an 8 Å workspace.

For each fixed-manifest complex, classify mapped protein residues by
    d_union = min(d_CA_like, d_heavy)
where
    d_CA_like = min distance from any valid holo ligand atom to the holo
                residue representative/C-alpha-like point used by Static loss,
    d_heavy   = min ligand-heavy-atom <-> residue-heavy-atom distance.

Bins: <4.5, 4.5-6, 6-7, 7-8, 8-9, 9-10, >=10 Å.
The script re-runs a frozen checkpoint in eval/no-grad mode and never writes
into the training run, checkpoint, or cache roots.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# scripts/ is on sys.path when this file is executed as scripts/foo.py.
from static_trunk_v5_audit_utils import (  # noqa: E402
    REQUIRED_SIDECARS,
    OPTIONAL_ENDPOINT_SIDECARS,
    V6_ARCHITECTURE_ID,
    autocast_context,
    build_fixed_manifest,
    checkpoint_architecture,
    checkpoint_static_state,
    load_excluded_ids,
    load_manifest,
    static_trunk_from_checkpoint_cfg,
    validate_manifest,
)
from multiflowdock.data.cache_dataset import CacheGraphDataset  # noqa: E402
from multiflowdock.data.collate import collate_packed  # noqa: E402
from multiflowdock.data.static_trunk_features import build_static_trunk_forward_inputs  # noqa: E402
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels  # noqa: E402
from multiflowdock.train.static_pocket_recovery_diagnostics import (  # noqa: E402
    build_static_heavy_pocket_labels,
)
from multiflowdock.train.static_trunk_losses import (  # noqa: E402
    _static_complex_coverage,
)
from static_trunk_v5_audit_utils import loss_config  # noqa: E402


BIN_SPECS = (
    ("lt4p5", 0.0, 4.5),
    ("4p5_6", 4.5, 6.0),
    ("6_7", 6.0, 7.0),
    ("7_8", 7.0, 8.0),
    ("8_9", 8.0, 9.0),
    ("9_10", 9.0, 10.0),
    ("ge10", 10.0, float("inf")),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache-root", action="append", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--create-manifest-if-missing", type=int, default=1)
    p.add_argument("--manifest-size", type=int, default=512)
    p.add_argument(
        "--manifest-strategy",
        choices=("random", "cost_stratified", "high_cost"),
        default="cost_stratified",
    )
    p.add_argument("--exclude-id-file", action="append", default=[])
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--progress-every", type=int, default=16)
    return p.parse_args()


def checkpoint_cfg_ns(checkpoint: dict[str, Any]) -> SimpleNamespace:
    raw = checkpoint.get("cfg", {})
    cfg = raw if isinstance(raw, dict) else {}
    return SimpleNamespace(**cfg)


def static_kwargs(batch: Any, device: torch.device, cfg: SimpleNamespace) -> dict[str, Any]:
    static = build_static_trunk_forward_inputs(batch, device=device, cfg=cfg)
    return {
        "lig_atom_feat": static.lig_atom_feat,
        "lig_atom_pos_seed": static.lig_atom_pos_seed,
        "lig_bond_edge_index": static.lig_bond_edge_index,
        "lig_bond_edge_attr": getattr(batch, "lig_bond_edge_attr", None),
        "atom_batch": static.atom_batch,
        "n_atom": static.n_atom,
        "prot_res_feat": static.prot_res_feat,
        "prot_res_pos": static.prot_res_pos,
        "res_batch": static.res_batch,
        "prot_res_edge_index": static.prot_res_edge_index,
        # StaticApoLigandPriorTrunk is Anchor-free.  These legacy batch
        # fields still exist for Dynamic compatibility, but must not be
        # forwarded into the direct Static audit call.
        "sidecar_esm_res_emb": static.sidecar_esm_res_emb,
        "rotatable_bonds": static.rotatable_bonds,
        "torsion_group_tid": getattr(batch, "torsion_group_tid", None),
        "torsion_group_index": getattr(batch, "torsion_group_index", None),
        "sidecar_lig_partial_charge": getattr(batch, "sidecar_lig_partial_charge", None),
        "sidecar_lig_is_hbond_donor": getattr(batch, "sidecar_lig_is_hbond_donor", None),
        "sidecar_lig_is_hbond_acceptor": getattr(batch, "sidecar_lig_is_hbond_acceptor", None),
        "sidecar_lig_is_aromatic": getattr(batch, "sidecar_lig_is_aromatic", None),
        "sidecar_lig_is_hydrophobe": getattr(batch, "sidecar_lig_is_hydrophobe", None),
    }


def manifest_items_with_clean_seed(rows: list[dict[str, Any]], seed_sidecar_name: str):
    by_root: dict[str, list[str]] = {}
    for row in rows:
        by_root.setdefault(str(Path(row["cache_root"])), []).append(str(row["complex_id"]))

    lookup: dict[tuple[str, str], Any] = {}
    required = tuple(dict.fromkeys(tuple(REQUIRED_SIDECARS) + (seed_sidecar_name,)))
    for root, ids in by_root.items():
        ds = CacheGraphDataset(
            root,
            ids=ids,
            require_ok=True,
            sidecar_names=required,
            optional_sidecar_names=OPTIONAL_ENDPOINT_SIDECARS,
            strict_sidecars=True,
        )
        for i in range(len(ds)):
            item = ds[i]
            item.meta = dict(item.meta)
            item.meta.setdefault("source_cache_root", root)
            lookup[(root, str(item.complex_id))] = item

    for row in rows:
        key = (str(Path(row["cache_root"])), str(row["complex_id"]))
        if key not in lookup:
            raise RuntimeError(f"MANIFEST_ITEM_MISSING:{key}")
        yield lookup[key]


def prepare_batch(item: Any, device: torch.device) -> Any:
    return collate_packed([item]).to(device)


def bin_name_for_distance(d: float) -> str:
    for name, lo, hi in BIN_SPECS:
        if d >= lo and d < hi:
            return name
    return "ge10"


def q(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    w = pos - lo
    return float(xs[lo] * (1.0 - w) + xs[hi] * w)


def safe_div(a: float, b: float) -> float | None:
    return None if b <= 0 else float(a / b)


def residue_provenance(output: Any, n_res: int, device: torch.device) -> dict[str, torch.Tensor]:
    atom = getattr(output, "selected_pair_atomwise_mask", None)
    route = getattr(output, "selected_pair_route_quota_mask", None)
    edge_res = output.edge_res_index.to(device=device, dtype=torch.long).view(-1)
    edge_batch = output.edge_batch.to(device=device, dtype=torch.long).view(-1)
    pair_in_complex = edge_batch == 0

    selected = torch.zeros((n_res,), dtype=torch.bool, device=device)
    if bool(pair_in_complex.any()):
        selected[torch.unique(edge_res[pair_in_complex], sorted=False)] = True

    if not torch.is_tensor(atom) or not torch.is_tensor(route):
        return {"selected": selected}
    atom = atom.to(device=device, dtype=torch.bool).view(-1)
    route = route.to(device=device, dtype=torch.bool).view(-1)
    if atom.numel() != edge_res.numel() or route.numel() != edge_res.numel():
        raise RuntimeError("PROVENANCE_PAIR_MASK_SHAPE_MISMATCH")

    atom_res = torch.zeros((n_res,), dtype=torch.bool, device=device)
    route_res = torch.zeros((n_res,), dtype=torch.bool, device=device)
    m = pair_in_complex & atom
    if bool(m.any()):
        atom_res[torch.unique(edge_res[m], sorted=False)] = True
    m = pair_in_complex & route
    if bool(m.any()):
        route_res[torch.unique(edge_res[m], sorted=False)] = True

    return {
        "selected": selected,
        "atomwise_only": atom_res & ~route_res,
        "route_only": route_res & ~atom_res,
        "both": atom_res & route_res,
    }


def analyze_one(output: Any, batch: Any, checkpoint: dict[str, Any]) -> dict[str, Any]:
    device = output.s_lig.device
    endpoint = build_static_endpoint_labels(batch, device=device)
    if endpoint is None or not endpoint.valid:
        return {"status": "SKIP_ENDPOINT_INVALID"}
    B = int(endpoint.ligand_complex_valid.numel())
    if B != 1:
        raise RuntimeError(f"EXPECTED_BATCH1_GOT:{B}")

    cfg_loss = loss_config(checkpoint, selector_diagnostics=False)
    eligible, _, _ = _static_complex_coverage(endpoint, cfg_loss, B)
    if not bool(eligible[0].item()):
        return {"status": "SKIP_COVERAGE_INELIGIBLE"}

    labels = build_static_heavy_pocket_labels(
        batch=batch,
        endpoint=endpoint,
        complex_eligible=eligible,
        positive_cutoff=8.0,
        core_cutoff=4.5,
        far_cutoff=10.0,
    )

    n_res = int(endpoint.res_batch.numel())
    res_in = endpoint.res_batch == 0
    lig_ids = torch.nonzero(
        (endpoint.atom_batch == 0) & endpoint.ligand_valid,
        as_tuple=False,
    ).view(-1)
    res_ids = torch.nonzero(res_in & endpoint.residue_valid, as_tuple=False).view(-1)
    if lig_ids.numel() == 0 or res_ids.numel() == 0:
        return {"status": "SKIP_NO_VALID_ENDPOINT_ATOMS"}

    ca_dmin = torch.full((n_res,), float("inf"), device=device, dtype=torch.float32)
    ca_dmin[res_ids] = torch.cdist(
        endpoint.ligand_pos[lig_ids].to(torch.float32),
        endpoint.residue_pos[res_ids].to(torch.float32),
    ).amin(dim=0)

    heavy_dmin = labels.residue_dmin.to(device=device, dtype=torch.float32)
    mapped = labels.mapped_mask.to(device=device, dtype=torch.bool)
    analysis_mask = res_in & endpoint.residue_valid & mapped & torch.isfinite(ca_dmin) & torch.isfinite(heavy_dmin)
    if not bool(analysis_mask.any()):
        return {"status": "SKIP_NO_MAPPED_RESIDUES"}

    # This is the user's proposed Sparse workspace semantics:
    # useful if either C-alpha-like representative OR any residue heavy atom
    # is close to the holo ligand.  On mapped residues it is exactly min().
    d_union = torch.minimum(ca_dmin, heavy_dmin)

    prov = residue_provenance(output, n_res, device)
    selected = prov["selected"] & res_in
    selected_mapped = selected & analysis_mask
    selected_unknown = selected & ~analysis_mask

    row: dict[str, Any] = {
        "status": "OK",
        "mapped_res_n": int(analysis_mask.sum().item()),
        "sparse_selected_res_n": int(selected.sum().item()),
        "sparse_selected_mapped_res_n": int(selected_mapped.sum().item()),
        "sparse_selected_unknown_res_n": int(selected_unknown.sum().item()),
        "gt_ca_lt8_n": int((analysis_mask & (ca_dmin < 8.0)).sum().item()),
        "gt_heavy_lt8_n": int((analysis_mask & (heavy_dmin < 8.0)).sum().item()),
        "gt_union_lt8_n": int((analysis_mask & (d_union < 8.0)).sum().item()),
        "gt_union_lt6_n": int((analysis_mask & (d_union < 6.0)).sum().item()),
        "sparse_union_lt8_hit_n": int((selected_mapped & (d_union < 8.0)).sum().item()),
        "sparse_union_lt6_hit_n": int((selected_mapped & (d_union < 6.0)).sum().item()),
        "sparse_false_ge8_n": int((selected_mapped & (d_union >= 8.0)).sum().item()),
        "sparse_far_ge10_n": int((selected_mapped & (d_union >= 10.0)).sum().item()),
    }

    for name, lo, hi in BIN_SPECS:
        mask = analysis_mask & (d_union >= lo) & (d_union < hi)
        hit = selected_mapped & mask
        gt_n = int(mask.sum().item())
        hit_n = int(hit.sum().item())
        row[f"gt_{name}_n"] = gt_n
        row[f"sparse_{name}_hit_n"] = hit_n
        row[f"recall_{name}"] = safe_div(hit_n, gt_n)
        row[f"sparse_share_{name}"] = safe_div(hit_n, int(selected_mapped.sum().item()))

    # Aggregate workspace metrics.
    row["recall_lt8"] = safe_div(row["sparse_union_lt8_hit_n"], row["gt_union_lt8_n"])
    row["precision_lt8"] = safe_div(row["sparse_union_lt8_hit_n"], row["sparse_selected_mapped_res_n"])
    row["false_ge8_frac"] = safe_div(row["sparse_false_ge8_n"], row["sparse_selected_mapped_res_n"])

    # Provenance under the same 8 Å semantics.
    for source in ("atomwise_only", "route_only", "both"):
        if source not in prov:
            continue
        src = prov[source] & res_in
        src_mapped = src & analysis_mask
        den = int(src_mapped.sum().item())
        row[f"{source}_res_n"] = int(src.sum().item())
        row[f"{source}_mapped_res_n"] = den
        row[f"{source}_lt8_n"] = int((src_mapped & (d_union < 8.0)).sum().item())
        row[f"{source}_ge8_n"] = int((src_mapped & (d_union >= 8.0)).sum().item())
        row[f"{source}_ge8_frac"] = safe_div(row[f"{source}_ge8_n"], den)
        for name, lo, hi in BIN_SPECS:
            row[f"{source}_{name}_n"] = int(
                (src_mapped & (d_union >= lo) & (d_union < hi)).sum().item()
            )

    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "OK"]
    out: dict[str, Any] = {
        "complex_total_n": len(rows),
        "complex_ok_n": len(ok),
        "complex_skipped_n": len(rows) - len(ok),
        "skip_reasons": {},
    }
    for r in rows:
        if r.get("status") != "OK":
            key = str(r.get("status"))
            out["skip_reasons"][key] = out["skip_reasons"].get(key, 0) + 1
    if not ok:
        return out

    additive_keys = [
        "mapped_res_n",
        "sparse_selected_res_n",
        "sparse_selected_mapped_res_n",
        "sparse_selected_unknown_res_n",
        "gt_ca_lt8_n",
        "gt_heavy_lt8_n",
        "gt_union_lt8_n",
        "gt_union_lt6_n",
        "sparse_union_lt8_hit_n",
        "sparse_union_lt6_hit_n",
        "sparse_false_ge8_n",
        "sparse_far_ge10_n",
    ]
    for name, _, _ in BIN_SPECS:
        additive_keys += [f"gt_{name}_n", f"sparse_{name}_hit_n"]
    for source in ("atomwise_only", "route_only", "both"):
        additive_keys += [
            f"{source}_res_n",
            f"{source}_mapped_res_n",
            f"{source}_lt8_n",
            f"{source}_ge8_n",
        ]
        for name, _, _ in BIN_SPECS:
            additive_keys.append(f"{source}_{name}_n")

    totals: dict[str, float] = {}
    means: dict[str, float] = {}
    for key in additive_keys:
        vals = [float(r.get(key, 0) or 0) for r in ok]
        totals[key] = float(sum(vals))
        means[key] = float(sum(vals) / len(vals))
    out["totals"] = totals
    out["means_per_complex"] = means

    out["workspace_8A"] = {
        "gt_lt8_mean": means["gt_union_lt8_n"],
        "sparse_size_mean": means["sparse_selected_res_n"],
        "sparse_lt8_hit_mean": means["sparse_union_lt8_hit_n"],
        "sparse_ge8_false_mean": means["sparse_false_ge8_n"],
        "recall_lt8_micro": safe_div(totals["sparse_union_lt8_hit_n"], totals["gt_union_lt8_n"]),
        "precision_lt8_micro": safe_div(totals["sparse_union_lt8_hit_n"], totals["sparse_selected_mapped_res_n"]),
        "false_ge8_frac_micro": safe_div(totals["sparse_false_ge8_n"], totals["sparse_selected_mapped_res_n"]),
    }

    out["bins"] = {}
    for name, lo, hi in BIN_SPECS:
        gt = totals[f"gt_{name}_n"]
        hit = totals[f"sparse_{name}_hit_n"]
        macro_recalls = [r[f"recall_{name}"] for r in ok if r.get(f"recall_{name}") is not None]
        out["bins"][name] = {
            "range_A": [lo, None if math.isinf(hi) else hi],
            "gt_mean_per_complex": means[f"gt_{name}_n"],
            "sparse_hit_mean_per_complex": means[f"sparse_{name}_hit_n"],
            "recall_micro": safe_div(hit, gt),
            "recall_macro": None if not macro_recalls else float(statistics.fmean(macro_recalls)),
            "sparse_share_micro": safe_div(hit, totals["sparse_selected_mapped_res_n"]),
        }

    out["provenance"] = {}
    for source in ("atomwise_only", "route_only", "both"):
        den = totals.get(f"{source}_mapped_res_n", 0.0)
        out["provenance"][source] = {
            "res_mean_per_complex": means.get(f"{source}_res_n", 0.0),
            "lt8_mean_per_complex": means.get(f"{source}_lt8_n", 0.0),
            "ge8_mean_per_complex": means.get(f"{source}_ge8_n", 0.0),
            "ge8_frac_micro": safe_div(totals.get(f"{source}_ge8_n", 0.0), den),
        }

    for key in ("gt_union_lt8_n", "sparse_selected_res_n", "sparse_false_ge8_n"):
        vals = [float(r[key]) for r in ok]
        out[f"distribution_{key}"] = {
            "mean": float(statistics.fmean(vals)),
            "p10": q(vals, 0.10),
            "p25": q(vals, 0.25),
            "median": q(vals, 0.50),
            "p75": q(vals, 0.75),
            "p90": q(vals, 0.90),
        }
    return out


def write_summary_csv(summary: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bin", "GT_mean", "Sparse_hit_mean", "Recall_micro", "Recall_macro", "Sparse_share_micro"])
        for name, _, _ in BIN_SPECS:
            x = summary.get("bins", {}).get(name, {})
            w.writerow([
                name,
                x.get("gt_mean_per_complex"),
                x.get("sparse_hit_mean_per_complex"),
                x.get("recall_micro"),
                x.get("recall_macro"),
                x.get("sparse_share_micro"),
            ])
        x = summary.get("workspace_8A", {})
        w.writerow([])
        w.writerow(["8A_WORKSPACE", "GT<8_mean", "Sparse_size_mean", "Sparse<8_hit_mean", "Recall<8_micro", "Precision<8_micro", "False>=8_frac_micro"])
        w.writerow([
            "ALL",
            x.get("gt_lt8_mean"),
            x.get("sparse_size_mean"),
            x.get("sparse_lt8_hit_mean"),
            x.get("recall_lt8_micro"),
            x.get("precision_lt8_micro"),
            x.get("false_ge8_frac_micro"),
        ])


def main() -> int:
    args = parse_args()
    outdir = Path(args.output_dir).expanduser().resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError(f"OUTPUT_DIR_NOT_EMPTY:{outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUESTED_BUT_UNAVAILABLE")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint, state = checkpoint_static_state(checkpoint_path)
    arch = checkpoint_architecture(checkpoint)
    if arch != V6_ARCHITECTURE_ID:
        raise RuntimeError(f"ARCHITECTURE_MISMATCH:{arch}")
    cfg = checkpoint_cfg_ns(checkpoint)

    # The lightweight checkpoint schema used by some V6B runs does not persist
    # static_ligand_seed_source/static_ligand_seed_sidecar_name even though the
    # actual training runtime records them in the run-directory args.json.
    # Do not silently interpret a missing checkpoint key as legacy graph seed.
    raw_ckpt_cfg = checkpoint.get("cfg", {})
    raw_ckpt_cfg = raw_ckpt_cfg if isinstance(raw_ckpt_cfg, dict) else {}
    stored_seed_source = raw_ckpt_cfg.get("static_ligand_seed_source")
    stored_seed_sidecar = raw_ckpt_cfg.get("static_ligand_seed_sidecar_name")

    if stored_seed_source is None:
        run_args_path = checkpoint_path.parent / "args.json"
        if not run_args_path.is_file():
            raise RuntimeError(
                "STATIC_SEED_SOURCE_MISSING_FROM_CHECKPOINT_AND_RUN_ARGS; "
                f"checkpoint={checkpoint_path} expected_run_args={run_args_path}"
            )
        try:
            run_args = json.loads(run_args_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"FAILED_TO_READ_RUN_ARGS:{run_args_path}:{exc}") from exc
        if not isinstance(run_args, dict):
            raise RuntimeError(f"RUN_ARGS_NOT_DICT:{run_args_path}")
        seed_source = str(run_args.get("static_ligand_seed_source", "") or "").strip()
        seed_sidecar = str(
            run_args.get("static_ligand_seed_sidecar_name", "ligand_rdkit_min_energy_sidecar.pt")
            or "ligand_rdkit_min_energy_sidecar.pt"
        ).strip()
        print(
            "[STATIC_SEED_RESOLVE] checkpoint_cfg_missing=1 "
            f"source=run_args path={run_args_path} "
            f"seed_source={seed_source} seed_sidecar={seed_sidecar}",
            flush=True,
        )
    else:
        seed_source = str(stored_seed_source or "").strip()
        seed_sidecar = str(
            stored_seed_sidecar or "ligand_rdkit_min_energy_sidecar.pt"
        ).strip()
        print(
            "[STATIC_SEED_RESOLVE] checkpoint_cfg_missing=0 "
            f"source=checkpoint_cfg seed_source={seed_source} "
            f"seed_sidecar={seed_sidecar}",
            flush=True,
        )

    if seed_source != "rdkit_min_energy_sidecar":
        raise RuntimeError(
            "THIS_AUDIT_EXPECTS_CURRENT_CLEAN_STATIC_SEED; "
            f"resolved static_ligand_seed_source={seed_source!r}"
        )

    # Make build_static_trunk_forward_inputs use the exact resolved training
    # input contract instead of checkpoint-schema defaults.
    cfg.static_ligand_seed_source = seed_source
    cfg.static_ligand_seed_sidecar_name = seed_sidecar
    cfg.static_require_min_energy_seed = True

    roots = [str(Path(x).expanduser().resolve()) for x in args.cache_root]
    manifest = Path(args.manifest).expanduser().resolve()
    if not manifest.exists():
        if not bool(args.create_manifest_if_missing):
            raise FileNotFoundError(manifest)
        build_fixed_manifest(
            roots,
            manifest,
            total=int(args.manifest_size),
            strategy=str(args.manifest_strategy),
            excluded_ids=load_excluded_ids(args.exclude_id_file),
        )
    rows = load_manifest(manifest)
    validate_manifest(
        rows,
        roots,
        expected_size=int(args.manifest_size),
        expected_strategy=str(args.manifest_strategy),
    )

    item_iter = manifest_items_with_clean_seed(rows, seed_sidecar)
    first_item = next(item_iter)
    item_iter.close()
    del item_iter
    first_batch = prepare_batch(first_item, device)
    model = static_trunk_from_checkpoint_cfg(checkpoint).to(device).eval()
    # Materialize lazy modules with the exact clean-seed forward contract, then load.
    with torch.no_grad(), autocast_context(device):
        model(**static_kwargs(first_batch, device, cfg))
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "STATIC_STATE_MISMATCH "
            f"missing={list(incompatible.missing_keys)[:20]} "
            f"unexpected={list(incompatible.unexpected_keys)[:20]}"
        )
    model.eval()

    # Re-create iterator so first complex is included.
    items = manifest_items_with_clean_seed(rows, seed_sidecar)
    per_path = outdir / "sparse_8A_per_complex.jsonl"
    results: list[dict[str, Any]] = []
    with per_path.open("w", encoding="utf-8") as fh, torch.no_grad():
        for idx, item in enumerate(items, start=1):
            batch = prepare_batch(item, device)
            with autocast_context(device):
                output = model(**static_kwargs(batch, device, cfg))
            stats = analyze_one(output, batch, checkpoint)
            row = {
                "complex_id": str(item.complex_id),
                "cache_root": str(item.meta.get("source_cache_root", "")),
                **stats,
            }
            results.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if args.progress_every > 0 and idx % args.progress_every == 0:
                print(f"[SPARSE_8A_AUDIT] {idx}/{len(rows)}", flush=True)

    summary = summarize(results)
    summary["checkpoint"] = str(checkpoint_path)
    summary["checkpoint_epoch"] = int(checkpoint.get("epoch", -1))
    summary["checkpoint_optimizer_step"] = int(checkpoint.get("optimizer_step", -1))
    summary["checkpoint_static_arch_update_step"] = int(checkpoint.get("static_arch_update_step", -1))
    summary["manifest"] = str(manifest)
    summary["manifest_size"] = len(rows)
    summary["distance_semantics"] = {
        "d_union": "min(CA-like representative dmin, mapped residue-heavy-atom dmin)",
        "useful_workspace": "d_union < 8 A",
        "false_for_sparse": "d_union >= 8 A on authoritative heavy-mapped residues",
        "bins_A": ["<4.5", "4.5-6", "6-7", "7-8", "8-9", "9-10", ">=10"],
    }
    (outdir / "sparse_8A_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_summary_csv(summary, outdir / "sparse_8A_summary.csv")

    print("\n===== 8A WORKSPACE =====")
    print(json.dumps(summary.get("workspace_8A", {}), indent=2, ensure_ascii=False))
    print("\n===== BINS =====")
    for name, _, _ in BIN_SPECS:
        print(name, json.dumps(summary.get("bins", {}).get(name, {}), ensure_ascii=False))
    print("\n===== PROVENANCE =====")
    print(json.dumps(summary.get("provenance", {}), indent=2, ensure_ascii=False))
    print(f"\nOUTPUT_DIR={outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
