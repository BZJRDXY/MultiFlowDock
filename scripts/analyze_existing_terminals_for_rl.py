"""CPU-only census and coordinate analysis of existing terminal banks.

No model forward, rollout, training, physical optimization or original-file write.
Official physical evaluation is reused, not synthesized from coordinate proxies.
"""
import argparse
import collections
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def describe(values):
    import numpy as np
    a = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if not len(a):
        return {"n": 0}
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p25=float(np.quantile(a, .25)), p75=float(np.quantile(a, .75)),
                p90=float(np.quantile(a, .9)))


def inventory(base):
    evaluation = base / "evaluations"
    tasks, seen, duplicates, failures = [], set(), [], []
    def add(bank, checkpoint, protocol, row, path, candidate, seed=None):
        path = Path(path)
        key = str(path.resolve())
        if key in seen:
            duplicates.append(dict(bank=bank, path=str(path), canonical_path=key))
            return
        seen.add(key)
        tasks.append(dict(bank=bank, checkpoint=str(checkpoint), protocol=protocol,
                          uid=row["sample_uid"], id=row["raw_sample_id"], row=row,
                          path=str(path), candidate=int(candidate), seed=seed,
                          exists=path.is_file(), bytes=path.stat().st_size if path.is_file() else None))

    population = read(base / "scorer_real_fit136_20261014_1945/fit_population.json")
    for bank in population["rows"]:
        for path in bank["candidate_paths"]:
            if path is None:
                continue  # Original failed attempt remains in failures, not a terminal.
            add("fixed136", bank["generator"], "known_site8_original_BF16", bank["row"], path,
                int(Path(path).stem.split("_")[-1]))
        failures.extend(dict(bank="fixed136", uid=bank["uid"], failure=f) for f in bank["failures"])

    continuous = evaluation / "dynamic_continuous_gpu3_20261015"
    for folder in sorted((continuous / "candidates").glob("sample_*")):
        if not (folder / "input_reference.json").exists():
            continue
        row = read(folder / "input_reference.json")["row"]
        for done in sorted(folder.glob("candidate_*.done.json")):
            receipt = read(done)
            checkpoint = receipt.get("checkpoint", {}).get("global_step")
            if checkpoint is None and (folder / "checkpoint_assignment.json").exists():
                checkpoint = read(folder / "checkpoint_assignment.json").get("global_step")
            add("continuous", checkpoint, "known_site8_original_BF16", row,
                folder / done.name.replace(".done.json", ".pt"), receipt["candidate"], receipt["seed"])
    for line in (continuous / "pending_recovery.jsonl").read_text().splitlines():
        if line.strip():
            failures.append(dict(bank="continuous", failure=json.loads(line)))

    representative = evaluation / "rl_representative40_20seed_50800_20261016"
    selected = read(representative / "selected40.json")["rows"]
    selected_by_uid = {a["row"]["sample_uid"]: a for a in selected}
    for item in read(representative / "final_inventory_800.json"):
        add("representative40", 50800, "known_site8_original_BF16", selected_by_uid[item["uid"]]["row"],
            item["path"], item["candidate"], item["seed"])
    return tasks, duplicates, failures, selected_by_uid


def context(row, replay, aid_cache):
    import numpy as np
    import torch
    from rdkit.Chem import Descriptors
    from evaluate_dynamic_v2_fixed_subset import _load_bound_canonical_ligand
    from multiflowdock.data_v2.pose_quality import stable_core
    from multiflowdock.dynamic_v2.evaluation import ligand_automorphism_permutations
    from multiflowdock.models.terminal_complex_quality import chi_geometry
    from joint_methods_elements import heavy_mask
    directory = Path(row["directory"])
    if replay.exists():
        record = torch.load(replay, map_location="cpu", weights_only=True)
        x, meta = record["inputs"], record["meta"]
    else:
        x = {}
        for name in ["graph.pt", "protein_atom_input.pt", "protein_flex_topology_input.pt", "torsion_v2_topology.pt"]:
            x.update(torch.load(directory / "input" / name, map_location="cpu", weights_only=True))
        meta = read(directory / "artifact_manifest.json")
    if str(x.get("sample_uid", row["sample_uid"])) != row["sample_uid"]:
        raise ValueError("INPUT_UID_MISMATCH")
    root = row["root"]
    if root not in aid_cache:
        value = read(Path(root) / "root_manifest.json")["aidocking_root"]
        aid_cache[root] = value.replace("/home/dataset-local/data_local/wuzheyu/", "/data/fast2/users/wuzheyu/", 1)
    mol = _load_bound_canonical_ligand(SimpleNamespace(complex_id=row["raw_sample_id"], meta=meta, inputs=x), aid_cache[root])
    permutations, truncated = ligand_automorphism_permutations(mol)
    if truncated:
        raise ValueError("SYMMETRY_ENUMERATION_TRUNCATED")
    y = torch.load(directory / "target/target_graph.pt", map_location="cpu", weights_only=True)
    y.update(torch.load(directory / "target/protein_endpoint_target.pt", map_location="cpu", weights_only=True))
    p, l = y["target_prot_atom_pos_holo_aligned"].float(), y["target_lig_atom_pos_holo_apo"].float()
    valid = y["target_prot_atom_valid"].bool() & torch.isfinite(p).all(-1)
    if not torch.isfinite(l).all() or not y["target_lig_atom_valid"].bool().all():
        raise ValueError("REFERENCE_LIGAND_INCOMPLETE")
    heavy = torch.tensor(heavy_mask(x["prot_atom_element"]), dtype=torch.bool)
    # Task-only isotope-correct mask, never rewrite the PT.
    corrected_heavy = int((heavy != x["prot_atom_is_heavy"].bool()).sum())
    x = dict(x, prot_atom_is_heavy=heavy)
    core = stable_core(x, valid, allow_partial=True)
    ri = x["prot_atom_res_index"].long()
    pocket = sorted(set(ri[(torch.cdist(p, l).amin(-1) <= 5.) & valid & heavy].tolist()))
    lookup = {(int(ri[i]), n.strip()): i for i, n in enumerate(x["prot_atom_name"])}
    bb = [lookup.get((res, name), -1) for res in pocket for name in ["N", "CA", "C", "O"]]
    bb_complete = bool(bb) and min(bb) >= 0 and bool(valid[bb].all())
    quads, inp = x["prot_chi_quad"].long(), x["prot_chi_input_valid"].bool()
    cr = x["prot_chi_res_index"].long()
    req = inp & torch.tensor([int(res) in pocket for res in cr])
    target_angle, present = chi_geometry(p, quads, valid, inp)
    rings = mol.GetRingInfo().AtomRings()
    descriptors = dict(ligand_heavy_atoms=mol.GetNumHeavyAtoms(), molecular_weight_Da=Descriptors.MolWt(mol),
                       effective_torsions=int(x["torsion_v2_action_valid_mask"].sum()),
                       max_ring_size=max(map(len, rings), default=0), ring_count=len(rings),
                       formal_charge=sum(a.GetFormalCharge() for a in mol.GetAtoms()),
                       protein_residues=len(x["prot_res_resname"]),
                       heavy_mask_corrections=corrected_heavy)
    return dict(x=x, p=p, l=l, valid=valid, heavy=heavy, core=core, bb=bb,
                bb_complete=bb_complete, quads=quads, inp=inp, cr=cr, req=req,
                target_angle=target_angle, target_present=present,
                period=x["prot_chi_period_rad"].float(), permutations=torch.tensor(permutations),
                descriptors=descriptors)


def metrics(ctx, p, l, valid):
    import torch
    from multiflowdock.dynamic_v2.evaluation import _proper_kabsch
    from multiflowdock.models.terminal_complex_quality import chi_geometry
    p, l, valid = p.float(), l.float(), valid.bool()
    core, ref = ctx["core"], ctx["p"]
    if not valid[core].all() or not torch.isfinite(p[core]).all() or not torch.isfinite(l).all():
        raise ValueError("CANDIDATE_CORE_OR_LIGAND_INVALID")
    a, b = p[core], ref[core]
    if any(float(torch.linalg.svdvals(z-z.mean(0))[1]) < 1e-3 for z in [a, b]):
        raise ValueError("DEGENERATE_CORE")
    rot, _ = _proper_kabsch(a, b)
    pf, lf = (p-a.mean(0)) @ rot.T+b.mean(0), (l-a.mean(0)) @ rot.T+b.mean(0)
    rmsd = float((lf[None]-ctx["l"][ctx["permutations"]]).square().sum(-1).mean(-1).min().sqrt())
    bb = float((pf[ctx["bb"]]-ref[ctx["bb"]]).square().sum(-1).mean().sqrt()) if ctx["bb_complete"] and valid[ctx["bb"]].all() else None
    angle, present = chi_geometry(p, ctx["quads"], valid & torch.isfinite(p).all(-1), ctx["inp"])
    req, cr, period = ctx["req"], ctx["cr"], ctx["period"]
    errors = ((angle-ctx["target_angle"]+period/2) % period-period/2).abs()*180/math.pi
    chi = None
    if req.any() and present[req].all() and ctx["target_present"][req].all():
        values = [float(errors[req & (cr == res)].mean()) for res in cr[req].unique()]
        chi = sum(values)/len(values)
    return dict(pose_rmsd_A=rmsd, S2=rmsd < 2., BB_R5_A=bb, chi_R5_resmacro_deg=chi)


def summarize(rows):
    by = collections.defaultdict(list)
    for row in rows:
        by[(row["bank"], row["checkpoint"])].append(row)
    summary = []
    for (bank, checkpoint), data in sorted(by.items()):
        systems = collections.defaultdict(list)
        for row in data:
            systems[row["uid"]].append(row)
        measured = [r for r in data if r.get("status") == "MEASURED"]
        system_rows = []
        for uid, group in systems.items():
            ok = [r for r in group if r.get("status") == "MEASURED"]
            system_rows.append(dict(uid=uid, id=group[0]["id"], requested=len(group), measured=len(ok),
                S2=sum(r.get("S2", False) for r in group), any_S2=any(r.get("S2", False) for r in group),
                pose=describe([r.get("pose_rmsd_A") for r in ok]),
                BB_gain=describe([r.get("BB_gain_vs_apo_A") for r in ok]),
                chi_gain=describe([r.get("chi_gain_vs_apo_deg") for r in ok])))
        summary.append(dict(bank=bank, checkpoint=checkpoint, candidates=len(data), measured=len(measured),
            systems=len(systems), S2_candidates=sum(r.get("S2", False) for r in data),
            systems_any_S2=sum(r["any_S2"] for r in system_rows),
            system_equal_S2=sum(r["S2"]/r["requested"] for r in system_rows)/len(system_rows),
            pose=describe([r.get("pose_rmsd_A") for r in measured]),
            BB_gain_system_means=describe([r["BB_gain"].get("mean") for r in system_rows]),
            chi_gain_system_means=describe([r["chi_gain"].get("mean") for r in system_rows]),
            systems_detail=system_rows))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--wall-limit-seconds", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("EXPLICIT_CPU_ONLY_ENV_REQUIRED")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    import torch
    torch.set_num_threads(1)
    tasks, duplicates, failures, selected = inventory(args.base)
    input_rows = {t["uid"]: {k: v for k, v in t["row"].items() if not isinstance(v, (list, dict))} for t in tasks}
    write(out / "inventory.json", dict(tasks=[{k: v for k, v in t.items() if k != "row"} for t in tasks], input_rows=input_rows,
        duplicate_references=duplicates, failure_records=failures,
        population="Three primary recent raw banks; RL variants and historical/derivative banks separately inventoried, not pooled",
        snapshot_unix=time.time()))
    write(out / "progress.json", dict(status="ANALYZING", total=len(tasks), complete=0))
    print("INVENTORY", len(tasks), collections.Counter((t["bank"], t["checkpoint"]) for t in tasks), flush=True)
    grouped = collections.defaultdict(list)
    for item in tasks:
        grouped[item["bank"], item["uid"], str(Path(item["path"]).parent)].append(item)
    aid_cache, results, errors, parity = {}, [], [], []
    reference800 = {r["path"]: r for r in read(args.base / "evaluations/joint_methods64_20261017_0610/raw800_isotope_v2/rows.json")}
    for group_index, ((bank, uid, folder), items) in enumerate(grouped.items()):
        if time.monotonic()-start > args.wall_limit_seconds:
            break
        try:
            ctx = context(items[0]["row"], Path(folder) / "replay_input.pt", aid_cache)
            apo = metrics(ctx, ctx["x"]["prot_atom_pos_apo"], ctx["l"], torch.isfinite(ctx["x"]["prot_atom_pos_apo"]).all(-1))
            desc = ctx["descriptors"]
            for item in items:
                record = {k: v for k, v in item.items() if k != "row"}
                record.update(desc, metric_protocol="MFD-JointEval-v1_R5_le5_corefit_resmacro_taskHeavy", chemistry_labels=selected.get(uid, {}).get("chemistry", {}).get("labels", []))
                try:
                    pred = torch.load(item["path"], map_location="cpu", weights_only=True)
                    if pred["sample_uid"] != uid:
                        raise ValueError("TERMINAL_UID_MISMATCH")
                    record["seed"] = pred["seed"]
                    m = metrics(ctx, pred["final_prot_atom_pos"], pred["final_lig_atom_pos"], pred["final_prot_atom_valid"])
                    record.update(m, status="MEASURED", apo_BB_R5_A=apo["BB_R5_A"], apo_chi_R5_deg=apo["chi_R5_resmacro_deg"],
                        BB_gain_vs_apo_A=apo["BB_R5_A"]-m["BB_R5_A"] if apo["BB_R5_A"] is not None and m["BB_R5_A"] is not None else None,
                        chi_gain_vs_apo_deg=apo["chi_R5_resmacro_deg"]-m["chi_R5_resmacro_deg"] if apo["chi_R5_resmacro_deg"] is not None and m["chi_R5_resmacro_deg"] is not None else None)
                    if item["path"] in reference800:
                        prior = reference800[item["path"]]
                        deltas = dict(pose=abs(m["pose_rmsd_A"]-prior["ligand_rmsd_corefit_a"]))
                        if m["BB_R5_A"] is not None and prior.get("bb_R5_rmsd_a") is not None:
                            deltas["BB"] = abs(m["BB_R5_A"]-prior["bb_R5_rmsd_a"])
                        parity.append(dict(path=item["path"], delta=deltas))
                except Exception as exc:
                    record.update(status="NA", error=type(exc).__name__+":"+str(exc))
                results.append(record)
                if args.limit and len(results) >= args.limit:
                    break
        except Exception as exc:
            errors.append(dict(bank=bank, uid=uid, error=type(exc).__name__+":"+str(exc)))
            results.extend(dict(**{k: v for k, v in item.items() if k != "row"}, status="NA", error=errors[-1]["error"]) for item in items)
        if group_index % 10 == 0:
            write(out / "progress.json", dict(status="ANALYZING", total=len(tasks), complete=len(results), errors=len(errors), wall_seconds=time.monotonic()-start))
            print("PROGRESS", group_index, len(results), "errors", len(errors), flush=True)
        if args.limit and len(results) >= args.limit:
            break
    write(out / "candidate_metrics.json", results)
    write(out / "summary.json", summarize(results))
    write(out / "errors.json", errors)
    write(out / "parity_existing800.json", parity)
    status = "COMPLETE_COORDINATES" if len(results) == len(tasks) else "PARTIAL_COORDINATES"
    write(out / "progress.json", dict(status=status, total=len(tasks), complete=len(results), measured=sum(r.get("status") == "MEASURED" for r in results),
        errors=len(errors), wall_seconds=time.monotonic()-start, no_model_forward=True, no_new_physical_tools=True,
        scope="Raw coordinate census only, not complete physical/PLIF evaluation or causal checkpoint comparison"))
    print("FINISHED", status, len(results), "errors", len(errors), "seconds", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    main()
