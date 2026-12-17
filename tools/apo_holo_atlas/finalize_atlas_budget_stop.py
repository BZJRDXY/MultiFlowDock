"""Close an already stopped Atlas phase using existing metadata and read examples.

No native extraction, coordinate audit, source download, retry, or dispatch.
The original immutable releases, scientific labels and runtime receipts stay
unchanged. Outputs are delivery indexes and a cumulative closeout receipt.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def emit(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def matching_processes(work):
    import psutil
    found = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        cmd = proc.info["cmdline"] or []
        if any(str(work) in x for x in cmd) and any(
            x.endswith(("run_new_atlas_processing_pipeline.py", "process_new_atlas_microbatch.py")) for x in cmd
        ):
            found.append(dict(pid=proc.pid, command=cmd))
    return found


def lock_snapshot(paths):
    lines = Path("/proc/locks").read_text().splitlines()
    result = []
    for path in paths:
        stat = path.stat()
        key = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
        result.append(dict(path=str(path), kernel_key=key,
                           owners=[line for line in lines if key in line.split()]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, work, output = args.root.resolve(), args.work.resolve(), args.output.resolve()
    if work != root / "work/atlas_new_processing_20261024_135235" or output.parent != work:
        raise ValueError("Closeout must remain in the designated existing dataset task")
    os.sched_setaffinity(0, {232})
    resource.setrlimit(resource.RLIMIT_CPU, (1200, 1200))
    resource.setrlimit(resource.RLIMIT_AS, (6 * 2**30, 6 * 2**30))
    started = time.monotonic()
    cpu = time.process_time()
    progress = read(work / "processing_progress.json")
    stop = read(work / "budget_boundary_drain_signal_430480_result.json")
    interrupted = read(work / "pipeline_failure_430480.json")
    base_charge = max(progress["cpu_seconds_with_reserve"], interrupted["cpu_seconds_with_reserve"])
    assert progress["cpu_budget_seconds"] == 115200 and 115200 - base_charge > 1230
    assert stop["signal_sent"] and stop["controller_exited"] and stop["live_child_pids"] == []
    assert interrupted["error"] == "KeyboardInterrupt:" and not matching_processes(work)
    shared = Path("/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock")
    private = [root / "work/atlas_new_processing.lock", work / "pipeline.lock", work / "publish.lock"]
    before = lock_snapshot(private + [shared])
    assert all(not row["owners"] for row in before[:3])
    assert all(not any(" 430480 " in line for line in row["owners"]) for row in before)
    output.mkdir(exist_ok=False)
    with ExitStack() as stack:
        leases = []
        for path, mode in [(shared, fcntl.LOCK_SH)] + [(p, fcntl.LOCK_EX) for p in private]:
            handle = stack.enter_context(path.open("a+b"))
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
            leases.append(handle)
        assert not matching_processes(work)
        finalize(root, work, output, progress, stop, base_charge)
    after = lock_snapshot(private + [shared])
    assert all(not row["owners"] for row in after[:3])
    assert all(not any(f" {os.getpid()} " in line or " 430480 " in line for line in row["owners"]) for row in after)
    assert not matching_processes(work)
    measured = time.process_time() - cpu
    # Explicit conservative charge for last receipt writes/packaging and small
    # handoff checks; retained inside the original budget, not a new allowance.
    tail_reserve = 30
    charged = base_charge + measured + tail_reserve
    assert charged <= 115200
    report = read(output / "verification.json")
    report.update(state="BUDGET_STOPPED_AWAITING_AUTHORIZATION", checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  original_budget_cpu_seconds=115200, prior_cumulative_charge_seconds=base_charge,
                  measured_finalization_cpu_seconds=measured, closeout_tail_reserve_seconds=tail_reserve,
                  cumulative_charge_with_closeout_seconds=charged, remaining_unspent_seconds=115200-charged,
                  active_wall_seconds=progress["active_wall_seconds"], measured_finalization_wall_seconds=time.monotonic()-started,
                  preparation_reserve_already_in_original_charge_seconds=1800,
                  cost_scope="Cumulative charge includes prior qualifications/failures/restarts/preparation reserves. Add this measured metadata closeout and explicit30s tail reserve once; no reset or claim of nanosecond-complete monetary billing.",
                  locks_before=before, locks_after=after, original_controller_present=False,
                  same_work_controller_or_worker_processes=[], finalizer_pid=os.getpid(), finalizer_exits_after_receipt=True,
                  new_native_runs=0, source_retries=0, scientific_classification_changes=0,
                  old_114344_resumed=False, automatic_resume_authorized=False)
    write(output / "budget_stop_final_receipt.json", report)
    print(json.dumps({k: report[k] for k in ["state", "partitions", "raw_readiness_by_disposition", "strict_new_cohort", "cumulative_charge_with_closeout_seconds", "remaining_unspent_seconds"]}, ensure_ascii=False))


def finalize(root, work, output, progress, stop, base_charge):
    import pyarrow.parquet as pq
    import gemmi
    from read_atlas_dataset_record import resolve

    head = Path(progress["release"])
    expected_parent = root / "releases/glua2_competition_20261021_2045"
    chain = []
    visited = set()
    current = head
    while (current / "source_index.jsonl").is_file():
        assert current not in visited
        visited.add(current)
        assert read(current / "release_complete.json")["state"] == "COMPLETE"
        chain.append(current)
        current = Path(read(current / "processing_view.json")["parent_release"])
    assert current == expected_parent and len(chain) == 5757
    processed = {}
    statuses = Counter()
    audit_counts = Counter()
    assets_checked = {}
    release_index = []
    with gzip.open(output / "published_records.jsonl.gz", "xt", encoding="utf-8") as out, gzip.open(output / "native_audit_records.jsonl.gz", "xt", encoding="utf-8") as au:
        for release in reversed(chain):
            commit = read(release / "release_complete.json")
            source = [json.loads(line) for line in (release / "source_index.jsonl").open()]
            first = source[0]
            assessment = {x["candidate_id"]: x for x in read(root / first["assessment_ref"])["records"]}
            native = read(root / first["native_audit_ref"])
            audits = {x["candidate_id"]: x for x in native["records"]}
            assert len(source) == commit["source_requests"] and {x["candidate_id"] for x in source} == set(assessment) == set(audits)
            local = Counter()
            for row in source:
                cid = row["candidate_id"]
                assert cid not in processed
                status = row["collection_status"]
                assert assessment[cid]["collection_status"] == status
                if status == "可收录":
                    assert audits[cid]["coordinate_status"] == assessment[cid]["coordinate_status"] == "PASS"
                    assert row["relation_support"] == "SUPPORTED" and row["site_occupancy_status"] in ("SITE_APO_SUPPORTED", "SITE_APO_WITH_ENVIRONMENT")
                    for name in ("apo_protein.cif", "holo_protein.cif", "ligand_observed.cif", "residue_mapping.tsv"):
                        asset = row["coordinate_assets"][name]
                        path = root / asset["path"]
                        if asset["path"] not in assets_checked:
                            assert path.stat().st_size == asset["bytes"] > 0
                            assets_checked[asset["path"]] = asset["bytes"]
                processed[cid] = status
                statuses[status] += 1
                local[status] += 1
                audit_counts[audits[cid]["coordinate_status"]] += 1
                emit(out, dict(row, release=str(release)))
                emit(au, dict(audits[cid], native_audit_ref=first["native_audit_ref"], assessment_ref=first["assessment_ref"]))
            assert local == Counter(commit["collection_counts"])
            release_index.append(dict(release=str(release), parent=commit["parent_release"], count=len(source), counts=dict(local), coordinate_audit=first["native_audit_ref"], processing_receipt=commit.get("processing_receipt")))
    assert len(processed) == progress["processed"] == 46064 and statuses == Counter(progress["scientific_counts"])
    latest_failure = {}
    events = [json.loads(line) for line in (work / "processing_events.jsonl").open()]
    for event in events:
        if event["state"] != "COMPLETE":
            for cid in event["candidate_ids"]:
                latest_failure[cid] = event
    failed = set(latest_failure) - set(processed)
    assert len(failed) == progress["technical_failed_requests"] == 408
    causes = Counter()
    failure_rows = {}
    for cid in failed:
        event = latest_failure[cid]
        folder = Path(event["receipt"]).parent
        native = read(event["receipt"]) if Path(event["receipt"]).exists() else event
        stage = next((read(folder / ("native."+s+".worker_receipt.json")) for s in ("extract", "audit", "review") if (folder / ("native."+s+".worker_receipt.json")).exists() and read(folder / ("native."+s+".worker_receipt.json"))["state"] != "COMPLETE"), None)
        cause = (stage or native).get("error", "UNKNOWN_TECHNICAL_FAILURE")
        causes[cause] += 1
        failure_rows[cid] = dict(candidate_id=cid, disposition="TECHNICAL_NA", cause=cause, latest_event=event, native_receipt=event["receipt"], stage_receipt=stage)
    revisions = {r["entry_pdb_id"]: r for r in pq.read_table(root / "sources/PLINDER/2026-09/index/entry_sources.parquet").to_pylist()}
    execution = read(work / "pipeline_execution_resume_430480.json")
    selections = [Path(x) for x in execution["source_selections"]]
    assert len(selections) == 106
    cache = {}
    def dependency(record, role):
        revision = record.get(role+"_revision") or revisions.get(record[role+"_entry"])
        if not revision or revision["source_mmcif_major_revision"] is None or revision["source_mmcif_minor_revision"] is None:
            return dict(role=role, state="MISSING_DECLARATION", entry=record[role+"_entry"])
        entry = record[role+"_entry"]
        tag = entry+"_v"+str(revision["source_mmcif_major_revision"])+"-"+str(revision["source_mmcif_minor_revision"])
        relative = "structures/raw_mmcif/"+tag+".cif.gz"
        if relative not in cache:
            path = root / relative
            receipt = path.with_name(path.name+".source.json")
            state = "MISSING_FILE"
            if path.is_file() and receipt.is_file():
                proof = read(receipt)
                extended = entry if entry.startswith("pdb_") else "pdb_"+entry.zfill(8)
                url = "https://files-versioned.rcsb.org/pdb_versioned/data/entries/"+extended[-3:-1]+"/"+extended+"/"+extended+"_xyz_v"+str(revision["source_mmcif_major_revision"])+"-"+str(revision["source_mmcif_minor_revision"])+".cif.gz"
                assert proof["url"] == url and proof["bytes"] == path.stat().st_size
                state = "READY"
            cache[relative] = state
        return dict(role=role, state=cache[relative], path=relative)
    cohort = set()
    partitions = Counter()
    by_source = {}
    readiness = {}
    cursors = {}
    with gzip.open(output / "cohort_partition.jsonl.gz", "xt", encoding="utf-8") as full, gzip.open(output / "remaining_manifest.jsonl.gz", "xt", encoding="utf-8") as left, gzip.open(output / "technical_na_manifest.jsonl.gz", "xt", encoding="utf-8") as tech:
        for selection_path in selections:
            selection = read(selection_path)
            for index, record in enumerate(selection["records"]):
                cid = record["candidate_id"]
                assert cid not in cohort
                cohort.add(cid)
                deps = [dependency(record, role) for role in ("holo", "apo")]
                ready = "MISSING_DECLARATION" if any(x["state"] == "MISSING_DECLARATION" for x in deps) else ("MISSING_FILE" if any(x["state"] != "READY" for x in deps) else "READY")
                status = processed.get(cid) or ("TECHNICAL_NA" if cid in failed else "UNPROCESSED")
                partition = status if status != "UNPROCESSED" else "UNPROCESSED_"+ready
                item = dict(candidate_id=cid, source=record["source"], disposition=partition, raw_readiness=ready, selection=str(selection_path), record_index_zero_based=index, source_reference=record.get("download_source_reference"), dependencies=deps)
                emit(full, item)
                if status == "UNPROCESSED":
                    emit(left, item)
                    cursors.setdefault("first_remaining_by_source", {}).setdefault(record["source"], item)
                elif status == "TECHNICAL_NA":
                    emit(tech, dict(item, technical_evidence=failure_rows[cid]))
                else:
                    cursors.setdefault("last_processed_position_by_source_not_contiguous_cursor", {})[record["source"]] = item
                    assert ready == "READY"
                partitions[partition] += 1
                by_source.setdefault(record["source"], Counter())[partition] += 1
                readiness.setdefault(status, Counter())[ready] += 1
    assert len(cohort) == 424000 and set(processed).isdisjoint(failed) and set(processed) | failed <= cohort
    assert sum(v for k,v in partitions.items() if k.startswith("UNPROCESSED_")) == 377528
    pair_ids = set()
    fingerprints = set()
    targets = set()
    with (work / "canonical_pair_definitions_v2.jsonl").open("rb") as inp, gzip.open(output / "canonical_pair_index.jsonl.gz", "xt", encoding="utf-8") as out:
        while True:
            offset = inp.tell()
            line = inp.readline()
            if not line:
                break
            row = json.loads(line)
            assert row["pair_id"] not in pair_ids
            pair_ids.add(row["pair_id"])
            identity = row["identity"]
            canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
            fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
            # Distinct digests prove distinct exact serializations; equal digests
            # fail this closeout instead of silently merging any scientific IDs.
            assert fingerprint not in fingerprints
            fingerprints.add(fingerprint)
            target = {k:v for k,v in identity.items() if k in ("holo_version_asset", "holo_assembly", "complete_target_instances", "selected_holo_receptor_instances", "ligand_ccd", "holo_altloc", "ligand_altloc")}
            targets.add(json.dumps(target, sort_keys=True, separators=(",", ":")))
            emit(out, dict(pair_id=row["pair_id"], exact_identity_sha256=fingerprint, definition_file=str(work / "canonical_pair_definitions_v2.jsonl"), byte_offset=offset, line_bytes=len(line)))
    members = set()
    with gzip.open(output / "canonical_pair_members.jsonl.gz", "xt", encoding="utf-8") as out:
        for line in (work / "canonical_pair_members_v2.jsonl").open():
            row = json.loads(line)
            cid = row["source"]["candidate_id"]
            assert cid not in members and row["pair_id"] in pair_ids and processed[cid] == "可收录"
            members.add(cid)
            emit(out,row)
    assert members == {cid for cid,status in processed.items() if status == "可收录"}
    assert len(pair_ids) == progress["strict_new_cohort_pair_groups"] == 33745
    assert len(targets) == progress["strict_new_cohort_holo_target_groups"] == 4162
    sys.path.insert(0, str(root / "work/backlog_engineering_20261021_1115/recipe_resume_20261023"))
    with (expected_parent / "asset_relation_index.csv").open(encoding="utf-8-sig", newline="") as f:
        old = next(row for row in csv.DictReader(f) if row["collection_status"] == "可收录")
    examples = []
    latest_id = next(json.loads(line)["candidate_id"] for line in (head / "source_index.jsonl").open())
    earliest_id = next(json.loads(line)["candidate_id"] for line in (chain[-1] / "source_index.jsonl").open())
    for label,cid in [("latest_new", latest_id), ("earliest_new", earliest_id), ("legacy_parent", old["candidate_id"])]:
        row = resolve(root, head, cid)
        assets = row.get("coordinate_assets") or row["observed_assets"]
        atom_counts = {}
        for role in ("apo_protein.cif", "holo_protein.cif", "ligand_observed.cif"):
            value = assets[role]
            path = root / (value["path"] if isinstance(value,dict) else value)
            atom_counts[role] = len(gemmi.cif.read(str(path)).sole_block().find_values("_atom_site.id"))
            assert atom_counts[role] > 0
        examples.append(dict(label=label, candidate_id=cid, collection_status=row["collection_status"], atoms=atom_counts, resolved_record=row))
    write(output / "read_examples.json", dict(verification="PASS", examples=examples, scope="Three actual CIF reads through final head and parent chain; no new coordinate/native audit or whole-library rehash"))
    write(output / "release_chain_index.json", dict(final_release=str(head), legacy_parent=str(expected_parent), new_delta_count=len(chain), releases=release_index))
    write(output / "resume_boundary.json", dict(automatic_resume_authorized=False, frozen_source_requests=424000, source_selections=[str(x) for x in selections], stopped_after_release=str(head), ledgers=["cohort_partition.jsonl.gz", "remaining_manifest.jsonl.gz", "technical_na_manifest.jsonl.gz", "published_records.jsonl.gz"], cursors=cursors, note="Membership ledgers are the processing checkpoint. Missing-file holes mean a maximum source position is not a contiguous completed cursor. No restart or retry is authorized."))
    last_time = datetime.datetime.fromisoformat(progress["updated_at"])
    recent_jobs = {}
    recent_ids = set()
    for event in events:
        if datetime.datetime.fromisoformat(event["completed_at"]) >= last_time - datetime.timedelta(hours=1):
            recent_ids.update(event["candidate_ids"])
            if Path(event["receipt"]).exists():
                recent_jobs[event["receipt"]] = read(event["receipt"])["cpu_seconds"]
    recent_cpu = sum(recent_jobs.values())
    write(output / "verification.json", dict(verification="PASS", final_release=str(head), legacy_parent_preserved=str(expected_parent), partitions=dict(partitions), partitions_by_source={k:dict(v) for k,v in by_source.items()}, raw_readiness_by_disposition={k:dict(v) for k,v in readiness.items()}, unique_version_dependencies=len(cache), accepted_asset_paths_stat_checked=len(assets_checked), scientific_counts=dict(statuses), current_technical_na=408, technical_causes=dict(causes), inherited_native_audit_counts=dict(audit_counts), current_native_audit_records=46064, strict_new_cohort=dict(pair_groups=len(pair_ids), holo_target_groups=len(targets), accepted_source_members=len(members), scope="Only the frozen new cohort; exact complete identities, not globally independent samples or parent-wide cross-source merge"), costs_for_conditional_scenarios=dict(charged_prefix_cpu_seconds_per_processed_request=base_charge/len(processed), latest60min_native_cpu_seconds=recent_cpu, latest60min_unique_request_ids=len(recent_ids), latest60min_native_cpu_seconds_per_request=recent_cpu/len(recent_ids) if recent_ids else None, caution="Measured distributions only, not a guaranteed minimum. Old274–433CPUh forecast was conditional on its then-current distribution. A finite CPU budget cannot guarantee source availability or scientific UNKNOWN resolution."), final_stop=stop, stop_reason="Original budget closeout; coordinated SIGINT is not a new scientific/native failure", scope="Only metadata/index reconciliation, existing audit reuse and three read examples. All original files/versions/failures/releases retained."))


if __name__ == "__main__":
    main()
