"""Bounded metadata-only source workload and published exact-identity delivery.

Existing source rows and releases are immutable. This engineering phase never
downloads, parses full-source CIFs, runs native extraction or changes labels.
"""
import argparse
from collections import Counter, OrderedDict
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
import shutil
import sqlite3
import time
import zlib

import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from atlas_identity_components import Components, PROTOCOL, build_identity, canonical, signature, open_index


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    temp = Path(path).with_suffix(Path(path).suffix+".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


class Phase:
    def __init__(self, root, work):
        self.root, self.work = root, work
        self.start, self.cpu = time.monotonic(), time.process_time()
        # Conservatively includes preflight, failed qualification, preparation,
        # independent verification and final packaging. Never reset on failure.
        self.preflight_cpu = 600.
        self.output_bytes = 0
        self.initial_io = psutil.Process().io_counters()

    def check(self, state, **counts):
        used = self.preflight_cpu + time.process_time()-self.cpu
        if used > 28000 or time.monotonic()-self.start > 86000:
            raise RuntimeError("ENGINEERING_PHASE_BUDGET_BOUNDARY")
        mem = psutil.virtual_memory().available
        rss = psutil.Process().memory_info().rss
        if mem < 128*2**30 or rss > 64*2**30:
            raise MemoryError("AUTHORIZED_RESOURCE_BOUNDARY")
        if shutil.disk_usage(self.root).free < 200*2**30:
            raise RuntimeError("DISK_FREE_BOUNDARY")
        size = sum(x.stat().st_size for x in self.work.rglob("*") if x.is_file())
        if size > 64*2**30:
            raise RuntimeError("OUTPUT64GIB_BOUNDARY")
        io = psutil.Process().io_counters()
        result = dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid(), state=state,
                      cpu_seconds=used, cpu_budget_seconds=28800, original_phase_cpu_hours=30.898616734211117,
                      wall_seconds=time.monotonic()-self.start, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      output_bytes=size, read_bytes=io.read_bytes-self.initial_io.read_bytes, write_bytes=io.write_bytes-self.initial_io.write_bytes,
                      new_native_runs=0, source_downloads=0, **counts)
        write(self.work / "progress.json", result)
        return result


def raw_parts(root):
    return [("PLINDER", p) for p in sorted((root / "tables/plinder_candidates_20261012_r2").glob("part-*.parquet"))] + [("AHoJ-DB", p) for p in sorted((root / "tables/ahoj_v2c_upstream").glob("apo-*.parquet"))]


def declared(record, source, revisions):
    if source == "PLINDER":
        obj = json.loads(record["record_json"])
        obj.pop("candidate_id", None)
        namespace = "PLINDER_ASSEMBLY_INSTANCE_ASYM"
        holo, apo = obj["holo_entry"], obj["apo_entry"]
        hchain = obj.get("annotation", {}).get("ligand_protein_chains_asym_id")
        achain = obj.get("link", {}).get("source_chain_instance")
        target = obj.get("annotation", {}).get("ligand_instance_chains")
        candidate = record["candidate_id"]
        release = obj.get("source_release", "2026-09")
    else:
        raw = json.loads(record["raw_source_json"])
        pieces = record["query_key"].split("-", 3)
        holo, apo = pieces[0], raw.get("structure")
        namespace = "AHOJ_ASU_AUTHOR_CHAIN_GROUP"
        hchain, achain = raw.get("aln_q_chains"), raw.get("chains3")
        target = record["query_key"]
        candidate = "AHoJ::"+record["archive_member"]+"::"+str(record["row_number"])
        obj = dict(query_key=record["query_key"], complete_original_declaration=raw)
        release = "v2c"
    revs = []
    for role,entry in (("holo",holo),("apo",apo)):
        rev = obj.get(role+"_revision") if source == "PLINDER" else None
        rev = rev or revisions.get(entry)
        v = [rev.get("source_mmcif_major_revision"), rev.get("source_mmcif_minor_revision")] if rev else None
        revs.append(dict(entry=entry, revision=v if v and None not in v else None))
    request = dict(source=source, source_release=release, namespace=namespace, versions=revs, complete_declaration=obj)
    # These are source-declared dependencies ONLY, not interpreted geometrical
    # identities. Incomplete fields remain marked unresolved; all rows survive.
    hv = dict(namespace=namespace, release=release, version=revs[0], declared_chains=hchain, declared_target=target,
              assembly=obj.get("annotation",{}).get("system_biounit_id") if source == "PLINDER" else "ASU_DECLARATION_UNINTERPRETED")
    av = dict(namespace=namespace, release=release, version=revs[1], declared_chains=achain,
              assembly=obj.get("link",{}).get("source_biounit_id") if source == "PLINDER" else "ASU_DECLARATION_UNINTERPRETED")
    cm = dict(holo=hv, apo=av, scope="Declaration dependency only; geometry and per-relation science are not shared")
    return candidate, request, hv, av, cm, revs


def source_workload(phase):
    root, work = phase.root, phase.work
    dest = work / "source_workload"
    dest.mkdir()
    db = open_index(dest / "dependencies.sqlite")
    db.executescript("""
    CREATE TABLE declared_requests(signature BLOB PRIMARY KEY,source TEXT NOT NULL,payload BLOB NOT NULL,first_file TEXT,first_row INTEGER,calls INTEGER NOT NULL) WITHOUT ROWID;
    CREATE TABLE declared_tasks(kind TEXT,signature BLOB,calls INTEGER NOT NULL,first_file TEXT,first_row INTEGER,PRIMARY KEY(kind,signature)) WITHOUT ROWID;
    """)
    revisions = {r["entry_pdb_id"]: r for r in pq.read_table(root / "sources/PLINDER/2026-09/index/entry_sources.parquet").to_pylist()}
    expected = read(root / "tables/source_candidate_union_20261012/inventory.json")["source_counts"]
    counts = Counter()
    version_calls = Counter()
    unknown = Counter()
    parts = raw_parts(root)
    snapshots = []
    aliases = dest / "source_rows"
    aliases.mkdir()
    for part_number,(source,path) in enumerate(parts):
        stat = path.stat()
        relative = str(path.relative_to(root))
        snapshots.append(dict(path=relative, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, rows=pq.ParquetFile(path).metadata.num_rows))
        columns = ["candidate_id", "record_json"] if source == "PLINDER" else ["query_key", "archive_member", "row_number", "raw_source_json"]
        ordinal = 0
        writer = None
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=columns,use_threads=False):
            provenance = []
            tasks = []
            for row in batch.to_pylist():
                cid,request,hv,av,cm,versions = declared(row,source,revisions)
                payload = canonical(request).encode()
                key = hashlib.sha256(payload).digest()
                cursor = db.execute("INSERT OR IGNORE INTO declared_requests VALUES(?,?,?,?,?,1)", (key,source,zlib.compress(payload,1),relative,ordinal))
                if cursor.rowcount == 0:
                    old = db.execute("SELECT payload FROM declared_requests WHERE signature=?",(key,)).fetchone()
                    if zlib.decompress(old[0]) != payload:
                        raise RuntimeError("SOURCE_EXACT_REQUEST_DIGEST_COLLISION")
                    db.execute("UPDATE declared_requests SET calls=calls+1 WHERE signature=?",(key,))
                keys = []
                for kind,dep in [("holo_view",hv),("apo_view",av),("chain_mapping",cm)]:
                    sig = bytes.fromhex(signature(dep))
                    tasks.append((kind,sig,relative,ordinal))
                    keys.append(sig.hex())
                for version in versions:
                    if version["revision"] is None:
                        unknown[(source,version["entry"])] += 1
                    else:
                        version_calls[(version["entry"],*version["revision"])] += 1
                provenance.append(dict(source=source,source_candidate_id=cid,source_file=relative,source_row_zero_based=ordinal,
                                       exact_declared_request=key.hex(),holo_view_dependency=keys[0],apo_view_dependency=keys[1],chain_mapping_dependency=keys[2],
                                       equivalence_status="SOURCE_DECLARATION_ONLY_GEOMETRY_UNRESOLVED"))
                ordinal += 1
                counts[source] += 1
            db.executemany("INSERT INTO declared_tasks VALUES(?,?,1,?,?) ON CONFLICT(kind,signature) DO UPDATE SET calls=calls+1",tasks)
            db.commit()
            table = pa.Table.from_pylist(provenance)
            if writer is None:
                writer = pq.ParquetWriter(aliases / f"part-{part_number:05d}.parquet",table.schema,compression="zstd")
            writer.write_table(table)
        if writer is not None:
            writer.close()
        assert ordinal == snapshots[-1]["rows"] and (path.stat().st_size,path.stat().st_mtime_ns)==(stat.st_size,stat.st_mtime_ns)
        phase.check("SOURCE_DECLARATION_GROUPING",source_rows=sum(counts.values()),parts_complete=part_number+1,total_parts=len(parts))
    assert dict(counts) == expected and sum(counts.values()) == 16347611
    available = missing = 0
    with (dest / "version_assets.jsonl").open("x",encoding="utf-8") as out:
        for (entry,major,minor),calls in sorted(version_calls.items()):
            relative = f"structures/raw_mmcif/{entry}_v{major}-{minor}.cif.gz"
            path = root / relative
            receipt = path.with_name(path.name+".source.json")
            exists = path.is_file() and receipt.is_file()
            proof = read(receipt) if exists else None
            if exists:
                extended = entry if entry.startswith("pdb_") else "pdb_"+entry.zfill(8)
                url = f"https://files-versioned.rcsb.org/pdb_versioned/data/entries/{extended[-3:-1]}/{extended}/{extended}_xyz_v{major}-{minor}.cif.gz"
                if proof["bytes"] != path.stat().st_size or proof["url"] != url:
                    raise RuntimeError("EXISTING_VERSION_RECEIPT_MISMATCH")
                available += 1
            else:
                missing += 1
            out.write(canonical(dict(path=relative,entry=entry,revision=[major,minor],role_references=calls,state="AVAILABLE" if exists else "MISSING_FILE",receipt=str(receipt) if exists else None,bytes=proof["bytes"] if proof else None))+"\n")
    unique = dict(db.execute("SELECT source,count(*) FROM declared_requests GROUP BY source"))
    duplicate = {k:counts[k]-unique[k] for k in counts}
    tasks = dict(db.execute("SELECT kind,count(*) FROM declared_tasks GROUP BY kind"))
    assert db.execute("SELECT sum(calls) FROM declared_requests").fetchone()[0] == 16347611
    summary = dict(source_rows=dict(counts),total_source_rows=sum(counts.values()),exact_full_declaration_requests=unique,exact_duplicate_reference_rows=duplicate,
                   exact_versions=len(version_calls),available_version_files=available,missing_version_files=missing,
                   no_revision_entries=len({e for s,e in unknown}),no_revision_role_references=sum(unknown.values()),no_revision_by_source_entry=[dict(source=s,entry=e,role_refs=n) for (s,e),n in sorted(unknown.items())],
                   declared_dependency_groups=tasks,scientific_equivalence_unresolved_source_rows=16347611,
                   scope="Complete declaration equality inside same source/release/version/namespace only. Coarse view/mapping groups schedule reuse, never science substitution. Every original row/candidate/provenance remains addressable.",
                   source_snapshots=snapshots,source_input_passes=1,old_index_reused_as_baseline=str(root / "work/inventory_source_workload_20261014_1015/results/full_source_identity_keys.sorted.tsv"))
    db.close()
    write(dest / "completion.json",summary)
    phase.check("SOURCE_WORKLOAD_COMPLETE",source_rows=16347611,exact_declared_requests=sum(unique.values()))


def published_rows(root):
    parent = root / "releases/glua2_competition_20261021_2045"
    inventory = read(parent / "inventory.json")
    assert inventory["collection_counts"]["可收录"] == 179533
    # This is the current recursive-overlay resolver index, not concatenated
    # old releases. The remaining6094 missing legacy CSV rows are all unaccepted.
    with (parent / "asset_relation_index.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["collection_status"] == "可收录":
                yield dict(candidate_id=row["candidate_id"],source=row["source"],cohort="legacy",metadata_ref=row["metadata_ref"],audit_ref=row["audit_ref"],assessment_ref=row["assessment_ref"],release=str(parent))
    full = root / "work/atlas_new_processing_20261024_135235/final_delivery_20261025_0530/published_records.jsonl.gz"
    with gzip.open(full,"rt",encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["collection_status"] == "可收录":
                yield dict(candidate_id=row["candidate_id"],source=row["source"],cohort="new",metadata_ref=row["metadata_ref"],audit_ref=row["native_audit_ref"],assessment_ref=row["assessment_ref"],release=row["release"])


def accepted_global(phase):
    root, work = phase.root, phase.work
    dest = work / "accepted_global"
    dest.mkdir()
    db = open_index(dest / "global_identity.sqlite")
    components = Components(db)
    db.executescript("""
    CREATE TABLE canonical_relations(signature TEXT PRIMARY KEY,payload TEXT NOT NULL,first_candidate TEXT,member_count INTEGER NOT NULL) WITHOUT ROWID;
    CREATE TABLE members(candidate_id TEXT PRIMARY KEY,source TEXT,cohort TEXT,canonical_relation TEXT,state TEXT,gaps TEXT,metadata_ref TEXT,audit_ref TEXT,release TEXT) WITHOUT ROWID;
    """)
    audits = OrderedDict()
    counts = Counter()
    gaps = Counter()
    seen = set()
    with gzip.open(dest / "members.jsonl.gz","xt",encoding="utf-8") as out:
        for i,row in enumerate(published_rows(root),1):
            cid = row["candidate_id"]
            assert cid not in seen
            seen.add(cid)
            metadata = read(root / row["metadata_ref"])
            assert metadata["candidate_id"] == cid and metadata["source_record"]["source"] == row["source"]
            if row["audit_ref"] not in audits:
                audits[row["audit_ref"]] = {x["candidate_id"]:x for x in read(root / row["audit_ref"])["records"]}
                if len(audits)>8:
                    audits.popitem(last=False)
            audit = audits[row["audit_ref"]].get(cid)
            identity,missing = build_identity(metadata,(root / row["metadata_ref"]).parent,components,audit)
            if identity is None:
                key = None
                state = "UNRESOLVED_IDENTITY"
                gaps.update(missing)
            else:
                key = signature(identity)
                payload = canonical(identity)
                cursor = db.execute("INSERT OR IGNORE INTO canonical_relations VALUES(?,?,?,1)",(key,payload,cid))
                if cursor.rowcount == 0:
                    old = db.execute("SELECT payload FROM canonical_relations WHERE signature=?",(key,)).fetchone()[0]
                    if old != payload:
                        raise RuntimeError("EXACT_RELATION_DIGEST_COLLISION")
                    db.execute("UPDATE canonical_relations SET member_count=member_count+1 WHERE signature=?",(key,))
                state = "RESOLVED_EXACT_IDENTITY"
            db.execute("INSERT INTO members VALUES(?,?,?,?,?,?,?,?,?)",(cid,row["source"],row["cohort"],key,state,canonical(missing),row["metadata_ref"],row["audit_ref"],row["release"]))
            out.write(canonical(dict(row,canonical_relation=key,state=state,identity_gaps=missing))+"\n")
            counts[(row["cohort"],row["source"],state)] += 1
            if i%512 == 0:
                db.commit()
                phase.check("ACCEPTED_IDENTITY_GROUPING",accepted_members=i,total_accepted=213278)
    db.commit()
    assert len(seen) == 213278
    assert sum(n for (c,s,t),n in counts.items() if c=="legacy") == 179533
    assert sum(n for (c,s,t),n in counts.items() if c=="new") == 33745
    resolved = db.execute("SELECT count(*) FROM members WHERE state='RESOLVED_EXACT_IDENTITY'").fetchone()[0]
    groups = db.execute("SELECT count(*) FROM canonical_relations").fetchone()[0]
    source_groups = db.execute("SELECT count(*) FROM (SELECT canonical_relation,source FROM members WHERE canonical_relation IS NOT NULL GROUP BY canonical_relation,source)").fetchone()[0]
    cross_groups = db.execute("SELECT count(*) FROM (SELECT canonical_relation FROM members WHERE canonical_relation IS NOT NULL GROUP BY canonical_relation HAVING count(DISTINCT source)>1)").fetchone()[0]
    counts_by_component = dict(db.execute("SELECT kind,count(*) FROM components GROUP BY kind"))
    with gzip.open(dest / "canonical_relations.jsonl.gz","xt",encoding="utf-8") as out:
        for key,payload,first,count in db.execute("SELECT signature,payload,first_candidate,member_count FROM canonical_relations ORDER BY signature"):
            out.write(canonical(dict(canonical_relation=key,definition=json.loads(payload),representative_candidate=first,source_members=count))+"\n")
    summary = dict(protocol=PROTOCOL,accepted_members=213278,resolved_members=resolved,canonical_relations=groups,duplicate_references=resolved-groups,
                   unresolved_identity_members=213278-resolved,source_internal_duplicate_references=resolved-source_groups,
                   cross_source_duplicate_references=source_groups-groups,cross_source_groups=cross_groups,
                   exact_component_groups=counts_by_component,identity_gap_counts=dict(gaps),
                   counts=[dict(cohort=c,source=s,state=t,count=n) for (c,s,t),n in counts.items()],
                   scope="Conservative complete observed-identity equality only. ASU/assembly/operator naming equivalence is not inferred; unresolved and broader equivalence gaps remain. Canonical relation groups are not statistical independent samples or PT eligibility.")
    assert db.execute("SELECT sum(member_count) FROM canonical_relations").fetchone()[0] == resolved
    db.close()
    write(dest / "completion.json",summary)
    phase.check("ACCEPTED_GLOBAL_COMPLETE",accepted_members=213278,canonical_relations=groups,unresolved_identity_members=213278-resolved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--only",choices=("source","accepted","both"),default="both")
    args = parser.parse_args()
    root,work = args.root.resolve(),args.work.resolve()
    if work.parent != root / "work" or not work.name.startswith("atlas_global_identity_"):
        raise ValueError("Use the authorized task-specific durable Atlas workspace")
    os.sched_setaffinity(0,{232})
    resource.setrlimit(resource.RLIMIT_CPU,(28000,28000))
    resource.setrlimit(resource.RLIMIT_AS,(16*2**30,16*2**30))
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    phase = Phase(root,work)
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(root/'work/atlas_global_identity.lock',fcntl.LOCK_EX),(root/'work/atlas_new_processing.lock',fcntl.LOCK_EX)]:
            handle = stack.enter_context(path.open('a+b'))
            fcntl.flock(handle,mode|fcntl.LOCK_NB)
        write(work / "execution.json",dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),command=os.sys.argv,
              phase_cpu_budget_seconds=28800,process_cpu_limit_seconds=28000,preparation_and_verification_reserve_seconds=600,cpu_core=232,gpu=0,shared_cpu_mode="LOCK_SH",private_mode="LOCK_EX",
              source_unchanged=True,scientific_labels_unchanged=True,new_source_downloads=0,native_extractions=0))
        try:
            if args.only in ("source","both"):
                source_workload(phase)
            if args.only in ("accepted","both"):
                accepted_global(phase)
            write(work / "completion.json",phase.check("INDEX_BUILD_COMPLETE"))
        except BaseException as exc:
            write(work / "failure.json",dict(error=type(exc).__name__+":"+str(exc),progress=read(work/'progress.json') if (work/'progress.json').exists() else None,
                  phase_cpu_seconds=phase.preflight_cpu+time.process_time()-phase.cpu,preserve_attempt=True))
            raise


if __name__ == "__main__":
    main()
