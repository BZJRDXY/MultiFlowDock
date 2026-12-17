"""Consume only frozen new Atlas IDs when their immutable file dependencies are ready."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import psutil
import pyarrow.parquet as pq
from acquire_sources import publish_json, source_lock, stamp
from publish_new_atlas_delta import publish, exact_identity


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--work",type=Path,required=True)
    p.add_argument("--download-pool",type=Path,required=True);p.add_argument("--initial-release",type=Path,required=True)
    p.add_argument("--worker",type=Path,required=True)
    p.add_argument("--cores",default="232,234,236,239")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--shared-cpu-coordinated",action="store_true",
        help="Only for the total-controller-coordinated disjoint Atlas CPU allocation; default stays exclusive")
    p.add_argument("--recover-memory-once",action="store_true",
        help="One same-input 8GiB qualification then one bounded recovery of proven3GiB failures; at most two large workers")
    a=p.parse_args();root,work=a.root.resolve(),a.work.resolve()
    cores=[int(x) for x in a.cores.split(",")]
    if len(cores)>4 or set(cores)&set(range(240,256)):raise ValueError("Processing core allocation conflicts with download/refinement")
    if a.shared_cpu_coordinated and cores != [232,234,236,239]:
        raise ValueError("Shared CPU mode requires the explicitly coordinated Atlas CPU set")
    cpu_lock_mode=fcntl.LOCK_SH if a.shared_cpu_coordinated else fcntl.LOCK_EX
    os.sched_setaffinity(0,{cores[-1]})
    resource.setrlimit(resource.RLIMIT_AS,(6*2**30,(10 if a.recover_memory_once else 6)*2**30))
    if not (root/"work") in work.parents:raise ValueError("Invalid processing work root")
    # Existing designated Pro5000 dataset root is .../datasets/raw/Atlas.
    guard=Path("/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock")
    previous_six=["new_public_download_20261023_2256","new_public_download_20261023_231635","new_public_download_20261023_233008",
        "new_public_download_batch04_20261023_233537","new_public_download_batch05_20261023_234046","new_public_download_batch06_20261023_234709"]
    selections=[root/"work"/x/"selection.json" for x in previous_six]+sorted((a.download_pool/"batches").glob("batch*/selection.json"))
    if len(selections)!=106:raise RuntimeError("Expected exactly the authorized six plus one hundred frozen selections")
    revisions={x["entry_pdb_id"]:x for x in pq.read_table(root/"sources/PLINDER/2026-09/index/entry_sources.parquet").to_pylist()}
    qualified=read(work/"manifests/qualification16.json")["candidates"]
    done_ids={x["candidate_id"] for x in qualified}
    failed_ids=set();ready_cache={};record_count=0;memory_recovery=[]
    recovery_qualified=False;recovery_probe_launched=False
    counts=Counter({"可收录":16});workers=[];release=a.initial_release
    initial=read(work/"processed/qualification16.worker_receipt.json")["cpu_seconds"]+read(work/"processed/qualification16.pipeline_receipt.json")["cpu_seconds"]
    reserve=1800.
    cpu_start=time.process_time();child_start=resource.getrusage(resource.RUSAGE_CHILDREN)
    active_wall=0.;clock=time.monotonic();launch_time=clock;number=0;finished_jobs=0
    (work/"pipeline_jobs").mkdir(exist_ok=a.resume)
    (work/"published_receipts").mkdir(exist_ok=a.resume)
    if not (work/"processing_events.jsonl").exists():(work/"processing_events.jsonl").open("x").close()
    elif not a.resume:raise FileExistsError(work/"processing_events.jsonl")
    identity_groups={};target_groups=set()
    definitions=work/"canonical_pair_definitions_v2.jsonl";members=work/"canonical_pair_members_v2.jsonl"
    registered_members=set()
    if a.resume and definitions.exists() and members.exists():
        for line in definitions.open():
            row=json.loads(line);identity=row['identity']
            key=json.dumps(identity,sort_keys=True,separators=(",",":"))
            identity_groups[key]=row['pair_id']
            target={k:v for k,v in identity.items() if k in ("holo_version_asset","holo_assembly","complete_target_instances","selected_holo_receptor_instances","ligand_ccd","holo_altloc","ligand_altloc")}
            target_groups.add(json.dumps(target,sort_keys=True,separators=(",",":")))
        for line in members.open():registered_members.add(json.loads(line)['source']['candidate_id'])
    else:
        definitions.open("x").close();members.open("x").close()
    shared=None
    cohort_total=424000

    def used_cpu():
        child=resource.getrusage(resource.RUSAGE_CHILDREN)
        return reserve+initial+time.process_time()-cpu_start+child.ru_utime+child.ru_stime-child_start.ru_utime-child_start.ru_stime

    def tick(active):
        nonlocal clock,active_wall
        now=time.monotonic()
        if active:active_wall+=now-clock
        clock=now

    def memory_ok():
        descendants=psutil.Process().children(recursive=True)
        rss=psutil.Process().memory_info().rss
        for process in descendants:
            try:rss+=process.memory_info().rss
            except psutil.NoSuchProcess:pass
        return rss<=64*2**30 and psutil.virtual_memory().available>=128*2**30,rss

    def ready(record):
        paths=[]
        for role in ("holo","apo"):
            revision=record.get(role+"_revision") or revisions.get(record[role+"_entry"])
            if not revision or revision["source_mmcif_major_revision"] is None or revision["source_mmcif_minor_revision"] is None:return False
            entry=record[role+"_entry"];tag=entry+"_v"+str(revision["source_mmcif_major_revision"])+"-"+str(revision["source_mmcif_minor_revision"])
            path=root/"structures/raw_mmcif"/(tag+".cif.gz")
            if str(path) in ready_cache:continue
            receipt=path.with_name(path.name+".source.json")
            if not path.is_file() or not receipt.is_file():return False
            proof=read(receipt)
            extended=entry if entry.startswith("pdb_") else "pdb_"+entry.zfill(8)
            url="https://files-versioned.rcsb.org/pdb_versioned/data/entries/"+extended[-3:-1]+"/"+extended+"/"+extended+"_xyz_v"+str(revision["source_mmcif_major_revision"])+"-"+str(revision["source_mmcif_minor_revision"])+".cif.gz"
            if proof["url"]!=url or proof["bytes"]!=path.stat().st_size:raise RuntimeError("Current immutable file provenance mismatch")
            ready_cache[str(path)]=True
        return True

    def records():
        nonlocal record_count
        for selection_path in selections:
            for item in read(selection_path)["records"]:
                record_count+=1
                if item["candidate_id"] in done_ids or item["candidate_id"] in failed_ids:continue
                if ready(item):
                    row=dict(item);row.setdefault("scope","UNCLASSIFIED_SOURCE")
                    row["processing_frozen_selection"]=str(selection_path)
                    yield row

    def register_groups(new_release):
        grouped={}
        for line in (new_release/"source_index.jsonl").open():
            row=json.loads(line)
            if row["collection_status"]!="可收录":continue
            metadata=read(root/row["metadata_ref"])
            identity=exact_identity(metadata,(root/row["metadata_ref"]).parent)
            if identity is None:continue
            key=json.dumps(identity,sort_keys=True,separators=(",",":"))
            group=grouped.setdefault(key,dict(identity=identity,sources=[]))
            group["sources"].append(dict(source=row["source"],candidate_id=row["candidate_id"],reference=row.get("source_reference")))
        with definitions.open("a") as defs,members.open("a") as mem:
            for key,group in grouped.items():
                identity=group["identity"]
                if key not in identity_groups:
                    group_id="NEWPAIRV2"+str(len(identity_groups)+1).zfill(8)
                    identity_groups[key]=group_id
                    defs.write(json.dumps(dict(pair_id=group_id,identity=identity),ensure_ascii=False)+"\n")
                else:group_id=identity_groups[key]
                target={k:v for k,v in identity.items() if k in ("holo_version_asset","holo_assembly","complete_target_instances","selected_holo_receptor_instances","ligand_ccd","holo_altloc","ligand_altloc")}
                target_groups.add(json.dumps(target,sort_keys=True,separators=(",",":")))
                for item in group["sources"]:
                    if item['candidate_id'] in registered_members:continue
                    mem.write(json.dumps(dict(pair_id=group_id,source=item,release=str(new_release)),ensure_ascii=False)+"\n")
                    registered_members.add(item['candidate_id'])

    def progress(state,extra=None):
        ok,rss=memory_ok()
        value=dict(updated_at=stamp(),pid=os.getpid(),state=state,authorized_source_requests=cohort_total,
            processed=len(done_ids),technical_failed_requests=len(failed_ids),scientific_counts=dict(counts),
            running_jobs=len(workers),unique_available_version_files_seen=len(ready_cache),
            memory_recovery_queue=len(memory_recovery),memory_recovery_qualified=recovery_qualified,
            large_memory_jobs=sum(j.get('rss_limit_gib',3)==8 for j in workers),large_memory_job_limit=2,
            strict_new_cohort_pair_groups=len(identity_groups),strict_new_cohort_holo_target_groups=len(target_groups),
            canonical_scope="New cohort only; no global independence claim or parent-wide merge",
            release=str(release),source_selections=len(selections),cpu_seconds_with_reserve=used_cpu(),
            cpu_budget_seconds=115200,active_wall_seconds=active_wall,wall_budget_seconds=86400,
            tree_rss_bytes=rss,tree_rss_limit_bytes=64*2**30,system_memory_available_bytes=psutil.virtual_memory().available,
            shared_cpu_lock=str(guard),shared_cpu_lock_mode="LOCK_SH" if a.shared_cpu_coordinated else "LOCK_EX",
            worker_cores=cores,download_continues_independently=True,
            scope="Original scientific policy; only 424000 frozen new IDs; old114344 excluded")
        if extra:value.update(extra)
        publish_json(work/"processing_progress.json",value)

    register_groups(release)
    if a.resume:
        published=sorted((read(p) for p in (work/"published_receipts").glob("*.json")),key=lambda x:x["completed_at"])
        for report in published:
            group_release=Path(report["release"]);register_groups(group_release)
            assessment=read(Path(read(Path(report["processing_receipt"]))["assessment"]))["records"]
            done_ids.update(x["candidate_id"] for x in assessment);counts.update(report["collection_counts"])
            release=group_release
        for line in (work/"processing_events.jsonl").open():
            event=json.loads(line)
            if event["state"]!="COMPLETE":failed_ids.update(event["candidate_ids"])
        native_cost=sum(read(p).get("cpu_seconds",0) for p in (work/"pipeline_jobs").glob("*/native.pipeline_receipt.json"))
        prior_account=read(work/"processing_progress.json").get('cpu_seconds_with_reserve',0)
        initial=max(initial+native_cost,prior_account-reserve)+300
        number=max([int(p.name[3:]) for p in (work/"pipeline_jobs").iterdir() if p.is_dir()]+[0])
        old=read(work/"processing_progress.json");active_wall=old.get("active_wall_seconds",0)+1230
        # Preserve completed but not yet published wave jobs instead of recomputing them.
        for folder in sorted((work/"pipeline_jobs").iterdir()):
            receipt_path=folder/"native.pipeline_receipt.json"
            if not receipt_path.exists():
                failed_ids.update(x['candidate_id'] for x in read(folder/'manifest.json')['candidates'])
                launch_failure=folder/'launch_contract_failure.json'
                initial+=read(launch_failure)['cpu_reserve_seconds'] if launch_failure.exists() else 600
                continue
            receipt=read(receipt_path)
            if receipt["state"]!="COMPLETE":
                failed_ids.update(x['candidate_id'] for x in read(folder/'manifest.json')['candidates'])
                continue
            source=read(folder/"manifest.json")["candidates"]
            if all(x["candidate_id"] in done_ids for x in source):continue
            name="atlas_new_pipeline_20261024_135235_step"+folder.name[3:]
            committed=root/'releases'/name/'release_complete.json'
            if committed.exists():report=read(committed)
            else:
                if (work/'staging'/name).exists():name+='_resume'
                report=publish(root,work,release,receipt_path,name)
            release=Path(report["release"])
            register_groups(release);counts.update(report["collection_counts"]);done_ids.update(x["candidate_id"] for x in source)
            publish_json(work/"published_receipts"/(folder.name+".json"),report)
        failed_ids.difference_update(done_ids)
        if a.recover_memory_once:
            attempted=set()
            for folder in (work/'pipeline_jobs').iterdir():
                manifest=read(folder/'manifest.json')
                launch_failure=folder/'launch_contract_failure.json'
                never_started=launch_failure.exists() and read(launch_failure).get('native_stages_started') is False
                if manifest.get('memory_recovery_retry_of') and not never_started:attempted.update(x['candidate_id'] for x in manifest['candidates'])
            proof=work/'memory_recovery_qualification_v2.json'
            if proof.exists():
                recovery_qualified=read(proof)['verification']=='PASS';recovery_probe_launched=True
            for folder in sorted((work/'pipeline_jobs').iterdir()):
                manifest=read(folder/'manifest.json');source=manifest['candidates']
                if manifest.get('memory_recovery_retry_of') or not any(x['candidate_id'] in failed_ids for x in source):continue
                causes=[]
                for stage in ('extract','audit','review'):
                    p=folder/('native.'+stage+'.worker_receipt.json')
                    if p.exists():causes.append(read(p).get('error',''))
                if not any('MemoryError:Offline recovery exceeded3GiB RSS' in value for value in causes):continue
                if all(x['candidate_id'] in failed_ids and x['candidate_id'] not in attempted for x in source):
                    memory_recovery.append(dict(records=source,original_manifest=str(folder/'manifest.json')))
            if recovery_probe_launched and not recovery_qualified:memory_recovery.clear()
    publish_json(work/(("pipeline_execution_resume_"+str(os.getpid())+".json") if a.resume else "pipeline_execution.json"),dict(started_at=stamp(),command=sys.argv,cores=cores,
        shared_cpu_lock=str(guard),cpu_budget_seconds=115200,wall_budget_active_seconds=86400,
        shared_cpu_lock_mode="LOCK_SH" if a.shared_cpu_coordinated else "LOCK_EX",
        private_pipeline_lock_mode="LOCK_EX",private_writer_lock_mode="LOCK_EX",
        bounded_memory_recovery_enabled=a.recover_memory_once,normal_worker_rss_gib=3,
        memory_recovery_worker_rss_gib=8,large_memory_workers_max=2,
        tree_rss_limit_bytes=64*2**30,source_selections=[str(x) for x in selections],
        preparation_cpu_reserve_seconds=reserve,prior_qualification_cpu_seconds=initial,
        initial_release=str(release),candidate_scope="Six new download batches and current100 only; old unknown cohort excluded",
        full_cohort_cost_limit="Old best measured 1.72 rows/CPU second would conditionally require ~68.5CPUh for424000; this is not a guaranteed lower bound and exceeds32CPUh"))
    with source_lock(root/"work/atlas_new_processing.lock"),source_lock(work/"pipeline.lock"):
        stream=records();exhausted=False;held=set();stop_reason=None
        try:
            while True:
                tick(bool(workers))
                if used_cpu()>=115190 or (not workers and used_cpu()+610>115200) or active_wall>=86400:
                    if workers:time.sleep(1);continue
                    stop_reason="BUDGET_BOUNDARY"
                    progress("BUDGET_BOUNDARY",dict(unprocessed_requests=cohort_total-len(done_ids)-len(failed_ids)))
                    break
                if not workers:
                    if shared is not None:
                        fcntl.flock(shared,fcntl.LOCK_UN);shared.close();shared=None
                        time.sleep(15);tick(False)
                    if exhausted:
                        if (a.download_pool/"completion.json").exists() and not memory_recovery:
                            stop_reason="PASS_COMPLETE"
                            progress("PASS_COMPLETE",dict(unprocessed_requests=cohort_total-len(done_ids)-len(failed_ids),
                                missing_file_or_declaration_requests=cohort_total-len(done_ids)-len(failed_ids)))
                            break
                        progress("WAITING_NEW_FILES")
                        time.sleep(30);tick(False);stream=records();exhausted=False
                    ok,rss=memory_ok()
                    if not ok:progress("WAITING_MEMORY");time.sleep(15);tick(False);continue
                    shared=guard.open("a+b")
                    try:fcntl.flock(shared,cpu_lock_mode|fcntl.LOCK_NB)
                    except BlockingIOError:
                        shared.close();shared=None;progress("WAITING_SHARED_CPU_LOCK");time.sleep(15);tick(False);continue
                    for core in cores:
                        if used_cpu()+610*(len(workers)+1)>115200:break
                        batch=[];recovery=None
                        can_recover=memory_recovery and (recovery_qualified or not recovery_probe_launched)
                        if can_recover and sum(j.get('rss_limit_gib',3)==8 for j in workers)<2:
                            recovery=memory_recovery.pop(0);batch=recovery['records']
                            recovery_probe_launched=True
                            if batch!=read(Path(recovery['original_manifest']))['candidates']:raise RuntimeError('Recovery input changed')
                        else:
                            while len(batch)<8:
                                try:row=next(stream)
                                except StopIteration:exhausted=True;break
                                if row["candidate_id"] not in held:
                                    batch.append(row);held.add(row["candidate_id"])
                        if not batch:break
                        number+=1;folder=work/"pipeline_jobs"/("job"+str(number).zfill(6))
                        folder.mkdir();manifest=folder/"manifest.json"
                        publish_json(manifest,dict(candidates=batch,source="Only frozen download cohort",selection="Source-order raw-file-ready rows; no scientific outcome filtering",
                            memory_recovery_retry_of=recovery['original_manifest'] if recovery else None))
                        output=folder/"native"
                        command=[sys.executable,"-B",str(a.worker),"--root",str(root),"--manifest",str(manifest),
                            "--output",str(output),"--core",str(core),"--cpu-cap","600",
                            "--rss-limit-gib","8" if recovery else "3"]
                        log=(folder/"launcher.log").open("x")
                        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                        workers.append(dict(process=process,log=log,folder=folder,output=output,records=batch,
                            rss_limit_gib=8 if recovery else 3,recovery=recovery))
                        tick(True)
                for job in list(workers):
                    code=job["process"].poll()
                    if code is None:continue
                    job["log"].close()
                    receipt_path=job["output"].with_name("native.pipeline_receipt.json")
                    receipt=read(receipt_path) if receipt_path.exists() else dict(state="FAILED",error="Worker exited "+str(code))
                    ids=[x["candidate_id"] for x in job["records"]]
                    if code==0 and receipt["state"]=="COMPLETE":
                        name="atlas_new_pipeline_"+work.name.rsplit("_",2)[-2]+"_"+work.name.rsplit("_",1)[-1]+"_step"+job["folder"].name[3:]
                        started=time.monotonic()
                        report=publish(root,work,release,receipt_path,name)
                        release=Path(report["release"]);register_groups(release)
                        counts.update(report["collection_counts"]);done_ids.update(ids)
                        failed_ids.difference_update(ids)
                        finished_jobs+=1
                        publish_json(work/"published_receipts"/(job["folder"].name+".json"),report)
                        tick(True)
                    else:
                        failed_ids.update(ids)
                    if job.get('recovery') and not (work/'memory_recovery_qualification_v2.json').exists():
                        recovery_qualified=code==0 and receipt.get('state')=='COMPLETE' and receipt.get('coordinate_pass')==len(ids)
                        publish_json(work/'memory_recovery_qualification_v2.json',dict(checked_at=stamp(),
                            verification='PASS' if recovery_qualified else 'FAILED',same_candidate_ids=ids,
                            original_manifest=job['recovery']['original_manifest'],retry_manifest=str(job['folder']/'manifest.json'),
                            native_coordinate_pass=receipt.get('coordinate_pass'),peak_rss_bytes=receipt.get('peak_rss_bytes'),
                            worker_rss_guard_gib=8,tree_rss_limit_gib=64,first_same_input_retry_only=True))
                        if not recovery_qualified:memory_recovery.clear()
                    with (work/"processing_events.jsonl").open("a") as out:
                        out.write(json.dumps(dict(completed_at=stamp(),candidate_ids=ids,worker_exit_code=code,
                            receipt=str(receipt_path),state=receipt["state"],error=receipt.get("error"),
                            release=str(release)),ensure_ascii=False)+"\n")
                    workers.remove(job)
                progress("PROCESSING" if workers else "WAVE_COMPLETE")
                if workers:time.sleep(1)
        except BaseException as exc:
            publish_json(work/("pipeline_failure_"+str(os.getpid())+".json"),dict(failed_at=stamp(),error=type(exc).__name__+":"+str(exc),
                cpu_seconds_with_reserve=used_cpu(),active_wall_seconds=active_wall,release=str(release),
                scope="Keep all immutable data, failures and in-progress attempts; no automatic policy change"))
            raise
        finally:
            if shared is not None:
                if workers:
                    for job in workers:job["process"].wait()
                fcntl.flock(shared,fcntl.LOCK_UN);shared.close()
        progress(stop_reason or "STOPPED_AT_CURRENT_BOUNDARY",dict(finished_jobs=finished_jobs))
        publish_json(work/"pipeline_exit.json",dict(exited_at=stamp(),processed=len(done_ids),failed_requests=len(failed_ids),
            accepted_source_relations=counts["可收录"],canonical_new_cohort_pairs=len(identity_groups),
            final_release=str(release),cpu_seconds_with_reserve=used_cpu(),active_wall_seconds=active_wall,
            reason=stop_reason))


if __name__=="__main__":main()

