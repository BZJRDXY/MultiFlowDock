"""Package the completed engineering indexes, preserving all original assets."""
import argparse
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import tarfile
import time

import psutil

from build_atlas_global_workload import read, write


def locks(paths):
    lines=Path('/proc/locks').read_text().splitlines();result=[]
    for path in paths:
        stat=path.stat();key=f'{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}'
        result.append(dict(path=str(path),owners=[line for line in lines if key in line.split()]))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--work',required=True,type=Path);a=p.parse_args()
    root,work=a.root.resolve(),a.work.resolve();output=work/'delivery';output.mkdir(exist_ok=False)
    os.sched_setaffinity(0,{232});resource.setrlimit(resource.RLIMIT_CPU,(120,120));cpu=time.process_time()
    phase=read(work/'dispatch_completion.json');verify=read(work/'independent_verification.json');source=read(work/'source_workload/completion.json');accepted=read(work/'accepted_global/completion.json')
    assert phase['verification']==verify['verification']=='PASS' and verify['full_source_rows_verified']==16347611 and verify['accepted_original_ids_verified']==213278
    names=('build_atlas_global_workload.py','complete_atlas_observed_identity.py','wire_atlas_dependency_queue.py','verify_atlas_global_workload.py')
    active=[];old_native=[]
    for process in psutil.process_iter(['pid','cmdline']):
        command=process.info['cmdline'] or []
        if any(str(work) in x for x in command) and any(Path(x).name in names for x in command):active.append(process.info)
        if any(str(root/'work/atlas_new_processing_20261024_135235') in x for x in command) and any(Path(x).name in ('run_new_atlas_processing_pipeline.py','process_new_atlas_microbatch.py') for x in command):old_native.append(process.info)
    assert not active and not old_native
    shared=Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock');private=[root/'work/atlas_global_identity.lock',root/'work/atlas_new_processing.lock']
    held=[]
    for path,mode in [(shared,fcntl.LOCK_SH)]+[(path,fcntl.LOCK_EX) for path in private]:
        handle=path.open('a+b');fcntl.flock(handle,mode|fcntl.LOCK_NB);held.append(handle)
    for path in sorted(work.glob('*.json')):
        if path.name in ('progress.json','observed_identity_progress.json','dispatch_progress.json'):continue
        shutil.copyfile(path,output/path.name)
    for relative in ('accepted_global/completion.json','accepted_global/field_only_v1_completion.json','accepted_global/members.jsonl.gz','accepted_global/canonical_relations.jsonl.gz','source_workload/completion.json'):
        dest=output/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(work/relative,dest)
    with (work/'source_workload/version_assets.jsonl').open('rb') as inp,gzip.open(output/'source_version_assets.jsonl.gz','xb') as out:
        shutil.copyfileobj(inp,out)
    code=output/'code';code.mkdir()
    for path in (work/'recipe_interpreted_v3').glob('*.py'):shutil.copyfile(path,code/path.name)
    examples=[];copied=0
    for i,example in enumerate(verify['read_existing_structure_examples'][:4]):
        cid=example['candidate_id']
        import sqlite3
        db=sqlite3.connect((work/'accepted_global/global_identity.sqlite').as_uri()+'?mode=ro',uri=True)
        member=db.execute('SELECT metadata_ref,audit_ref,release FROM members WHERE candidate_id=?',(cid,)).fetchone();db.close()
        folder=(root/member[0]).parent;refs={}
        target=output/'examples'/('case'+str(i+1).zfill(2));target.mkdir(parents=True)
        for name in ('metadata.json','apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv'):
            path=folder/name
            if path.stat().st_size<=8*2**20 and copied+path.stat().st_size<=32*2**20:
                shutil.copyfile(path,target/name);copied+=path.stat().st_size;local=str((target/name).relative_to(output))
            else:local=None
            refs[name]=dict(server_path=str(path),local_copy=local,bytes=path.stat().st_size)
        audit=root/member[1]
        if audit.stat().st_size<=8*2**20:
            shutil.copyfile(audit,target/'original_native_audit.json');refs['native_audit']=dict(server_path=str(audit),local_copy=str((target/'original_native_audit.json').relative_to(output)))
        examples.append(dict(candidate_id=cid,refs=refs,original_release=member[2],gemmi_atom_counts_already_verified=example['atoms']))
    write(output/'example_original_asset_refs.json',examples)
    locations=dict(root=str(root),global_identity_index=str(work/'accepted_global/global_identity.sqlite'),source_dependency_index=str(work/'source_workload/dependencies.sqlite'),
                   all_source_row_aliases=str(work/'source_workload/source_rows'),source_provenance_parts=328,
                   canonical_member_map='accepted_global/members.jsonl.gz',canonical_short_definitions='accepted_global/canonical_relations.jsonl.gz',
                   note='Full source declarations/328 source-row maps and compressed complete identity components remain in the server indexes. This packet contains all213278 accepted original members, short canonical definitions, counts/evidence and bounded exact existing read examples, not a copy of the original/raw library.')
    write(output/'index_locations.json',locations)
    known_preparation=0.
    for path in work.glob('*qualification*.json'):
        value=read(path)
        for key in ('qualification_cpu_seconds','total_qualification_cpu_seconds','cpu_seconds'):
            if isinstance(value.get(key),(int,float)):
                known_preparation+=value[key];break
    known_preparation+=read(work/'preflight.json')['preflight_process_cpu_seconds']
    # The builder already charged600s for preparation/qualification/verification
    # and closure. Add only any measured overage, never double-count that reserve.
    preparation_and_closeout_bound=120.
    covered=known_preparation+verify['independent_cpu_seconds']+preparation_and_closeout_bound
    additional=max(0.,covered-600.)
    charged=phase['cumulative_phase_charged_cpu_seconds']+additional
    assert charged<=28800
    for handle in held:handle.close()
    final_locks=locks(private+[shared]);assert all(not row['owners'] for row in final_locks[:2]);assert all(not any(f' {os.getpid()} ' in line for line in row['owners']) for row in final_locks)
    work_bytes=sum(path.stat().st_size for path in work.rglob('*') if path.is_file());assert work_bytes<64*2**30
    receipt=dict(verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),state='ENGINEERING_INDEX_DELIVERED_WITH_EXPLICIT_SCOPE',verification='PASS',source=source,accepted=accepted,
                 dispatch=phase,independent_receipt=str(work/'independent_verification.json'),original_scientific_release_unchanged=True,original_native_phase_charged_cpu_hours=30.898616734211117,
                 new_engineering_phase=dict(cpu_budget_seconds=28800,cumulative_charged_cpu_seconds=charged,cumulative_charged_cpu_hours=charged/3600,
                    builder_charged_cpu_seconds=read(work/'completion.json')['cpu_seconds'],observed_identity_cpu_seconds=read(work/'observed_identity_completion.json')['observed_identity_cpu_seconds'],
                    dispatch_cpu_seconds=phase['cpu_seconds'],independent_cpu_seconds=verify['independent_cpu_seconds'],preparation_and_verification_reserve_already_charged_seconds=600,
                    known_preparation_measurements_seconds=known_preparation,unmetered_preparation_and_closure_bound_seconds=preparation_and_closeout_bound,reserve_overage_added_once_seconds=additional,
                    note='Original30.898617CPUh remains separate.600s reserve already includes qualifications/failures/independent verification/packaging; only any excess above that reserve is added. No currency bill or complete per-syscall local-accounting claim.'),
                 work_bytes_before_portable_archive=work_bytes,locks_after_release=final_locks,old_native_processes=old_native,engineering_worker_processes=active,
                 new_native_extractions=0,new_native_audits=0,new_source_downloads=0,old114344_resumed=False,na_retries=0,batch107_started=False,gpu_hours=0,
                 limitations='Full-source ledger/declared dependency grouping is complete for the frozen two-source snapshot, not full-source coordinate acquisition or scientific classification. Canonical relation groups are exact scoped observed identities, not statistical independent samples. Any ambiguity/gaps remain in all original member rows.',
                 compact_identity_storage=verify['compact_identity_storage'],structural_reference_units=verify['structural_reference_units'],measured_delivery_cpu_seconds_so_far=time.process_time()-cpu)
    write(output/'final_delivery_receipt.json',receipt)
    readme=f'''Atlas source workload and global observed identity engineering delivery
State: ENGINEERING_INDEX_DELIVERED_WITH_EXPLICIT_SCOPE. Native production remains stopped.
Source rows:16347611. Every row/candidate/source-file/zero-based-row reference remains in328 server Parquet parts.
Complete raw declaration equality found0 exact repeated rows. The older334951 count was a coarser ligand/chain projection, not full declaration equality.
Pinned versions:{source['exact_versions']}; existing validated files:{source['available_version_files']}; missing:{source['missing_version_files']}; no-revision entries:{source['no_revision_entries']}.
Accepted original members:213278. Resolved:{accepted['resolved_members']}; canonical relations:{accepted['canonical_relations']}; redundant references:{accepted['duplicate_references']}; unresolved:{accepted['unresolved_identity_members']}.
Original relations/labels and all previous raw/source/coordinate/release/failure artifacts are preserved. No rows/files were deleted, no native extraction/audit/source download/NA retry/PT/training was started.
Members retain actual original assembly names and metadata references. Names normalize only after a bijection of actual raw-asym IDs/model/exact finite transforms; no tolerance or guessed ASU/author-label/symmetry equivalence.
Use index_locations.json for the authoritative server SQLite indexes and full source aliases. The local member/short-definition maps are complete for213278 accepted originals. Full raw/coordinate library and full source declaration payloads are not copied here.
Read existing source queue: python code/atlas_shared_queue.py --root ROOT --index SOURCE_INDEX --mode source-queue --ready-only --limit 16
Read original accepted member: python code/atlas_shared_queue.py --root ROOT --index GLOBAL_INDEX --mode existing-record --candidate-id ID
The queue is ordered by pinned holo/apo version files, checks applicable original per-ID evidence first and retains missing files/revision gaps. Queue preview does not authorize native work.
New persistent worker reuses bounded raw/view/exact pure-sequence caches and exact export inputs; each relationship still has its own original native audit/review. View/sequence mechanics were qualified on small existing examples; whole-source native throughput/memory is not yet demonstrated.
New engineering phase charge:{charged/3600:.6f}CPUh /8, separate from original30.898617CPUh. See final_delivery_receipt.json for measured components/reserve treatment and limits.
'''
    (output/'README.txt').write_text(readme,encoding='utf-8')
    payload=[]
    for path in sorted(output.rglob('*')):
        if path.is_file():payload.append(dict(path=str(path.relative_to(output)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write(output/'payload_manifest.json',dict(files=payload))
    archive=work/'atlas_global_identity_delivery_20261025.tar'
    with tarfile.open(archive,'x') as tar:
        for path in sorted(output.rglob('*')):
            if path.is_file():tar.add(path,arcname=str(path.relative_to(output)),recursive=False)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),payload_files=len(payload),payload_bytes=sum(row['bytes'] for row in payload),
                manifest_sha256=hashlib.sha256((output/'payload_manifest.json').read_bytes()).hexdigest(),delivery_cpu_seconds_within_closure_bound=time.process_time()-cpu,charged_phase_cpu_hours=charged/3600,
                scientific_labels_unchanged=True,no_native_production_restart=True)
    assert result['delivery_cpu_seconds_within_closure_bound']<=preparation_and_closeout_bound
    write(work/'delivery_packaging_receipt.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
