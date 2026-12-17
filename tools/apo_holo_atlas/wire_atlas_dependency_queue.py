"""Add locality scheduling references to the one completed source index.

Reads only the derived compressed declarations, never original CIFs or a
second raw-source pass. Source members and scientific results remain intact.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import datetime
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import time
import zlib

import psutil

from atlas_identity_components import canonical, signature, open_index
from build_atlas_global_workload import read, write


def mapping_declaration(request):
    obj=request['complete_declaration']
    if request['source']=='PLINDER':
        hc=obj.get('annotation',{}).get('ligand_protein_chains_asym_id')
        ac=obj.get('link',{}).get('source_chain_instance')
        ha=obj.get('annotation',{}).get('system_biounit_id')
        aa=obj.get('link',{}).get('source_biounit_id')
    else:
        raw=obj['complete_original_declaration'];hc=raw.get('aln_q_chains');ac=raw.get('chains3')
        ha=aa='ASU_AUTHOR_NAMESPACE_UNINTERPRETED'
    return dict(source=request['source'],release=request['source_release'],namespace=request['namespace'],versions=request['versions'],
                holo_chains=hc,apo_chains=ac,holo_assembly_declaration=ha,apo_assembly_declaration=aa,
                scope='Pure chain-input declaration hint only; actual model/asym/sequence/DBREF must be interpreted before mapping reuse')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--work',required=True,type=Path);a=p.parse_args()
    root,work=a.root.resolve(),a.work.resolve();source=work/'source_workload';base=read(work/'observed_identity_completion.json')['cumulative_phase_charged_cpu_seconds']
    assert base+3600+1200<28800
    os.sched_setaffinity(0,{232});resource.setrlimit(resource.RLIMIT_CPU,(3600,3600));resource.setrlimit(resource.RLIMIT_AS,(16*2**30,16*2**30))
    cpu=time.process_time();clock=time.monotonic()
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(root/'work/atlas_global_identity.lock',fcntl.LOCK_EX),(root/'work/atlas_new_processing.lock',fcntl.LOCK_EX)]:
            handle=stack.enter_context(path.open('a+b'));fcntl.flock(handle,mode|fcntl.LOCK_NB)
        db=open_index(source/'dependencies.sqlite');db.execute('PRAGMA temp_store=MEMORY')
        write(work/'dispatch_execution.json',dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),cpu_core=232,process_cpu_limit_seconds=3600,
              prior_phase_charged_cpu_seconds=base,phase_cpu_limit_seconds=28800,temporary_sort_mode='MEMORY under16GiB address cap',new_native_runs=0,new_source_passes=0))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dispatch'").fetchone():
            raise FileExistsError('Preserve existing dispatch attempt rather than rebuild it')
        db.executescript('CREATE TABLE version_files(file_id INTEGER PRIMARY KEY,path TEXT UNIQUE,state TEXT); CREATE TABLE dispatch(signature BLOB PRIMARY KEY,holo_file_id INTEGER,apo_file_id INTEGER,readiness INTEGER) WITHOUT ROWID;')
        files={};states={};entry_versions=Counter()
        with (source/'version_assets.jsonl').open() as f:
            for i,line in enumerate(f,1):
                row=json.loads(line);files[row['path']]=i;states[i]=row['state'];entry_versions[row['entry']]+=1;db.execute('INSERT INTO version_files VALUES(?,?,?)',(i,row['path'],row['state']))
        db.commit();rows=0;counts=Counter();batch=[]
        for key,blob in db.execute('SELECT signature,payload FROM declared_requests ORDER BY signature'):
            # The producer uses canonical sorted outer keys; versions is the
            # final field. Decode that validated suffix, not the large quality
            # annotation payload again merely to order pinned files.
            text=zlib.decompress(blob);marker=b',"versions":';position=text.rfind(marker)
            if position<0 or text[-1:]!=b'}':raise ValueError('Source declaration canonical framing changed')
            versions=json.loads(text[position+len(marker):-1]);ids=[]
            for version in versions:
                rev=version['revision'];path='structures/raw_mmcif/'+version['entry']+'_v'+str(rev[0])+'-'+str(rev[1])+'.cif.gz' if rev else None
                ids.append(files[path] if path else 0)
            ready=2 if 0 in ids else (1 if all(states[n]=='AVAILABLE' for n in ids) else 0)
            batch.append((key,*ids,ready));counts[ready]+=1;rows+=1
            if len(batch)==8192:
                db.executemany('INSERT INTO dispatch VALUES(?,?,?,?)',batch);db.commit();batch.clear()
                assert psutil.virtual_memory().available>=128*2**30
                if rows%65536==0:
                    assert shutil.disk_usage(root).free>=200*2**30
                    assert sum(p.stat().st_size for p in work.rglob('*') if p.is_file())<=64*2**30
                write(work/'dispatch_progress.json',dict(pid=os.getpid(),declaration_groups=rows,cumulative_phase_charged_cpu_seconds=base+time.process_time()-cpu,source_input_passes_added=0,new_native_runs=0))
        if batch:db.executemany('INSERT INTO dispatch VALUES(?,?,?,?)',batch);db.commit()
        db.execute('CREATE INDEX dispatch_by_versions ON dispatch(holo_file_id,apo_file_id,signature)');db.commit()
        # Reuse the existing source-validated sorted narrow index for the pure
        # chain-input projection. Target-specific relation keys are not passed
        # off as actual independent sequence-mapping tasks.
        narrow=root/'work/inventory_source_workload_20261014_1015/results/full_source_identity_keys.sorted.tsv'
        previous=None;mapping_groups=0;narrow_rows=0;mapping_by_source=Counter()
        with narrow.open(encoding='utf-8') as stream:
            for line in stream:
                fields=line.rstrip('\n').split('\t');assert len(fields)==10
                current=tuple(fields[:7]);narrow_rows+=1
                if current!=previous:
                    mapping_groups+=1;mapping_by_source[fields[2]]+=1;previous=current
        assert narrow_rows==read(source/'completion.json')['total_source_rows']
        assert rows==sum(read(source/'completion.json')['exact_full_declaration_requests'].values())
        db.close()
    result=dict(verification='PASS',completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),exact_request_groups=rows,
                readiness_groups={'raw_files_available':counts[1],'missing_file':counts[0],'missing_revision_declaration':counts[2]},
                pure_chain_declaration_groups=mapping_groups,legacy_target_specific_relation_declaration_groups=read(source/'completion.json')['declared_dependency_groups']['chain_mapping'],
                pure_chain_declaration_groups_by_source=dict(mapping_by_source),compact_projection_source=str(narrow),compact_projection_rows=narrow_rows,
                entries_with_multiple_pinned_versions_in_snapshot=sum(n>1 for n in entry_versions.values()),
                pure_chain_scope='Scheduling hints only, not proven full mapping equivalence or independent scientific relationship count. Namespace/model interpretation and mature exact sequence/DBREF cache still gate actual reuse.',
                dispatch_order='Pinned holo version file, pinned apo version file, exact request signature. Prior per-ID native evidence/version applicability checked before any new work.',
                schema='Same source dependencies.sqlite plus dispatch/version_files tables; every signature references original complete declaration and source-row alias mappings. No duplicate scientific registry.',
                cpu_seconds=time.process_time()-cpu,cumulative_phase_charged_cpu_seconds=base+time.process_time()-cpu,wall_seconds=time.monotonic()-clock,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,source_input_passes_added=0,new_source_downloads=0,new_native_runs=0)
    write(work/'dispatch_completion.json',result);print(canonical(result))


if __name__=='__main__':main()
