"""Complete the same derived identity index from existing observed atom fields.

Preserves the first field-only inventory as named historical tables. The one
authoritative derived index remains global_identity.sqlite; original releases,
labels, coordinates and source datasets are never modified.
"""
from collections import Counter, OrderedDict
from contextlib import ExitStack
import argparse
import datetime
import fcntl
import gzip
import json
import os
from pathlib import Path
import resource
import hashlib
import sys
import time

import psutil

from atlas_identity_components import Components, ObservedTargetMembership, OBSERVED_PROTOCOL, build_identity, canonical, signature, open_index
from build_atlas_global_workload import read, write, published_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--work',required=True,type=Path)
    a=p.parse_args();root,work=a.root.resolve(),a.work.resolve();dest=work/'accepted_global'
    if (work/'observed_identity_execution.json').exists() or (dest/'field_only_v1_completion.json').exists():
        raise FileExistsError('Preserve the existing observation-completion attempt; inspect its receipt before any explicit recovery')
    original=read(work/'completion.json');base=original['cpu_seconds']
    assert base+7200+1200<28800
    os.sched_setaffinity(0,{232});resource.setrlimit(resource.RLIMIT_CPU,(7200,7200));resource.setrlimit(resource.RLIMIT_AS,(16*2**30,16*2**30))
    cpu=time.process_time();start=time.monotonic();targets=ObservedTargetMembership();audits=OrderedDict();counts=Counter();gaps=Counter();seen=set();active_components={}
    with ExitStack() as stack:
        for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(root/'work/atlas_global_identity.lock',fcntl.LOCK_EX),(root/'work/atlas_new_processing.lock',fcntl.LOCK_EX)]:
            h=stack.enter_context(path.open('a+b'));fcntl.flock(h,mode|fcntl.LOCK_NB)
        db=open_index(dest/'global_identity.sqlite');components=Components(db)
        write(work/'observed_identity_execution.json',dict(started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,previous_phase_charged_cpu_seconds=base,process_cpu_cap_seconds=7200,full_phase_cpu_cap_seconds=28800,
              recipe_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},new_native_runs=0,new_source_downloads=0))
        # The former view was a completeness census, not a second scientific
        # registry. Keep it verbatim as a historical stage in this same index.
        db.executescript('ALTER TABLE members RENAME TO field_only_v1_members; ALTER TABLE canonical_relations RENAME TO field_only_v1_relations; CREATE TABLE canonical_relations(signature TEXT PRIMARY KEY,payload TEXT NOT NULL,first_candidate TEXT,member_count INTEGER NOT NULL) WITHOUT ROWID; CREATE TABLE members(candidate_id TEXT PRIMARY KEY,source TEXT,cohort TEXT,canonical_relation TEXT,state TEXT,gaps TEXT,metadata_ref TEXT,audit_ref TEXT,release TEXT) WITHOUT ROWID;')
        for name in ['completion.json','members.jsonl.gz','canonical_relations.jsonl.gz']:
            path=dest/name;path.rename(dest/('field_only_v1_'+name))
        with gzip.open(dest/'members.jsonl.gz','xt',encoding='utf-8') as out:
            for i,row in enumerate(published_rows(root),1):
                cid=row['candidate_id'];assert cid not in seen;seen.add(cid)
                meta=read(root/row['metadata_ref']);folder=(root/row['metadata_ref']).parent
                assert meta['candidate_id']==cid
                if row['audit_ref'] not in audits:
                    audits[row['audit_ref']]={x['candidate_id']:x for x in read(root/row['audit_ref'])['records']}
                    if len(audits)>8:audits.popitem(last=False)
                audit=audits[row['audit_ref']].get(cid)
                atom,error=targets.read(folder)
                if error:identity,missing=None,[error]
                else:identity,missing=build_identity(meta,folder,components,audit,atom)
                key=signature(identity) if identity is not None else None
                state='RESOLVED_EXACT_IDENTITY' if identity is not None else 'UNRESOLVED_IDENTITY'
                if key:
                    for kind,component in identity['components'].items():active_components.setdefault(kind,set()).add(component)
                    payload=canonical(identity);cursor=db.execute('INSERT OR IGNORE INTO canonical_relations VALUES(?,?,?,1)',(key,payload,cid))
                    if cursor.rowcount==0:
                        assert db.execute('SELECT payload FROM canonical_relations WHERE signature=?',(key,)).fetchone()[0]==payload
                        db.execute('UPDATE canonical_relations SET member_count=member_count+1 WHERE signature=?',(key,))
                gaps.update(missing);counts[(row['cohort'],row['source'],state)]+=1
                db.execute('INSERT INTO members VALUES(?,?,?,?,?,?,?,?,?)',(cid,row['source'],row['cohort'],key,state,canonical(missing),row['metadata_ref'],row['audit_ref'],row['release']))
                source_record=meta['source_record']
                original_ref=source_record.get('download_source_reference') or source_record.get('production_source_reference')
                out.write(canonical(dict(row,canonical_relation=key,state=state,identity_gaps=missing,
                    pinned_version_assets={role:meta.get(role+'_asset') for role in ('holo','apo')},
                    original_source_reference=original_ref,
                    original_assembly_representation={role:dict(assembly_id=meta[role+'_assembly'].get('assembly_id'),model=meta[role+'_assembly'].get('model'),metadata_ref=row['metadata_ref']) for role in ('holo','apo')}))+'\n')
                if i%512==0:
                    db.commit();assert psutil.virtual_memory().available>=128*2**30
                    write(work/'observed_identity_progress.json',dict(pid=os.getpid(),accepted_members=i,total_accepted=213278,cumulative_phase_cpu_seconds=base+time.process_time()-cpu,existing_target_reads=dict(targets.counts),new_native_runs=0))
        assert len(seen)==213278
        db.commit();resolved=db.execute("SELECT count(*) FROM members WHERE canonical_relation IS NOT NULL").fetchone()[0];groups=db.execute('SELECT count(*) FROM canonical_relations').fetchone()[0]
        sg=db.execute('SELECT count(*) FROM (SELECT canonical_relation,source FROM members WHERE canonical_relation IS NOT NULL GROUP BY canonical_relation,source)').fetchone()[0]
        cg=db.execute('SELECT count(*) FROM (SELECT canonical_relation FROM members WHERE canonical_relation IS NOT NULL GROUP BY canonical_relation HAVING count(DISTINCT source)>1)').fetchone()[0]
        with gzip.open(dest/'canonical_relations.jsonl.gz','xt',encoding='utf-8') as out:
            for key,payload,first,n in db.execute('SELECT signature,payload,first_candidate,member_count FROM canonical_relations ORDER BY signature'):out.write(canonical(dict(canonical_relation=key,definition=json.loads(payload),representative_candidate=first,source_members=n))+'\n')
        summary=dict(protocol=OBSERVED_PROTOCOL,accepted_members=213278,resolved_members=resolved,canonical_relations=groups,duplicate_references=resolved-groups,unresolved_identity_members=213278-resolved,source_internal_duplicate_references=resolved-sg,cross_source_duplicate_references=sg-groups,cross_source_groups=cg,exact_component_groups={k:len(v) for k,v in active_components.items()},stored_components_including_historical_stage=dict(db.execute('SELECT kind,count(*) FROM components GROUP BY kind')),identity_gap_counts=dict(gaps),counts=[dict(cohort=c,source=s,state=t,count=n) for (c,s,t),n in counts.items()],existing_observed_target_membership_reads=dict(targets.counts),field_only_stage_preserved=True,scope='Same existing observed-coordinate identity criterion, read directly from audited target exports without an SDF prerequisite. Names normalize only through a bijection of the same raw-asym/model and exact finite operator transforms; original assembly/operator names remain in member metadata. No tolerance/symmetry/sequence or unproven namespace equivalence. Ambiguous identities remain unresolved. No labels, coordinates, native audits or source rows changed.')
        assert db.execute('SELECT sum(member_count) FROM canonical_relations').fetchone()[0]==resolved;db.close();write(dest/'completion.json',summary)
    receipt=dict(verification='PASS',checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),previous_phase_charged_cpu_seconds=base,observed_identity_cpu_seconds=time.process_time()-cpu,cumulative_phase_charged_cpu_seconds=base+time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,new_native_runs=0,new_source_downloads=0,original_labels_unchanged=True,summary=summary)
    write(work/'observed_identity_completion.json',receipt);print(canonical({k:receipt[k] for k in ['verification','observed_identity_cpu_seconds','cumulative_phase_charged_cpu_seconds','wall_seconds','summary']}))


if __name__=='__main__':
    entry_cpu=time.process_time()
    try:main()
    except BaseException as error:
        if '--work' in sys.argv:
            failure_work=Path(sys.argv[sys.argv.index('--work')+1])
            write(failure_work/'observed_identity_failure.json',dict(failed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),error=type(error).__name__+':'+str(error),attempt_cpu_seconds=time.process_time()-entry_cpu,preserve_existing_stage_and_original_assets=True,new_native_runs=0))
        raise
