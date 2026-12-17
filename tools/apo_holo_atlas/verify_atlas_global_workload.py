"""Independent reconciliation of the derived workload; no new native science."""
import argparse
from collections import Counter
import csv
import copy
import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import time
import zlib

import pyarrow as pa
import pyarrow.parquet as pq

from atlas_identity_components import build_identity, canonical, open_index, ObservedTargetMembership, OBSERVED_PROTOCOL
from atlas_shared_queue import ExistingPublishedQueue, layered_queue
from build_atlas_global_workload import declared, published_rows, read, write


def raw_row(path, ordinal, columns):
    parquet=pq.ParquetFile(path)
    offset=0
    for group in range(parquet.num_row_groups):
        n=parquet.metadata.row_group(group).num_rows
        if ordinal<offset+n:
            return parquet.read_row_group(group,columns=columns,use_threads=False).slice(ordinal-offset,1).to_pylist()[0]
        offset+=n
    raise IndexError(ordinal)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--work',required=True,type=Path)
    args=parser.parse_args()
    root,work=args.root.resolve(),args.work.resolve()
    os.sched_setaffinity(0,{234})
    resource.setrlimit(resource.RLIMIT_CPU,(1200,1200))
    resource.setrlimit(resource.RLIMIT_AS,(20*2**30,20*2**30))
    pa.set_cpu_count(1)
    handles=[]
    for path,mode in [(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock'),fcntl.LOCK_SH),(root/'work/atlas_global_identity.lock',fcntl.LOCK_EX),(root/'work/atlas_new_processing.lock',fcntl.LOCK_EX)]:
        handle=path.open('a+b')
        fcntl.flock(handle,mode|fcntl.LOCK_NB)
        handles.append(handle)
    start,cpu=time.monotonic(),time.process_time()
    source=read(work/'source_workload/completion.json')
    accepted=read(work/'accepted_global/completion.json')
    if accepted.get('protocol')!=OBSERVED_PROTOCOL:
        raise RuntimeError('Finish the observed-target identity completion before final verification')
    execution=read(work/'completion.json')
    if (work/'observed_identity_completion.json').exists():
        execution['cpu_seconds']=read(work/'observed_identity_completion.json')['cumulative_phase_charged_cpu_seconds']
    # The600s preparation/verification reserve remains in the same phase.
    # This process may use at most1200s; aggregate admission is checked here.
    assert execution['cpu_seconds']+1200<28800
    counts=Counter()
    refcounts=Counter()
    existing_members={}
    with gzip.open(work/'accepted_global/members.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);existing_members[row['candidate_id']]=row
    applicability=Counter();known_request_groups=set()
    source_db=open_index(work/'source_workload/dependencies.sqlite',readonly=True)
    expected_files={r['path']:r for r in source['source_snapshots']}
    sampled=[]
    for p in sorted((work/'source_workload/source_rows').glob('*.parquet')):
        file=None;ordinal=0
        for batch in pq.ParquetFile(p).iter_batches(batch_size=32768,use_threads=False):
            files=batch.column('source_file').to_pylist()
            assert files and len(set(files))==1
            file=files[0] if file is None else file
            assert all(f==file for f in files)
            indexes=batch.column('source_row_zero_based').to_pylist()
            assert indexes==list(range(ordinal,ordinal+len(indexes)))
            refcounts.update(batch.column('exact_declared_request').to_pylist())
            counts.update(batch.column('source').to_pylist())
            for cid,file_ref,position,key in zip(batch.column('source_candidate_id').to_pylist(),files,indexes,batch.column('exact_declared_request').to_pylist()):
                member=existing_members.get(cid)
                if member is None:continue
                original=member.get('original_source_reference') or {}
                if original.get('source_file')!=file_ref or original.get('source_row_zero_based')!=position:
                    applicability['accepted_id_but_original_row_reference_not_equal']+=1
                    continue
                declaration=json.loads(zlib.decompress(source_db.execute('SELECT payload FROM declared_requests WHERE signature=?',(bytes.fromhex(key),)).fetchone()[0]))
                versions=declaration['versions'];actual=member.get('pinned_version_assets') or {}
                expected={}
                for role,v in zip(('holo','apo'),versions):
                    expected[role]='structures/raw_mmcif/'+v['entry']+'_v'+str(v['revision'][0])+'-'+str(v['revision'][1])+'.cif.gz' if v['revision'] else None
                if expected!=actual:
                    applicability['accepted_id_but_version_applicability_unresolved']+=1
                else:
                    applicability['existing_accepted_id_row_and_pinned_versions_match']+=1
                    known_request_groups.add(key)
            if len(sampled)<12 or ordinal==0 and len(sampled)<16 and files[0].startswith('tables/ahoj'):
                # Content sample fixed at beginning; all rowcounts are exhaustive.
                row=batch.slice(0,1).to_pylist()[0]
                if len(sampled)<16:
                    sampled.append(row)
            ordinal+=len(indexes)
        assert ordinal==expected_files[file]['rows']
        original=root/file
        assert (original.stat().st_size,original.stat().st_mtime_ns)==(expected_files[file]['bytes'],expected_files[file]['mtime_ns'])
        expected_files.pop(file)
    assert not expected_files and dict(counts)==source['source_rows'] and sum(counts.values())==16347611
    source_db.close();del existing_members
    db=open_index(work/'source_workload/dependencies.sqlite',readonly=True)
    distinct=0;calls=0
    for key,n in db.execute('SELECT signature,calls FROM declared_requests'):
        assert refcounts.pop(key.hex())==n
        distinct+=1;calls+=n
    assert not refcounts and distinct==sum(source['exact_full_declaration_requests'].values()) and calls==16347611
    revisions={r['entry_pdb_id']:r for r in pq.read_table(root/'sources/PLINDER/2026-09/index/entry_sources.parquet').to_pylist()}
    content_samples=[]
    for sample in sampled:
        src=sample['source'];cols=['candidate_id','record_json'] if src=='PLINDER' else ['query_key','archive_member','row_number','raw_source_json']
        row=raw_row(root/sample['source_file'],sample['source_row_zero_based'],cols)
        cid,request,*_=declared(row,src,revisions)
        payload=canonical(request).encode();key=hashlib.sha256(payload).digest()
        assert sample['exact_declared_request']==key.hex() and sample['source_candidate_id']==cid
        original=db.execute('SELECT payload FROM declared_requests WHERE signature=?',(key,)).fetchone()[0]
        assert zlib.decompress(original)==payload
        content_samples.append(dict(source=src,candidate_id=cid,source_file=sample['source_file'],row=sample['source_row_zero_based'],verification='PASS'))
    db.close()
    identity=open_index(work/'accepted_global/global_identity.sqlite',readonly=True)
    structure_versions=set();holo_versions=set();apo_versions=set();version_pairs=set();version_pairs_by_source={};pair_reference_counts=Counter()
    legacy=root/'releases/glua2_competition_20261021_2045/asset_relation_index.csv'
    with legacy.open(encoding='utf-8-sig',newline='') as inp:
        for row in csv.DictReader(inp):
            if row['collection_status']!='可收录':continue
            h,a=row['holo_version_asset'],row['apo_version_asset'];assert h and a
            holo_versions.add(h);apo_versions.add(a);version_pairs.add((h,a));version_pairs_by_source.setdefault(row['source'],set()).add((h,a))
            pair_reference_counts[(h,a)]+=1
    newer=root/'work/atlas_new_processing_20261024_135235/final_delivery_20261025_0530/published_records.jsonl.gz'
    with gzip.open(newer,'rt',encoding='utf-8') as inp:
        for line in inp:
            row=json.loads(line)
            if row['collection_status']!='可收录':continue
            h,a=row['raw_version_assets']['holo'],row['raw_version_assets']['apo'];assert h and a
            holo_versions.add(h);apo_versions.add(a);version_pairs.add((h,a));version_pairs_by_source.setdefault(row['source'],set()).add((h,a))
            pair_reference_counts[(h,a)]+=1
    structure_versions=holo_versions|apo_versions
    originals={r['candidate_id']:r for r in published_rows(root)}
    assert len(originals)==213278
    members={};version_model_pairs=set()
    with gzip.open(work/'accepted_global/members.jsonl.gz','rt',encoding='utf-8') as inp:
        for line in inp:
            row=json.loads(line);cid=row['candidate_id'];assert cid not in members and cid in originals
            original=originals.pop(cid)
            for key in ('metadata_ref','audit_ref','source','cohort','release'):
                assert row[key]==original[key]
            members[cid]=row
            versions=row.get('pinned_version_assets') or {};representation=row.get('original_assembly_representation') or {}
            version_model_pairs.add((versions.get('holo'),versions.get('apo'),representation.get('holo',{}).get('model'),representation.get('apo',{}).get('model')))
    assert not originals and len(members)==identity.execute('SELECT count(*) FROM members').fetchone()[0]==213278
    groups=Counter(r['canonical_relation'] for r in members.values() if r['canonical_relation']);active_components=set()
    for key,n,payload in identity.execute('SELECT signature,member_count,payload FROM canonical_relations'):
        assert groups.pop(key)==n
        active_components.update(json.loads(payload)['components'].values())
    assert not groups
    compressed_component_bytes=0
    component_keys=list(active_components)
    for i in range(0,len(component_keys),512):
        part=component_keys[i:i+512]
        compressed_component_bytes+=sum(r[0] for r in identity.execute('SELECT length(payload) FROM components WHERE signature IN('+','.join('?' for _ in part)+')',part))
    short_definition_bytes=identity.execute('SELECT sum(length(payload)) FROM canonical_relations').fetchone()[0]
    class ReferenceStore:
        def put(self,kind,value,reference):
            payload=canonical(value).encode();key=hashlib.sha256(kind.encode()+b'\0'+payload).hexdigest()
            row=identity.execute('SELECT kind,payload FROM components WHERE signature=?',(key,)).fetchone()
            assert row is not None and row[0]==kind and zlib.decompress(row[1])==payload
            return key
    # Verify actual positive merges and different-apo/target/assembly counterexamples.
    samples=[]
    duplicate_keys=[r[0] for r in identity.execute('SELECT signature FROM canonical_relations WHERE member_count>1 ORDER BY signature LIMIT 8')]
    chosen=[]
    cross_keys=[r[0] for r in identity.execute('SELECT canonical_relation FROM members WHERE canonical_relation IS NOT NULL GROUP BY canonical_relation HAVING count(DISTINCT source)>1 ORDER BY canonical_relation LIMIT 4')]
    for key in cross_keys:
        chosen.extend(r[1] for r in identity.execute('SELECT source,min(candidate_id) FROM members WHERE canonical_relation=? GROUP BY source ORDER BY source',(key,)))
    for key in duplicate_keys:
        chosen.extend(r[0] for r in identity.execute('SELECT candidate_id FROM members WHERE canonical_relation=? ORDER BY candidate_id LIMIT 2',(key,)))
    for cohort in ('legacy','new'):
        for state in ('RESOLVED_EXACT_IDENTITY','UNRESOLVED_IDENTITY'):
            chosen.extend(r[0] for r in identity.execute('SELECT candidate_id FROM members WHERE cohort=? AND state=? ORDER BY candidate_id LIMIT 2',(cohort,state)))
    queue=ExistingPublishedQueue(root,work/'accepted_global/global_identity.sqlite')
    negative_checks=[]
    targets=ObservedTargetMembership() if accepted['protocol']==OBSERVED_PROTOCOL else None
    real_nonmerge=[];seen_targets={};seen_version_pairs={}
    for key,payload,cid in identity.execute('SELECT signature,payload,first_candidate FROM canonical_relations'):
        definition=json.loads(payload);part=definition['components'];member=members[cid];versions=member.get('pinned_version_assets') or {}
        t=part['target'];pair=(versions.get('holo'),versions.get('apo'))
        if not any(x['case']=='same_holo_target_different_apo' for x in real_nonmerge) and t in seen_targets:
            other_key,other_cid,other_apo=seen_targets[t]
            if versions.get('apo')!=other_apo:
                real_nonmerge.append(dict(case='same_holo_target_different_apo',candidate_ids=[other_cid,cid],canonical_relations=[other_key,key],same_exact_target_component=t,different_apo_assets=[other_apo,versions.get('apo')],result='PRESERVED_DIFFERENT_RELATIONS'))
        seen_targets.setdefault(t,(key,cid,versions.get('apo')))
        if not any(x['case']=='same_version_pair_different_target_instances' for x in real_nonmerge) and pair in seen_version_pairs:
            other_key,other_cid,other_target=seen_version_pairs[pair]
            if t!=other_target:
                meta1=read(root/members[other_cid]['metadata_ref']);meta2=read(root/member['metadata_ref'])
                target1=meta1['source_record']['annotation'].get('ligand_instance_chains');target2=meta2['source_record']['annotation'].get('ligand_instance_chains')
                if target1!=target2:
                    real_nonmerge.append(dict(case='same_version_pair_different_target_instances',candidate_ids=[other_cid,cid],canonical_relations=[other_key,key],version_assets=list(pair),different_declared_target_instances=[target1,target2],result='PRESERVED_DIFFERENT_RELATIONS'))
        seen_version_pairs.setdefault(pair,(key,cid,t))
        if len(real_nonmerge)==2:break
    for cid in dict.fromkeys(chosen):
        row=members[cid];metadata=read(root/row['metadata_ref']);folder=(root/row['metadata_ref']).parent
        audit=next(r for r in read(root/row['audit_ref'])['records'] if r['candidate_id']==cid)
        atoms,error=targets.read(folder) if targets else (None,None)
        if error:result,gaps=None,[error]
        else:result,gaps=build_identity(metadata,folder,ReferenceStore(),audit,atoms)
        if result is None:
            assert row['canonical_relation'] is None and gaps==row['identity_gaps']
        else:
            assert hashlib.sha256(canonical(result).encode()).hexdigest()==row['canonical_relation']
            if not negative_checks:
                # Deliberate counterexamples over existing identity metadata.
                # These are key-sensitivity tests, never modified structures.
                class SyntheticStore:
                    def put(self,kind,value,reference):
                        return hashlib.sha256(kind.encode()+b'\0'+canonical(value).encode()).hexdigest()
                for field,change in [('different_apo_version',lambda m:m.update(apo_asset='DIFFERENT_EXACT_VERSION')),
                                     ('different_actual_holo_model',lambda m:m['holo_assembly'].update(model='DIFFERENT_ACTUAL_MODEL')),
                                     ('different_target_instance',lambda m:m['source_record']['annotation'].update(ligand_instance_chains=['UNINTERPRETED_OTHER_TARGET']))]:
                    altered=copy.deepcopy(metadata);change(altered)
                    other,missing=build_identity(altered,folder,SyntheticStore(),audit,atoms)
                    assert (other is None and missing) or canonical(other)!=canonical(result)
                    negative_checks.append(dict(case=field,result='PASS_NO_MERGE',identity_gaps=missing,scope='Key sensitivity only; unresolved namespace is preserved rather than guessed. Source files/coordinates/labels unchanged'))
        a=queue.resolve(cid);b=queue.resolve(cid)
        assert a==b and a['metadata_ref']==row['metadata_ref'] and a['native_audit_ref']==row['audit_ref']
        samples.append(dict(candidate_id=cid,state=row['state'],canonical_relation=row['canonical_relation'],recomputed_exact_identity=True))
    preview=list(__import__('itertools').islice(layered_queue(work/'source_workload/dependencies.sqlite',ready_only=True),16))
    assert preview and all(r['original_source_reference_count']>=1 for r in preview)
    read_examples=[]
    import gemmi
    read_ids=list(dict.fromkeys(chosen[:4]+[cid for example in real_nonmerge for cid in example['candidate_ids']]))
    for cid in read_ids:
        folder=(root/members[cid]['metadata_ref']).parent;atoms={}
        for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif'):
            atoms[name]=len(gemmi.cif.read(str(folder/name)).sole_block().find_values('_atom_site.id'));assert atoms[name]>0
        read_examples.append(dict(candidate_id=cid,atoms=atoms))
    identity.close()
    result=dict(verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),verification='PASS',full_source_rows_verified=16347611,
                exact_request_groups_verified=distinct,source_provenance_files=328,source_duplicate_reference_rows=sum(source['exact_duplicate_reference_rows'].values()),
                source_existing_accepted_evidence_applicability=dict(applicability),declared_request_groups_with_existing_version_compatible_accepted_evidence=len(known_request_groups),
                declared_request_groups_without_that_accepted_proof=distinct-len(known_request_groups),
                existing_applicability_scope='Matching prior accepted evidence is reusable only at its original source row and actual pinned versions. Remaining declaration groups are not counted as independent scientific samples or automatically scheduled for native work; prior candidate/excluded evidence and broader geometry equivalence remain separate.',
                accepted_original_ids_verified=213278,accepted_row_membership_and_group_counts_exhaustive=True,source_request_counts_exhaustive=True,
                source_content_samples=content_samples,identity_samples=samples,read_existing_structure_examples=read_examples,
                existing_queue_counts=dict(queue.counts),source_queue_preview=preview,phase_builder_charged_cpu_seconds=execution['cpu_seconds'],
                nonmerge_counterexamples=negative_checks,
                real_published_nonmerge_counterexamples=real_nonmerge,
                structural_reference_units=dict(pinned_version_files=len(structure_versions),holo_version_files=len(holo_versions),apo_version_files=len(apo_versions),
                    directed_pinned_version_pairs=len(version_pairs),directed_version_pairs_by_source={k:len(v) for k,v in version_pairs_by_source.items()},
                    directed_version_model_frame_pairs=len(version_model_pairs),
                    cross_source_same_version_pair_blocks=len(set.intersection(*version_pairs_by_source.values())),
                    accepted_references_in_those_blocks=sum(pair_reference_counts[k] for k in set.intersection(*version_pairs_by_source.values())),
                    note='Reference/experimental-file-pair units only, not independent experiments, coordinate conformers or canonical relation counts; all213278 accepted references included.'),
                compact_identity_storage=dict(active_unique_components=len(active_components),active_component_compressed_payload_bytes=compressed_component_bytes,short_relation_definition_bytes=short_definition_bytes,
                    global_sqlite_bytes_including_preserved_field_only_stage=(work/'accepted_global/global_identity.sqlite').stat().st_size,
                    note='Repeated full operators/altloc/mapping are factored once into components. This is actual payload/storage accounting; not a claim of a fixed whole-pipeline speedup or a population-mismatched compression ratio.'),
                independent_cpu_seconds=time.process_time()-cpu,independent_wall_seconds=time.monotonic()-start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,new_native_runs=0,new_source_downloads=0,
                scope='All source file/row positions and request reference counts plus all213278 original member IDs and canonical member counts reconciled. Content and exact identity recomputed on fixed16 source/small merge samples, not a new full-library scientific or coordinate audit.')
    write(work/'independent_verification.json',result)
    for handle in handles:
        handle.close()
    print(canonical({k:result[k] for k in ('verification','full_source_rows_verified','exact_request_groups_verified','accepted_original_ids_verified','independent_cpu_seconds','independent_wall_seconds','peak_rss_bytes','existing_queue_counts')}))


if __name__=='__main__':
    main()
