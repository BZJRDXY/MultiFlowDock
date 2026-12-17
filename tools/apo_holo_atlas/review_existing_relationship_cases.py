"""Bounded original-metadata examples and independent aggregation checks."""
from collections import Counter, defaultdict
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import sys
import time
import zlib


def main(work, analysis):
    for name in ('detailed_cases.json','supplement.json'):
        if (analysis/name).exists():
            raise FileExistsError('Preserve existing analysis evidence: '+name)
    cpu=time.process_time()
    os.sched_setaffinity(0,{232})
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30))
    root=work.parents[1]
    db=sqlite3.connect('file:'+str(work/'accepted_global/global_identity.sqlite')+'?mode=ro',uri=True)
    db.execute('PRAGMA query_only=ON')
    rows=[]
    with gzip.open(analysis/'relation_projections.jsonl.gz','rt') as f:
        for line in f: rows.append(json.loads(line))
    summary=json.loads((analysis/'summary.json').read_text())
    assert len(rows)==db.execute('SELECT count(*) FROM canonical_relations').fetchone()[0]==211313
    assert sum(r['members'] for r in rows)==db.execute('SELECT count(*) FROM members').fetchone()[0]==213278
    assert len({r['signature'] for r in rows})==len(rows)
    assert len({(r['holo'],r['apo']) for r in rows})==75056
    target_ids={r['strict_target'] for r in rows}
    target={}
    for sig,kind,blob in db.execute("SELECT signature,kind,payload FROM components WHERE kind='target'"):
        if sig not in target_ids:continue
        d=json.loads(zlib.decompress(blob));table=d['exact_observed_atom_membership'];ix={c:i for i,c in enumerate(table['columns'])}
        residues=sorted({tuple(row[ix[c]] for c in ('label_asym_id','label_seq_id','auth_seq_id','pdbx_PDB_ins_code','label_comp_id')) for row in table['rows']},key=str)
        comp=tuple(sorted(Counter(r[4] for r in residues).items()))
        target[sig]=dict(ccd=d['ligand_ccd'],composition=comp,residues=residues,
            selected_holo=d['selected_holo_receptor_instances'],assembly=d['holo_assembly'],
            target_instances=d['complete_target_instances'])
    assert len(target)==30606
    compositions=Counter();comp_targets=Counter()
    for t in target.values():comp_targets[tuple(t['composition'])]+=1
    for r in rows:compositions[tuple(target[r['strict_target']]['composition'])]+=1
    cases={}
    for entry in ['7rq9','5rfb','1x9p','1x9t','2d32','1crr','1a42','1bn1']:
        sub=[r for r in rows if Path(r['holo']).name.startswith(entry+'_')]
        if not sub:continue
        selected=[];apo=defaultdict(list)
        for r in sub:apo[r['apo']].append(r)
        selected.extend(sub[:2])
        for af,rs in sorted(apo.items())[:3]:selected.append(rs[0])
        multi=next((rs for af,rs in sorted(apo.items()) if len({r['apo_selected'] for r in rs})>1),[])
        if multi:
            avs={}
            for r in multi:avs.setdefault(r['apo_selected'],r)
            selected.extend(list(avs.values())[:3])
        comps={};targets={}
        for r in sub:
            comps.setdefault(r['composition'],r)
            targets.setdefault(r['target'],r)
        selected.extend(comps.values());selected.extend(list(targets.values())[:3])
        details=[]
        for r in {r['signature']:r for r in selected}.values():
            meta_ref=db.execute('SELECT metadata_ref FROM members WHERE candidate_id=?',(r['candidate'],)).fetchone()[0]
            m=json.loads((root/meta_ref).read_text());sr=m['source_record'];t=target[r['strict_target']]
            details.append(dict(projection=r,metadata_ref=meta_ref,
                annotation=sr.get('annotation'),link=sr.get('link'),
                assembly_ids={role:m[role+'_assembly']['assembly_id'] for role in ('holo','apo')},
                observed_target_composition=t['composition'],observed_target_residues=t['residues'],
                target_raw_instances=[t['assembly']['instances'][label] for label in t['target_instances']],
                holo_receptor_raw_instances=[t['assembly']['instances'][label] for label in t['selected_holo']],
                chain_mapping=m.get('chain_mapping'),chemistry=m.get('chemistry'),
                scientific_state={k:m.get(k) for k in ('status','site_occupancy_status','relation_type','evidence_scope','authority','protein_contact_chains_4_5A','site_mapping_evidence')}))
        duplicate=None
        for r in sub:
            if r['members']>1:
                duplicate=dict(signature=r['signature'],members=db.execute('SELECT candidate_id FROM members WHERE canonical_relation=?',(r['signature'],)).fetchall())
                # members has no relation index: one bounded full 213K metadata scan per selected case.
                break
        cases[entry]=dict(canonical_relations=len(sub),source_members=sum(r['members'] for r in sub),
            apo_files=len(apo),apo_views=len({r['apo_view'] for r in sub}),
            selected_receptors=len({r['receptor'] for r in sub}),
            physical_targets=len({r['target'] for r in sub}),full_target_contexts=len({r['strict_target'] for r in sub}),
            target_context_apo_file_pairs=len({(r['strict_target'],r['apo']) for r in sub}),
            target_compositions=sorted({tuple(target[r['strict_target']]['composition']) for r in sub},key=str),
            target_composition_relations=[dict(composition=c,count=sum(tuple(target[r['strict_target']]['composition'])==c for r in sub)) for c in sorted({tuple(target[r['strict_target']]['composition']) for r in sub},key=str)],
            largest_apo_file_expansions=[dict(apo=af,relations=len(rs),selected_apo=len({r['apo_selected'] for r in rs})) for af,rs in sorted(apo.items(),key=lambda x:-len(x[1]))[:5]],
            example_details=details,exact_duplicate_example=duplicate)
    holo_counts=Counter(r['holo'] for r in rows)
    receptor_target_apo={(r['holo'],r['hm'],r['receptor'],r['target'],r['apo']) for r in rows}
    physical_target_apo={(r['holo'],r['target'],r['apo']) for r in rows}
    supplement=dict(verification='PASS',independent_count_checks=True,
        grouping_files_and_members_unchanged=True,
        self_file_pairs=len({(r['holo'],r['apo']) for r in rows if r['holo']==r['apo']}),
        global_observed_residue_compositions=len(compositions),
        physical_target_apo_file_pairs=len(physical_target_apo),
        receptor_physical_target_apo_file_pairs=len(receptor_target_apo),
        top_compositions=[dict(composition=c,relations=n,target_contexts=comp_targets[c]) for c,n in compositions.most_common(20)],
        concentration=[dict(top_holos=n,relations=sum(v for k,v in holo_counts.most_common(n))) for n in (1,2,10,100)],
        source_canonical=dict(Counter(r['candidate'].split('::')[0] for r in rows)),
        source_reference_duplicate_counts={source:sum(r['members']-1 for r in rows if r['candidate'].split('::')[0]==source) for source in ('AHoJ','PLINDER')},
        cpu_seconds=time.process_time()-cpu,raw_coordinate_reads=0,new_native_runs=0)
    (analysis/'detailed_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
    (analysis/'supplement.json').write_text(json.dumps(supplement,ensure_ascii=False,indent=2))
    print(json.dumps(supplement,ensure_ascii=False))
    print('cases',[(k,v['canonical_relations'],len(v['example_details'])) for k,v in cases.items()])
    db.close()


if __name__=='__main__':
    with Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock').open('a+b') as lease:
        fcntl.flock(lease,fcntl.LOCK_SH|fcntl.LOCK_NB)
        main(Path(sys.argv[1]),Path(sys.argv[2]))
