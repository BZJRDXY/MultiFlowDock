"""Publish a bounded access/evidence supplement, without scientific relabelling.

The parent scientific release and its indices are referenced, never replaced.
This publisher only consumes completed task receipts, not coordinate content.
"""
import collections
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tarfile
import time


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    root, work, release = map(Path, sys.argv[1:])
    started = time.process_time()
    with (work/'task.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = Path(read(work/'task_config.json')['parent_release'])
        counts = read(parent/'final_verification.json')['counts']
        assert counts == {'可收录':179530, '候选待确认':114376, '明确不符合':6094}
        reps = read(work/'representatives32/completion.json')
        gaps = read(work/'native_gap_diagnosis.json')
        mixed = read(work/'mixed_contacts2.json')
        comparison = read(work/'connection_comparison.json')
        assert reps['processed'] == 32 and gaps['native_relation_audits'] == 235
        assert all(x['equal'] for x in comparison['parity'])
        assert gaps['scientific_updates'] == 0 and reps['source_http_downloads'] == 0
        release.mkdir(exist_ok=False)
        # The scientific overlay is explicitly empty. Evidence has its own namespace.
        (release/'relation_overlay.jsonl').touch(exist_ok=False)
        evidence = collections.defaultdict(list)
        for x in gaps['records']:
            evidence[x['candidate_id']].append(dict(kind='native_identity_sequence_diagnostic',
                reason=x['reason'], reference=str((work/'native_gap_diagnosis.json').relative_to(root))))
        for x in reps['details']:
            refs = {k:x[k] for k in ('current_metadata','current_assessment','current_audit')}
            assert all((root/p).is_file() for p in refs.values())
            evidence[x['candidate_id']].append(dict(kind='representative_replay',
                extraction_error=x['extraction_error'], replay_result=x['after'],
                refs=refs, reference=str((work/'representatives32/completion.json').relative_to(root))))
        for x in mixed['details']:
            evidence[x['candidate_id']].append(dict(kind='mixed_contact_identity_only',
                reference=str((work/'mixed_contacts2.json').relative_to(root))))
        current={}
        wanted=set(evidence)
        with (parent/'asset_relation_index.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['candidate_id'] in wanted:current[row['candidate_id']]=row['collection_status']
        control_ids=wanted-set(current)
        controls=[x for x in reps['details'] if x['candidate_id'] in control_ids]
        # The293906 working index intentionally omits6094 definite exclusions.
        # Keep their controls separate; do not reinsert them into that population.
        assert len(controls)==len(control_ids)==4
        for x in controls:
            original=next(a for a in read(root/x['original_assessment'])['records']
                if a['candidate_id']==x['candidate_id'])
            assert original['collection_status']==x['after']=='明确不符合'
        assert all(current[x['candidate_id']]==x['after'] for x in reps['details']
            if x['candidate_id'] in current)
        assert all(current[x['candidate_id']]=='候选待确认' for x in gaps['records'])
        write(release/'excluded_controls.json',dict(records=controls,
            scope='4 original definite-exclusion controls, absent from293906 working index;not appended to scientific population'))
        with (release/'candidate_evidence_overlay.jsonl').open('x') as f:
            for cid, entries in sorted(evidence.items()):
                if cid not in current:continue
                f.write(json.dumps(dict(candidate_id=cid, scientific_assessment_replaced=False,
                    evidence=entries), ensure_ascii=False)+'\n')
        priority = read(work/'priority_current.json')
        # CSV is only a view of completed current-state diagnosis; overlapping axes.
        with (release/'priority_table.csv').open('x', newline='') as f:
            names = ['axis','relations','exact_source_dependency_keys','source_scoped_holo_target_groups',
                'source_scopes','ccd_count','action_boundary','measured_cost_reference']
            writer = csv.DictWriter(f, fieldnames=names); writer.writeheader()
            for x in priority['rows']:
                row = dict(x); row['source_scopes'] = json.dumps(row['source_scopes'],sort_keys=True)
                row['action_boundary'] = 'Existing evidence only; UNKNOWN retained. Source keys do not prove a shared repair.'
                row['measured_cost_reference'] = 'No representative whole-axis cost measured'
                if 'SEQRES_' in x['axis'] or 'AUTHOR_INSTANCE' in x['axis']:
                    row['action_boundary'] = '235 native-fact audits:165 microheterogeneity,70 source/native CCD mismatch;0 relabels'
                    row['measured_cost_reference'] = 'native_gap_exit.json:7.280222 child CPU seconds;89 version assets'
                elif 'TARGET_PROTEIN_CONTACT' in x['axis']:
                    row['action_boundary'] = '2 fixed ion/RNA controls;not a protein-docking admission or evidence for all945 groups'
                    row['measured_cost_reference'] = 'mixed_exit.json:5.776734 child CPU seconds'
                writer.writerow(row)
        selected = ['task_config.json','priority_current.json','representatives32.json',
            'representatives32_v2.json','cache8.json','native_gap_selection.json','native_gap_diagnosis.json',
            'mixed_contacts2.json','connection_comparison.json','audit/access_audit.json',
            'audit/access_examples64.json','audit/completion.json','representatives32/completion.json',
            'audit_exit.json','representatives_exit.json','connection_exit.json','native_gap_exit.json','mixed_exit.json',
            'cache_safety_checks.json']
        for rel in selected:
            dest=release/'evidence'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(work/rel,dest)
        # Preserve exact executed recipes; small Python sources only, no environments.
        (release/'recipe').mkdir()
        for p in sorted((work/'recipe').glob('*.py')):
            shutil.copyfile(p,release/'recipe'/p.name)
        example=read(work/'audit/access_examples64.json')[0]
        fields=['raw','observed_assets','receptor_scope','chain_mapping','chemistry','coordinate_contract',
            'environment_export_scope','declared_target_instances','declared_target_ccd']
        samples=read(work/'audit/access_examples64.json')
        coverage={k:sum(x.get(k) not in (None,{},[]) for x in samples) for k in fields}
        flags={k:sum(x['flags'].get(k) not in (None,{},[]) for x in samples) for k in example['flags']}
        exits=[read(work/name) for name in ['audit_exit.json','representatives_exit.json',
            'connection_exit.json','native_gap_exit.json','mixed_exit.json']]
        assert all(x['rc']==0 for x in exits)
        measured=sum(x['child_cpu'] for x in exits)+priority['cpu_seconds']
        # Explicit conservative reserve includes preparation/read-only analysis,
        # local/server checks, publication, documentation, transfer and final audit.
        reserve=1800.0
        cpu_bound=measured+reserve
        assert cpu_bound<14400
        ids=set(x['candidate_id'] for x in gaps['records'])
        ids.update(x['candidate_id'] for x in reps['details'])
        ids.update(x['candidate_id'] for x in mixed['details'])
        ids.update(x['candidate_id'] for x in read(work/'cache8.json')['records'])
        averages={}
        for arm in ('A','B'):
            branches=[x for x in comparison['branches'] if x['branch'].startswith('connection_'+arm)]
            averages[arm]={k:sum(sum(b[s][k] for s in ('prefilter','extract'))for b in branches)/len(branches)
                for k in ('cpu_seconds','wall_seconds')}
        complete=dict(published_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            release_kind='ACCESS_AND_EVIDENCE_SUPPLEMENT_NOT_NEW_SCIENTIFIC_POPULATION',
            parent_release=str(parent.relative_to(root)), parent_dependency='Required, including its own parent; indices remain there',
            scientific_counts_unchanged=counts, scientific_overlay_rows=0, new_collectable_relations=0,
            diagnostic_evidence_candidate_ids=len(current), excluded_controls=4, native_fact_relations=235,
            replay_outcomes=dict(reps['outcomes']), working_index_representatives_compared=28,
            representative_status_changes_vs_current_release=0,
            scientific_label_changes=0, new_source_ids=0, native_relation_execution_accounting=333,
            execution_units={'representative_extractions':32,'benchmark_prefilter':32,
                'benchmark_extractions':32,'shared_native_fact_relations':235,'mixed_contact_diagnostics':2},
            unique_relation_ids_touched=len(ids),sample_field_presence64=coverage,sample_flag_presence64=flags,
            semantics_caution='Presence is not scientific completeness. No full accepted-population semantic re-audit. Nullable/unresolved fields remain unknown.',
            cache_equivalence=all(x['equal'] for x in comparison['parity']), cache_default_enabled=False,
            cache_cpu_averages=averages, cache_decision='No measured total speedup;retain opt-in only. No parse/IO reduction.',
            measured_stage_cpu_seconds=measured,conservative_other_cpu_seconds=reserve,
            conservative_total_cpu_seconds=cpu_bound, budget_cpu_seconds=14400,
            peak_stage_rss_bytes=max(x['maxrss_kib']*1024 for x in exits),
            no_new_download_pt_gpu_training=True,
            rollback='Ignore this supplement;consume original parent release unchanged')
        write(release/'release_complete.json',complete)
        (release/'ACCESS.md').write_text('''# Existing Atlas access and diagnostic supplement

Scientific release remains `offline_existing_assets_resume_20261019_1640`.
This supplement has no scientific population changes. Parent index references,
native coordinates, prior assessments and original source declarations remain
authoritative. `candidate_evidence_overlay.jsonl` adds diagnostics by candidate ID;
it never replaces collection/occupancy assessments. Empty relation_overlay.jsonl
means zero scientific overrides. Do not concatenate the parent population again.

Per-relation access from the server (replace ID literally with an indexed ID):
```bash
python recipe/audit_existing_access.py --root /data/exp/users/wuzheyu/datasets/raw/Experimental_ApoHolo_Atlas --release /data/exp/users/wuzheyu/datasets/raw/Experimental_ApoHolo_Atlas/releases/offline_existing_assets_resume_20261019_1640 --candidate-id 'ID'
```
The resolver returns version/model/assembly/operators, receptor mapping,
observed apo/holo/complete-target references and available chemistry/site flags.
It does not invent missing flags or infer a globally unique biological object.
All accepted reference paths were checked; semantic metadata was sampled on64
fixed IDs only. The local review package contains small evidence/recipes, not all
native coordinate assets. Server dataset references are required for retrieval.

Priority axes overlap. Source dependency keys are declared dependencies, not proof
that one result repairs every relation.26151 material/statement gaps in199 groups
remain held.235 native-fact diagnoses explain165 microheterogeneity cases and70
source/native target disagreements, without choosing monomers or renaming targets.
Two mixed controls show RNA contacts, not a new protein-docking population.

Cache A0/B0/A1/B1 uses fixed8 records per arm. Scientific fields, native files,
UNKNOWN and failures match. Alignment calls24→9, parse calls22→22; total CPU did
not improve. This optional pure-sequence cache is not promoted as default.
28 working-index representative outcomes agree with the current parent:8 already
accepted,20 candidates.4 exclusion controls agree with their original assessments
and remain separate from the working index. They are not8 new acceptances.
No production/download/automatic continuation is authorized by this supplement.
''',encoding='utf-8')
        manifest={str(p.relative_to(release)):dict(bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(release.rglob('*')) if p.is_file()}
        write(release/'payload_manifest.json',manifest)
        # End only after publication lock is released; separate final onsite receipt
        # follows and is not falsely claimed here.
    write(release/'publication_receipt.json',dict(cpu_seconds=time.process_time()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        task_lock_released=True))
    archive=release/'review_package.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for p in sorted(release.rglob('*')):
            if p.is_file() and p!=archive:t.add(p,arcname=str(p.relative_to(release)))
    with tarfile.open(archive,'r:gz') as t:
        for m in t.getmembers():
            if m.isfile():
                data=t.extractfile(m).read()
                if m.name in manifest:assert hashlib.sha256(data).hexdigest()==manifest[m.name]['sha256']
    write(release/'package_receipt.json',dict(sha256=sha(archive),bytes=archive.stat().st_size,
        payload_members=len(manifest),tar_members=len(tarfile.open(archive).getmembers()),
        server_crc_and_payload_hash=True))
    print(json.dumps(complete,ensure_ascii=False))


if __name__=='__main__':
    main()
