"""Read-only population analysis of the frozen accepted Atlas component index.

Reads no raw coordinates, source Parquet, or historical production logs. Writes
only a new analysis directory. Projection keys are descriptive bookkeeping,
never new scientific equivalence or training eligibility decisions.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import datetime
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import time
import zlib


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def key(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def distribution(values):
    v = sorted(values)
    n = len(v)
    return dict(n=n, minimum=v[0], median=(v[(n-1)//2]+v[n//2])/2,
                p90_nearest_rank=v[math.ceil(.9*n)-1], maximum=v[-1],
                one=sum(x == 1 for x in v), multiple=sum(x > 1 for x in v),
                histogram=dict(sorted(Counter(v).items())))


def accession(path):
    return Path(path).name.split('_v')[0].lower()


def physical(assembly, labels):
    return sorted([assembly['instances'][label] for label in labels], key=canon)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    cpu = time.process_time()
    os.sched_setaffinity(0, {232})
    resource.setrlimit(resource.RLIMIT_CPU, (1800, 1800))
    resource.setrlimit(resource.RLIMIT_AS, (16*2**30, 16*2**30))
    index = a.work/'accepted_global/global_identity.sqlite'
    before = (index.stat().st_size, index.stat().st_mtime_ns)
    with ExitStack() as stack:
        lease = stack.enter_context(Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock').open('a+b'))
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        db = sqlite3.connect('file:'+str(index)+'?mode=ro', uri=True)
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA cache_size=-32768')
        relations = []
        wanted = defaultdict(set)
        for sig, payload, first, n in db.execute('SELECT signature,payload,first_candidate,member_count FROM canonical_relations'):
            c = json.loads(payload)['components']
            relations.append((sig, c, first, n))
            for kind, component in c.items():
                wanted[kind].add(component)
        assert len(relations) == 211313 and sum(r[3] for r in relations) == 213278
        member_assemblies = {r: set() for r in ('holo', 'apo')}
        members_by_relation = defaultdict(list)
        source_members = Counter()
        original_models = {r: Counter() for r in ('holo', 'apo')}
        with gzip.open(a.work/'accepted_global/members.jsonl.gz', 'rt') as f:
            for line in f:
                m = json.loads(line)
                source_members[m['source']] += 1
                members_by_relation[m['canonical_relation']].append(m['candidate_id'])
                for role in ('holo', 'apo'):
                    asm = m['original_assembly_representation'][role]
                    member_assemblies[role].add((m['pinned_version_assets'][role], str(asm['model']), str(asm['assembly_id'])))
                    original_models[role][str(asm['model'])] += 1
        components = {}
        progress_path = out/'progress.json'
        for i, (sig, kind, blob, example) in enumerate(db.execute('SELECT signature,kind,payload,example_ref FROM components'), 1):
            if sig not in wanted[kind]:
                continue
            d = json.loads(zlib.decompress(blob))
            if kind in ('holo_view', 'apo_view'):
                assembly = d['assembly']
                chain_residues = defaultdict(set)
                # Existing observed residue inventory only, not full SEQRES.
                if kind == 'holo_view':
                    for r in d['calculation_altloc']:
                        label, seq, auth, ins, comp = r['residue']
                        chain_residues[label].add((seq, auth, ins, comp))
                def residue_order(r):
                    try:
                        return (0, int(r[0]), r[1], r[2], r[3])
                    except (TypeError, ValueError):
                        return (1, str(r[0]), r[1], r[2], r[3])
                # Retain only sequence-like fingerprints, never long residue tables.
                fingerprints = {label: key([r[3] for r in sorted(rows, key=residue_order)])
                                for label, rows in chain_residues.items()}
                components[sig] = dict(kind=kind, file=d['version_asset'], assembly=assembly,
                                       residue_inventory_fingerprints=fingerprints,
                                       atom_count=d['observed_atom_count'], example=example)
            elif kind == 'target':
                assembly = d['holo_assembly']
                table = d['exact_observed_atom_membership']
                cols = {v:j for j,v in enumerate(table['columns'])}
                residues = set()
                physical_atoms = []
                for row in table['rows']:
                    label = row[cols['label_asym_id']]
                    instance = assembly['instances'][label]
                    residues.add((label, row[cols['label_seq_id']], row[cols['auth_seq_id']], row[cols['pdbx_PDB_ins_code']], row[cols['label_comp_id']]))
                    physical_atoms.append([instance] + [row[j] for j in range(len(row)) if j != cols['label_asym_id']])
                # Composition is explicitly not a full chemical graph identity.
                composition = sorted(Counter(r[4] for r in residues).items())
                receptor = physical(assembly, d['selected_holo_receptor_instances'])
                physical_target = dict(file=d['holo_version_asset'], model=assembly['model'],
                                       observed_atoms=sorted(physical_atoms, key=canon))
                components[sig] = dict(kind=kind, file=d['holo_version_asset'],
                    model=assembly['model'], receptor_key=key(receptor), receptor=receptor,
                    receptor_labels=d['selected_holo_receptor_instances'],
                    composition=composition, ccd=d.get('ligand_ccd'),
                    composition_key=key(composition), physical_target_key=key(physical_target),
                    target_instances=physical(assembly, d['complete_target_instances']),
                    target_residues=sorted(residues, key=canon), atom_count=d['observed_atom_count'], example=example)
            elif kind == 'correspondence':
                table = d['exact_residue_correspondence']
                cols = {v:j for j,v in enumerate(table['columns'])}
                site = set()
                for row in table['rows']:
                    if row[cols['holo_contact_4_5A']].lower() == 'true':
                        site.add(tuple(row[cols[c]] for c in ('holo_chain_instance','holo_label_seq','holo_auth_seq','holo_ins_code')))
                components[sig] = dict(kind=kind, apo_file=d['apo_version_asset'], holo_file=d['holo_version_asset'],
                    apo_labels=d['selected_apo_instances'], holo_labels=d['selected_holo_instances'],
                    site_rows=sorted(site), mapped_chains=d['mapped_chains'])
            else:
                raise ValueError(kind)
            if len(components) % 10000 == 0:
                progress_path.write_text(canon(dict(components=len(components), cpu_seconds=time.process_time()-cpu)))
        assert len(components) == sum(map(len, wanted.values()))
        print('components_decoded', len(components), 'cpu', time.process_time()-cpu, flush=True)
        # One 75MB pre-existing chain metadata table, not the 16M source rows.
        # Its release sequence is an annotation grouping, not automatically the
        # exact sequence of every historical pinned coordinate revision.
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        root = a.work.parents[1]
        sequence_path = root/'sources/PLINDER/2026-09/index/entry_chains.parquet'
        needed_entries = {accession(components[k]['file']) for k in wanted['target']}
        sequence_table = {}
        sequence_rows_seen = 0
        for batch in pq.ParquetFile(sequence_path).iter_batches(columns=['entry_pdb_id','chain_asym_id','chain_sequence','chain_sequence_noncanonical'],use_threads=False):
            sequence_rows_seen += batch.num_rows
            table = pa.Table.from_batches([batch])
            table = table.filter(pc.is_in(table['entry_pdb_id'],value_set=pa.array(sorted(needed_entries))))
            for row in table.to_pylist():
                sequence_table[(row['entry_pdb_id'],row['chain_asym_id'])] = row['chain_sequence_noncanonical']
        holo = defaultdict(lambda: dict(apo=set(), frames=set(), views=set(), targets=set(), physical_targets=set(),
                                       compositions=set(), receptors=set(), sites=set(), empty_sites=0,
                                       apo_views=set(), apo_selected=set(), relations=0, members=0, sources=set(), examples=[]))
        groups = {k: defaultdict(lambda: dict(apo=set(), av=set(), relations=0, members=0))
                  for k in ('file','receptor','contact_site','physical_target','strict_target')}
        hierarchy = [set() for _ in range(10)]
        filepairs = set()
        framepairs = set()
        selected_apo_all = set()
        cross_sequence = defaultdict(set)
        cross_sequence_composition = defaultdict(set)
        chain_fingerprints = defaultdict(set)
        holo_model_frames = set()
        apo_model_frames = set()
        mapping_per_filepair = defaultdict(set)
        missing_residue_inventory = []
        release_sequence_groups = defaultdict(set)
        release_sequence_composition_groups = defaultdict(set)
        release_sequence_missing = set()
        relation_rows = []
        for sig, c, first, n in relations:
            hv, av, t, corr = [components[c[k]] for k in ('holo_view','apo_view','target','correspondence')]
            hf, af, hm, am = hv['file'], av['file'], hv['assembly']['model'], av['assembly']['model']
            assert hf == t['file'] == corr['holo_file'] and af == corr['apo_file']
            receptor = (hf, hm, t['receptor_key'])
            selected_apo = key(physical(av['assembly'], corr['apo_labels']))
            selected_apo_all.add((af, am, selected_apo))
            seqs = [sequence_table.get((accession(hf),r['source_asym_id'])) for r in t['receptor']]
            if all(isinstance(s,str) and s.strip() for s in seqs):
                # Remove layout whitespace only; preserve modified-residue tokens.
                seq_key = key(sorted(''.join(s.split()) for s in seqs))
                release_sequence_groups[seq_key].add(hf)
                release_sequence_composition_groups[(seq_key,t['composition_key'])].add(hf)
            else:
                release_sequence_missing.add(hf)
            contact_rows = []
            for label, seq, auth, ins in corr['site_rows']:
                contact_rows.append([hv['assembly']['instances'][label], seq, auth, ins])
            site_key = key(sorted(contact_rows,key=canon)) if contact_rows else None
            site = (receptor, site_key)
            h = holo[hf]
            for k,v in [('apo',af),('frames',(hm,am)),('views',c['holo_view']),('targets',c['target']),
                        ('physical_targets',t['physical_target_key']),('compositions',t['composition_key']),
                        ('receptors',receptor),('apo_views',c['apo_view']),('apo_selected',(af,am,selected_apo))]:
                h[k].add(v)
            if site_key:
                h['sites'].add(site)
            else:
                h['empty_sites'] += 1
            h['relations'] += 1
            h['members'] += n
            h['sources'].add(first.split('::')[0])
            if len(h['examples']) < 6:
                h['examples'].append(first)
            for kind, group in [('file',hf), ('receptor',receptor), ('physical_target',(hf,t['physical_target_key'])),
                                ('strict_target',c['target'])] + ([('contact_site',site)] if site_key else []):
                g = groups[kind][group]
                g['apo'].add(af)
                g['av'].add(c['apo_view'])
                g['relations'] += 1
                g['members'] += n
            nested = [hf, hm, t['receptor_key'], t['composition_key'], t['physical_target_key'],
                      c['target'], af, (am,selected_apo), c['apo_view'], sig]
            for j in range(len(nested)):
                hierarchy[j].add(tuple(nested[:j+1]))
            filepairs.add((hf,af))
            framepairs.add((hf,hm,af,am))
            holo_model_frames.add((hf,hm))
            apo_model_frames.add((af,am))
            mapping_per_filepair[(hf,af)].add(c['correspondence'])
            fps = hv['residue_inventory_fingerprints']
            absent = [label for label in t['receptor_labels'] if label not in fps]
            if absent:
                missing_residue_inventory.append(dict(candidate=first, holo=hf, view=c['holo_view'], missing_labels=absent))
            else:
                selected_fps = tuple(sorted(fps[label] for label in t['receptor_labels']))
                cross_sequence[selected_fps].add(hf)
                cross_sequence_composition[(selected_fps,t['composition_key'])].add(hf)
                for fp in selected_fps:
                    chain_fingerprints[fp].add(hf)
            relation_rows.append(dict(signature=sig, candidate=first, members=n, holo=hf, apo=af,
                hm=hm, am=am, receptor=t['receptor_key'], composition=t['composition_key'],
                target=t['physical_target_key'], strict_target=c['target'], holo_view=c['holo_view'],
                apo_view=c['apo_view'], apo_selected=selected_apo, correspondence=c['correspondence'], site=site_key))
        hfset, afset = set(holo), {f for f,m in apo_model_frames}
        def compact_hf(hf):
            h = holo[hf]
            return dict(holo=hf, accession=accession(hf),
                **{k:len(v) if isinstance(v,set) else v for k,v in h.items()})
        by_holo = sorted([compact_hf(hf) for hf in holo], key=lambda x:(-x['relations'],x['holo']))
        for kind, data in groups.items():
            with gzip.open(out/(kind+'_groups.jsonl.gz'),'wt') as f:
                for group,g in sorted(data.items(),key=lambda x:canon(x[0])):
                    f.write(canon(dict(group=group,apo_files=len(g['apo']),apo_views=len(g['av']),
                                       relations=g['relations'],members=g['members']))+'\n')
        with gzip.open(out/'relation_projections.jsonl.gz','wt') as f:
            for row in relation_rows:
                f.write(canon(row)+'\n')
        with gzip.open(out/'holo_summary.jsonl.gz','wt') as f:
            for row in by_holo:
                f.write(canon(row)+'\n')
        by_accession = {r:defaultdict(set) for r in ('holo','apo')}
        for role, assets in [('holo',hfset),('apo',afset)]:
            for asset in assets:
                by_accession[role][accession(asset)].add(asset)
        seq_examples = sorted([(len(files),fp,sorted(files)) for fp,files in cross_sequence_composition.items() if len(files)>1],reverse=True)[:10]
        summary = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            accepted_members=sum(source_members.values()), canonical_relations=len(relations),
            redundant_source_references=sum(r[3]-1 for r in relations), source_members=dict(source_members),
            unique_files=dict(holo=len(hfset),apo=len(afset),union=len(hfset|afset),both_roles=len(hfset&afset)),
            accessions={r:dict(unique=len(d),multiple_revision_accessions=sum(len(s)>1 for s in d.values()),
                              examples={k:sorted(v) for k,v in d.items() if len(v)>1}) for r,d in by_accession.items()},
            model_frames=dict(holo=len(holo_model_frames),apo=len(apo_model_frames),
                              holo_model_values=sorted({m for f,m in holo_model_frames}),apo_model_values=sorted({m for f,m in apo_model_frames})),
            declared_assembly_frames={r:len(s) for r,s in member_assemblies.items()},
            components={k:len(s) for k,s in wanted.items()}, file_pairs=len(filepairs),model_frame_pairs=len(framepairs),
            selected_apo_instance_sets=len(selected_apo_all),
            apo_files_per_group={k:distribution(len(g['apo']) for g in data.values()) for k,data in groups.items()},
            relations_per_holo=distribution(h['relations'] for h in holo.values()),
            holo_dimensions={k:distribution(len(h[k]) for h in holo.values()) for k in ('receptors','sites','physical_targets','targets','compositions','apo_views','apo_selected')},
            missing_contact_footprint_relations=sum(h['empty_sites'] for h in holo.values()),
            nested_projection_counts=[len(s) for s in hierarchy],
            nested_projection_names=['holo_file','model','selected_receptor_raw_instances','observed_residue_composition_NOT_graph',
                'physical_observed_target_atoms','full_target_context_component','apo_file','apo_model_selected_instances','full_apo_view','strict_relation'],
            nested_projection_increments=[len(hierarchy[0])]+[len(hierarchy[i])-len(hierarchy[i-1]) for i in range(1,len(hierarchy))],
            correspondence_per_file_pair=distribution(len(s) for s in mapping_per_filepair.values()),
            observed_residue_inventory_groups=dict(receptor_chain_multisets=len(cross_sequence),
                missing_inventory_relations=len(missing_residue_inventory),missing_inventory_examples=missing_residue_inventory[:8],
                groups_spanning_holo_files=sum(len(s)>1 for s in cross_sequence.values()),
                covered_holo_files=len(set().union(*(s for s in cross_sequence.values() if len(s)>1))),
                receptor_inventory_plus_target_composition_groups=len(cross_sequence_composition),
                such_groups_spanning_holo_files=sum(len(s)>1 for s in cross_sequence_composition.values()),
                such_covered_holo_files=len(set().union(*(s for s in cross_sequence_composition.values() if len(s)>1))),
                individual_chain_inventory_fingerprints=len(chain_fingerprints),examples=seq_examples,
                warning='Observed residue-name inventory from prior altloc bookkeeping, not complete sequence/SEQRES, chemical graph identity, coordinate/conformation or independent deposition equivalence.'),
            cached_release_sequence_groups=dict(source=str(sequence_path),source_bytes=sequence_path.stat().st_size,
                table_rows_projected=sequence_rows_seen,selected_chain_rows=len(sequence_table),
                receptor_sequence_multisets=len(release_sequence_groups),
                groups_spanning_files=sum(len(s)>1 for s in release_sequence_groups.values()),
                files_in_multifile_groups=len(set().union(*(s for s in release_sequence_groups.values() if len(s)>1))),
                missing_sequence_holo_files=len(release_sequence_missing),
                sequence_plus_composition_groups=len(release_sequence_composition_groups),
                such_groups_spanning_files=sum(len(s)>1 for s in release_sequence_composition_groups.values()),
                such_files_in_multifile_groups=len(set().union(*(s for s in release_sequence_composition_groups.values() if len(s)>1))),
                examples=sorted([(len(s),sorted(s)) for s in release_sequence_composition_groups.values() if len(s)>1],reverse=True)[:8],
                warning='Exact sequence-string grouping in cached 2026-09 metadata, preserving modification tokens and chain multiplicity. Not pinned-revision-verified, not a coordinate cluster, not a ligand graph identity or independent-experiment count.'),
            top_holos=by_holo[:12],
            high_instance_low_apo=sorted([r for r in by_holo if r['apo']<=3],key=lambda x:-x['relations'])[:8],
            index_unchanged=before==(index.stat().st_size,index.stat().st_mtime_ns),
            native_runs=0,raw_coordinate_reads=0,source_parquet_reads=0,label_changes=0,
            process_cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert summary['index_unchanged']
        assert (len(hfset),len(afset),len(hfset|afset)) == (9726,11961,21216)
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        # Compact representative index; selected original metadata are read separately.
        chosen={r['holo'] for r in by_holo[:3]+summary['high_instance_low_apo'][:3]}
        examples=[r for r in relation_rows if r['holo'] in chosen or r['candidate'].startswith('PLINDER::1x9p')]
        (out/'case_relation_projections.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
        db.close()
    print(canon({k:summary[k] for k in ['accepted_members','canonical_relations','unique_files','accessions',
        'model_frames','declared_assembly_frames','components','file_pairs','model_frame_pairs',
        'nested_projection_counts','process_cpu_seconds','wall_seconds','peak_rss_bytes']}),flush=True)


if __name__ == '__main__':
    main()
