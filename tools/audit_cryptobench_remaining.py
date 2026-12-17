#!/usr/bin/env python3
"""Read-only classification of remaining CryptoBench relations, both recovery lanes.

Writes a new durable audit directory, never modifies inputs or publishes PT.
Assembly checks compare identity coverage per generator vs per whole assembly.
Connection records are classified, not removed or treated as chemical bonds.
"""
import argparse
from collections import Counter
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import shutil

import gemmi
import numpy as np


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def identity_assembly_coverage(structure, authors):
    old, whole, details = [], [], []
    if len(structure) != 1:
        return dict(single_model=False, per_generator=[], per_assembly=[], details=[])
    for assembly in structure.assemblies:
        union, generators = set(), []
        for gen in assembly.generators:
            identity = any(np.allclose(np.asarray(op.transform.mat), np.eye(3), rtol=0, atol=1e-8)
                           and np.allclose(list(op.transform.vec), [0, 0, 0], rtol=0, atol=1e-8)
                           for op in gen.operators)
            covered = set(gen.chains)
            covered.update(c.name for c in structure[0] if any(r.subchain in gen.subchains for r in c))
            generators.append(dict(identity=identity, covered=sorted(covered)))
            if identity:
                union.update(covered)
                if authors <= covered:
                    old.append(assembly.name)
        if authors <= union:
            whole.append(assembly.name)
        details.append(dict(assembly=assembly.name, generators=generators, identity_union=sorted(union)))
    return dict(single_model=True, per_generator=sorted(set(old)), per_assembly=sorted(set(whole)), details=details)


def address(partner):
    return dict(chain=partner.chain_name, seqid=str(partner.res_id.seqid),
                resname=partner.res_id.name, atom=partner.atom_name, altloc=partner.altloc)


def connection_review(structure, row):
    records = []
    for conn in structure.connections:
        partners = [conn.partner1, conn.partner2]
        broad = [i for i, p in enumerate(partners) if p.chain_name == row['ligand_chain']
                 and str(p.res_id.seqid) == str(row['ligand_index'])]
        if not broad:
            continue
        exact = [i for i in broad if partners[i].res_id.name == row['ligand']]
        other_entities = []
        for i in exact:
            p = partners[1-i]
            found = [r for c in structure[0] if c.name == p.chain_name for r in c
                     if r.seqid == p.res_id.seqid and r.name == p.res_id.name]
            other_entities.extend(sorted({str(r.entity_type) for r in found}) or ['UNRESOLVED'])
        records.append(dict(name=conn.name, type=str(conn.type), broad_hits=len(broad), exact_hits=len(exact),
                            intra_target=len(exact) == 2, partners=list(map(address, partners)),
                            other_entities=other_entities))
    types = sorted({r['type'] for r in records if r['exact_hits']})
    categories = []
    if any(not r['exact_hits'] for r in records): categories.append('COARSE_RESIDUE_ID_COLLISION')
    for r in records:
        if not r['exact_hits']: continue
        if r['intra_target']: categories.append('INTRA_TARGET_RECORD_REVIEW')
        elif r['type'] == 'ConnectionType.MetalC': categories.append('METAL_COORDINATION_REQUIRES_ENVIRONMENT')
        elif r['type'] == 'ConnectionType.Hydrog': categories.append('NONCOVALENT_HYDROGEN_RECORD')
        elif r['type'] == 'ConnectionType.Covale':
            categories.append('COVALENT_TO_' + '+'.join(r['other_entities']))
        else: categories.append('OTHER_CONNECTION_TYPE_REVIEW')
    return dict(types=types, categories=sorted(set(categories)), records=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(Path('/data/exp/users/wuzheyu/datasets/cache')):
        raise ValueError('DURABLE_DATASET_AUDIT_PATH_REQUIRED')
    output.mkdir(exist_ok=False)
    shutil.copy2(__file__, output / Path(__file__).name)
    rows = {r['sample_id']: r for r in jsonl(args.root[0]/'preparation/all_relations.jsonl')}
    accepted, latest = set(), {}
    for root in args.root:
        for f in root.glob('folds/*/pt_v2/samples/*/artifact_manifest.json'):
            # Only published roots contribute to accepted inventory.
            if (f.parents[2]/'root_manifest.json').is_file():
                accepted.add(json.loads(f.read_text())['raw_sample_id'])
        for r in jsonl(root/'preparation/preparation_attempts.jsonl'): latest[r['sample_id']] = r

    @lru_cache(maxsize=12)
    def structure(pdb):
        for root in args.root:
            path = root/'preparation/cif'/f'{pdb.lower()}.cif'
            if path.is_file(): return gemmi.read_structure(str(path))
        raise FileNotFoundError(pdb)

    counter, connections, hard, assembly_rescue, ccd_groups = Counter(), Counter(), [], [], {}
    with (output/'relations.jsonl').open('x') as stream:
        for n, sid in enumerate(sorted(rows.keys()-accepted), 1):
            row, previous = rows[sid], latest[sid]
            reason = previous.get('reason', 'PREPARED_BUT_PT_EXCLUDED_OR_UNSUPPORTED')
            item = dict(sample_id=sid, previous_reason=reason, previous_error=previous.get('error'),
                        ligand=row['ligand'], official_fold=row['official_fold'], pRMSD=row['pRMSD'],
                        apo_pdb_id=row['apo_pdb_id'], holo_pdb_id=row['holo_pdb_id'])
            counter[reason] += 1
            ccd_groups.setdefault(row['ligand'], Counter())[reason] += 1
            try:
                if reason in ('DEPOSITED_LIGAND_LINK_REQUIRES_REVIEW','NEAR_LIGAND_METAL_REQUIRES_REVIEW'):
                    review = connection_review(structure(row['holo_pdb_id']), row)
                    item['connection_review'] = review
                    connections.update(review['categories'])
                if reason in ('MULTICHAIN_NATIVE_ASSEMBLY_EVIDENCE_MISSING','OFFICIAL_CHAIN_PAIR_NONBIJECTIVE'):
                    for state in ('apo','holo'):
                        authors = {s.rsplit('_',1)[0] for s in row[state+'_pocket_selection']}
                        item[state+'_assembly'] = identity_assembly_coverage(structure(row[state+'_pdb_id']), authors)
                    if reason == 'MULTICHAIN_NATIVE_ASSEMBLY_EVIDENCE_MISSING' and all(
                        item[s+'_assembly']['per_assembly'] for s in ('apo','holo')):
                        assembly_rescue.append(sid)
                if reason in ('OFFICIAL_CHAIN_PAIR_NONBIJECTIVE','OFFICIAL_POCKET_PT_MAPPING_DISAGREES'):
                    pairs = Counter((a.rsplit('_',1)[0],h.rsplit('_',1)[0]) for a,h in
                                    zip(row['apo_pocket_selection'],row['holo_pocket_selection']))
                    item['zipped_chain_pairs'] = [{'apo':a,'holo':h,'n':v} for (a,h),v in pairs.items()]
                    item['official_record'] = row
            except Exception as exc:
                item['audit_error'] = f'{type(exc).__name__}:{exc}'
            if float(row['pRMSD']) >= 6: hard.append(item)
            stream.write(json.dumps(item)+'\n'); stream.flush()
            if n % 100 == 0: print('[CLASSIFY]',n,flush=True)
    payload = dict(time=datetime.now().astimezone().isoformat(), original_relations=len(rows),
                   accepted_unchanged=len(accepted), remaining=sum(counter.values()), reasons=dict(counter),
                   connection_categories=dict(connections), identity_generator_union_candidates=assembly_rescue,
                   difficult_remaining_n=len(hard), roots=list(map(str,args.root)),
                   actions='Read-only; no atom deletion, label change, PT publication or training')
    for name, data in [('summary.json',payload),('hard_6A_relations.json',hard),
                       ('ccd_group_review.json',{k:dict(v) for k,v in sorted(ccd_groups.items())})]:
        (output/name).write_text(json.dumps(data,indent=2)+'\n')
    print('[AUDIT_COMPLETE]',json.dumps(payload),flush=True)


if __name__ == '__main__': main()
