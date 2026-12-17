"""Freeze the current published PT population and extract affinity query identities."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

AA = dict(zip(('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE').split(), 'ARNDCQEGHILKMFPSTWYVM'))


@lru_cache(maxsize=1024)
def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def molecule_keys(mol):
    mol = Chem.RemoveHs(mol)
    Chem.SanitizeMol(mol)
    exact = Chem.MolToSmiles(mol, isomericSmiles=True)
    normalized = rdMolStandardize.Cleanup(mol)
    normalized = rdMolStandardize.Uncharger().uncharge(normalized)
    normalized = rdMolStandardize.TautomerEnumerator().Canonicalize(normalized)
    return dict(smiles=exact, inchikey=Chem.MolToInchiKey(mol),
                normalized_smiles=Chem.MolToSmiles(normalized, isomericSmiles=True),
                normalized_no_stereo=Chem.MolToSmiles(normalized, isomericSmiles=False),
                heavy_atoms=mol.GetNumHeavyAtoms())


def holo_pdb(raw):
    if raw.startswith('CB_'):
        m = re.match(r'^CB_[0-9][A-Za-z0-9]{3}_[^_]+_([0-9][A-Za-z0-9]{3})_', raw)
    else:
        m = re.match(r'^([0-9][A-Za-z0-9]{3})(?:_|$)', raw)
    return m.group(1).lower() if m else ''


def protein_sequences(path):
    chains, seen = {}, set()
    with path.open() as f:
        for line in f:
            if line.startswith('ENDMDL'):
                break
            if line[:6].strip() not in ('ATOM', 'HETATM') or line[12:16].strip() != 'CA':
                continue
            key = line[21:27]
            if key in seen:
                continue
            seen.add(key)
            chains.setdefault(line[21].strip() or '_', []).append(AA.get(line[17:20].strip(), 'X'))
    return {k: ''.join(v) for k, v in chains.items()}


def extract(row):
    result = dict(row)
    try:
        root = Path(row['root'])
        rm = load_json(str(root / 'root_manifest.json'))
        sample = rm['samples'][row['index']]
        if sample['sample_uid'] != row['sample_uid']:
            raise ValueError('PT_INDEX_UID_MISMATCH')
        aidroot = rm['aidocking_root'].replace('/home/dataset-local/data_local/wuzheyu/', '/data/fast2/users/wuzheyu/')
        aid = Path(aidroot) / 'samples' / sample['sample_directory']
        provenance = load_json(str(aid / 'provenance.json'))
        authority = provenance.get('authority_evidence') or {}
        result['holo_pdb'] = authority.get('entry_id', holo_pdb(row['raw_sample_id'])).lower()
        if not result['holo_pdb']:
            raise ValueError('HOLO_PDB_UNRESOLVED')
        mol = Chem.MolFromMolFile(str(aid / 'input/ligand_identity.sdf'), removeHs=False)
        if mol is None:
            raise ValueError('IDENTITY_SDF_UNREADABLE')
        result.update(molecule_keys(mol))
        result['ccd'] = authority.get('comp_id', '')
        result['holo_sequences'] = protein_sequences(aid / 'target/holo.pdb')
        result['aidocking_sample'] = str(aid)
        result['ligand_identity_uid'] = provenance['ligand_identity_uid']
        result['system_key'] = hashlib.sha256(json.dumps(
            [result['holo_pdb'], result['smiles'], sorted(result['holo_sequences'].values())],
            separators=(',', ':')).encode()).hexdigest()
        result['query_status'] = 'ready'
    except Exception as e:
        result['query_status'] = 'unresolved'
        result['query_error'] = type(e).__name__ + ':' + str(e)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selected-rows', type=Path, required=True)
    ap.add_argument('--rnp-current-run', type=Path, required=True)
    ap.add_argument('--old-affinity-manifest', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'pt_queries.jsonl'
    if output.exists():
        raise FileExistsError(output)
    RDLogger.DisableLog('rdApp.*')
    population = [json.loads(s) for s in args.selected_rows.open() if s.strip()]
    registries = json.loads((args.rnp_current_run / 'run_config.json').read_text())['args']['baseline_registry']
    registries = registries + [str(args.rnp_current_run / 'verified_pt_roots.json')]
    for registry in registries:
        for item in json.loads(Path(registry).read_text())['roots']:
            root = Path(item['pt_root'])
            rm = load_json(str(root / 'root_manifest.json'))
            if item['sample_n'] != len(rm['samples']):
                raise ValueError('RNP_REGISTRY_COUNT_MISMATCH:' + str(root))
            for i, sample in enumerate(rm['samples']):
                population.append(dict(root=str(root), index=i, raw_sample_id=sample['raw_sample_id'],
                                       sample_uid=sample['sample_uid'], family='RunsNPoses'))
    population = list({row['sample_uid']: row for row in population}.values())
    old = json.loads(args.old_affinity_manifest.read_text())['rows']
    old_uids = {r['sample_uid'] for r in old}
    old_cases = {(r['pdb'], r['raw_sample_id'], r['ligand_identity_uid']) for r in old}
    stats, systems, errors = Counter(), set(), Counter()
    with output.open('w', encoding='utf8') as f, ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(extract, population), 1):
            result['old_label_uid_match'] = result['sample_uid'] in old_uids
            result['old_label_equivalent_case'] = (result.get('holo_pdb'), result['raw_sample_id'], result.get('ligand_identity_uid')) in old_cases
            f.write(json.dumps(result, separators=(',', ':')) + '\n')
            stats[result['query_status']] += 1
            stats['old_label_uid_match'] += int(result['old_label_uid_match'])
            stats['old_label_equivalent_case'] += int(result['old_label_equivalent_case'])
            if result['query_status'] == 'ready':
                systems.add(result['system_key'])
            else:
                errors[result['query_error'].split(':')[0]] += 1
            if i % 1000 == 0:
                print('[QUERIES]', i, len(population), dict(stats), flush=True)
    summary = dict(pt_count=len(population), systems=len(systems), counts=dict(stats), errors=dict(errors),
                   selected_rows=str(args.selected_rows), rnp_registries=registries,
                   old_affinity_manifest=str(args.old_affinity_manifest))
    (args.output_dir / 'query_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('[QUERY_COMPLETE]', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
