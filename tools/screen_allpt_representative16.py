"""CPU-only all-published-PT input/reference screen for a diverse 16-case panel.

No model, autograd, optimization, generated-outcome selection, or PT mutation.
Production roots are discovered from both actual cache trees, not an old panel.
Only small chemistry/atom/endpoint/provenance payloads are read; ESM is not read.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback

BASE = Path('/data/exp/users/wuzheyu')
SOURCE = BASE / 'outputs/ckpt/denoiser/reward_qualification_step96700_20261021_190421/source_snapshot'
sys.path.insert(0, str(SOURCE))


def put(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def family(path):
    s = str(path).lower()
    for token, name in [('apobind', 'APObind'), ('apo2mol', 'Apo2Mol'), ('rapidock', 'RAPiDock'),
                        ('cryptobench', 'CryptoBench'), ('dockgen', 'DockGen'),
                        ('runsnposes', 'RunsNPoses'), ('rnp_pt_delta', 'RunsNPoses_copy'),
                        ('pdbbind', 'PDBbind'), ('posebusters', 'PoseBusters')]:
        if token in s:
            return name
    return 'other'


def inventory(out):
    byuid = {}
    roots = []
    failures = []
    for base in (BASE / 'datasets/cache', Path('/data/fast2/users/wuzheyu/datasets/cache')):
        for directory, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in ('.staging', '.quarantine', '__pycache__', '.git'))
            if 'root_manifest.json' not in files:
                continue
            path = Path(directory)
            try:
                manifest = json.loads((path / 'root_manifest.json').read_text())
            except Exception as exc:
                failures.append(dict(path=str(path), error=str(exc)))
                continue
            if not str(manifest.get('contract_version', '')).startswith('coflowdock-pt-v2'):
                continue
            dirs[:] = []
            roots.append(dict(root=str(path), count=len(manifest.get('samples', [])),
                              root_build_uid=manifest.get('root_build_uid'),
                              profile=manifest.get('profile'), family=family(path),
                              aidocking_root=manifest.get('aidocking_root')))
            for index, row in enumerate(manifest.get('samples', [])):
                record = dict(root=str(path), index=index, id=row['raw_sample_id'],
                              sample_uid=row['sample_uid'], sample_directory=row['sample_directory'],
                              directory=str(path / 'samples' / row['sample_directory']),
                              root_build_uid=manifest.get('root_build_uid'), family=family(path),
                              aidocking_root=manifest.get('aidocking_root'),
                              profile=manifest.get('profile'), sample_build_uid=row.get('build_uid'))
                byuid.setdefault(row['sample_uid'], []).append(record)
    chosen = []
    for uid, aliases in sorted(byuid.items()):
        # Prefer the original build, not a restored duplicate or selection view.
        aliases.sort(key=lambda r: (any(t in r['root'].lower() for t in ('restore', 'probe', 'trial', 'view', 'pilot')),
                                    len(r['root']), r['root'], r['index']))
        chosen.append(dict(aliases=aliases, **aliases[0]))
    put(out / 'inventory.json', dict(roots=roots, rows=chosen, failures=failures))
    put(out / 'inventory_summary.json', dict(root_count=len(roots), published_rows=sum(r['count'] for r in roots),
        unique_UIDs=len(chosen), unique_families=dict(collections.Counter(r['family'] for r in chosen)),
        duplicate_UIDs=sum(len(r['aliases']) > 1 for r in chosen), manifest_errors=failures,
        scope='actual published PT root manifests under both cache trees; no raw Atlas or unbuilt candidates'))
    print('INVENTORY', len(roots), len(chosen), flush=True)
    return chosen


CPUS = []
def init_worker(cpus):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Individual processes share only the reserved CPU set.
    os.sched_setaffinity(0, set(cpus))
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def load_small(directory, name):
    import torch
    return torch.load(directory / name, map_location='cpu', weights_only=True)


def screen(row):
    import torch
    started = time.process_time()
    try:
        d = Path(row['directory'])
        manifest = json.loads((d / 'artifact_manifest.json').read_text())
        if manifest['sample_uid'] != row['sample_uid']:
            raise ValueError('UID_MISMATCH')
        x = load_small(d, 'input/protein_atom_input.pt')
        y = load_small(d, 'target/protein_endpoint_target.pt')
        lig = load_small(d, 'target/target_graph.pt')
        provenance = load_small(d, 'target/alignment_target_provenance.pt')
        apo = x['prot_atom_pos_apo'].float()
        ref = y['target_prot_atom_pos_holo_aligned'].float()
        valid = y['target_prot_atom_valid'].bool() & torch.isfinite(ref).all(-1) & torch.isfinite(apo).all(-1)
        heavy = x['prot_atom_is_heavy'].bool()
        ri = x['prot_atom_res_index'].long()
        nres = len(x['prot_res_ids'])
        ll = lig['target_lig_atom_pos_holo_apo'].float()
        lv = lig['target_lig_atom_valid'].bool() & torch.isfinite(ll).all(-1)
        if not lv.any() or not valid.any():
            raise ValueError('NO_VALID_REFERENCE')
        # Screening in PT's pre-existing TARGET alignment gauge, not raw PDB placement.
        nearest = torch.full((len(apo),), float('inf'))
        for start in range(0, len(apo), 512):
            nearest[start:start+512] = torch.cdist(ref[start:start+512], ll[lv]).amin(-1)
        p5 = torch.zeros(nres, dtype=torch.bool)
        p8 = torch.zeros_like(p5)
        p5[ri[valid & heavy & (nearest < 5)]] = True
        p8[ri[valid & heavy & (nearest < 8)]] = True
        names = x['prot_atom_name']
        bb = torch.tensor([str(n).strip() in ('N', 'CA', 'C', 'O') for n in names]) & valid
        error2 = (apo - ref).square().sum(-1)
        def rms(mask):
            return float(error2[mask].mean().sqrt()) if mask.any() else None
        output = dict(sample_uid=row['sample_uid'], id=row['id'], root=row['root'], index=row['index'],
                      directory=row['directory'], family=row['family'],
                      n_res=nres, ligand_heavy_atoms=len(ll), ligand_reference_complete=bool(lv.all()),
                      pocket5_residues=int(p5.sum()), pocket8_residues=int(p8.sum()),
                      bb5_atoms=int((bb & p5[ri]).sum()), bb8_atoms=int((bb & p8[ri]).sum()),
                      PT_gauge_R5_BB_A=rms(bb & p5[ri]), PT_gauge_R8_BB_A=rms(bb & p8[ri]),
                      PT_gauge_all_BB_A=rms(bb), target_atom_coverage=float(valid.float().mean()),
                      alignment_valid=bool(provenance['target_alignment_valid'].all()),
                      mapping_confidence_min=float(provenance['target_mapping_confidence'].min()),
                      min_reference_PL_distance_A=float(nearest[valid & heavy].min()),
                      cached_ligand_reachability_RMSD_A=manifest.get('qc', {}).get('ligand_v2_reachable_projection_rmsd'),
                      cached_ligand_failure_codes=manifest.get('qc', {}).get('ligand_v2_reachability_failure_codes'),
                      profile=manifest.get('profile'), status='MEASURED', CPU_seconds=time.process_time()-started)
        return output
    except Exception as exc:
        return dict(sample_uid=row['sample_uid'], id=row['id'], root=row['root'], index=row['index'],
                    status='TECHNICAL_OR_SCHEMA_GAP', error=type(exc).__name__ + ':' + str(exc),
                    CPU_seconds=time.process_time()-started)


def describe_molecule(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('SMILES_UNREADABLE')
    rings = mol.GetRingInfo().AtomRings()
    aa = Chem.MolFromSmarts('[N]-[C;X4]-[C](=[O])')
    units = mol.GetSubstructMatches(aa)
    graph = {i: set() for i in range(len(units))}
    for i, a in enumerate(units):
        for j, b in enumerate(units):
            if i != j and mol.GetBondBetweenAtoms(a[2], b[0]) is not None:
                graph[i].add(j); graph[j].add(i)
    largest = 0; seen = set()
    for i in graph:
        todo = [i]; component = set()
        while todo:
            u = todo.pop()
            if u in component:
                continue
            component.add(u); todo.extend(graph[u] - component)
        seen |= component; largest = max(largest, len(component))
    sugar = []
    nucleoside = False
    for ring in rings:
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if len(ring) in (5, 6) and sum(a.GetAtomicNum() == 8 for a in atoms) == 1 and all(
                a.GetAtomicNum() in (6, 8) and not a.GetIsAromatic() for a in atoms):
            if sum(any(n.GetIdx() not in ring and n.GetAtomicNum() in (7, 8) for n in a.GetNeighbors()) for a in atoms) >= 2:
                sugar.append(ring)
                nucleoside |= any(n.GetIdx() not in ring and n.GetAtomicNum() == 7 and n.GetIsAromatic()
                                  for a in atoms for n in a.GetNeighbors())
    fused = [sum(i != j and len(set(a) & set(b)) >= 2 for j, b in enumerate(rings)) for i, a in enumerate(rings)]
    steroid = (len(rings) >= 4 and sum(len(a) in (5, 6) for a in rings) >= 4 and
               sum(v > 0 for v in fused) >= 4 and Descriptors.FractionCSP3(mol) > .55)
    longtail = mol.HasSubstructMatch(Chem.MolFromSmarts('-'.join(['[C;!R]'] * 8)))
    labels = []
    if largest >= 3: labels.append('peptide_like')
    if sugar and not nucleoside: labels.append('carbohydrate_like')
    if nucleoside: labels.append('nucleoside_nucleotide_like')
    if steroid: labels.append('steroid_like')
    if longtail and mol.HasSubstructMatch(Chem.MolFromSmarts('[C](=[O])-[O,N]')) and largest < 3:
        labels.append('long_chain_acyl_like')
    if max(map(len, rings), default=0) >= 9: labels.append('macrocyclic')
    if len(rings) >= 3 and Descriptors.NumRotatableBonds(mol) <= 5: labels.append('low_rotor_polycyclic')
    if not labels: labels.append('other_organic')
    return dict(labels=labels, molecular_weight_Da=float(Descriptors.MolWt(mol)),
                graph_heavy_atoms=mol.GetNumHeavyAtoms(), rdkit_rotatable_bonds=Descriptors.NumRotatableBonds(mol),
                max_ring_size=max(map(len, rings), default=0), ring_n=len(rings),
                amino_backbone_connected_units=largest, sugar_ring_n=len(sugar),
                formal_charge=Chem.GetFormalCharge(mol), fragment_n=len(Chem.GetMolFrags(mol)),
                phosphorus_n=sum(a.GetAtomicNum() == 15 for a in mol.GetAtoms()),
                other_elements=sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in (1,6,7,8,9,15,16,17,35,53)}))


def metadata(rows, out):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    wanted = {r['sample_uid']: r for r in rows}
    result = {}; failed = []; cache = {}
    path = BASE / 'datasets/cache/ScorerRouteAB_20261013_2200/population_metadata.jsonl'
    for line in path.open():
        row = json.loads(line)
        if row['uid'] not in wanted:
            continue
        smi = row.get('smiles', '')
        try:
            if smi not in cache:
                cache[smi] = describe_molecule(smi)
            result[row['uid']] = dict(smiles=smi, chains=row['chains'], source=row['source'],
                                     chemistry=cache[smi], metadata_source='existing_full_population_metadata')
        except Exception as exc:
            failed.append(dict(sample_uid=row['uid'], error=str(exc)))
    # Metadata gaps are recovered from original ligand identity SDF, not dropped.
    from rdkit import Chem
    aliases = {r['sample_uid']: r for r in rows}
    recovered = []
    for uid in sorted(wanted.keys() - result.keys()):
        row = aliases[uid]
        rawroot = row.get('aidocking_root') or ''
        rawroot = rawroot.replace('/home/dataset-local/data_local/wuzheyu/', '/data/fast2/users/wuzheyu/', 1)
        paths = [Path(rawroot) / 'samples' / row['id'] / 'input/ligand_identity.sdf']
        if '/data/fast2/' in rawroot:
            paths.append(Path(str(paths[0]).replace('/data/fast2/', '/data/exp/', 1)))
        try:
            path = next(p for p in paths if p.is_file())
            mol = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)[0]
            if mol is None: raise ValueError('IDENTITY_SDF_UNREADABLE')
            smi = Chem.MolToSmiles(Chem.RemoveHs(mol))
            result[uid] = dict(smiles=smi, chains=None, source=row['family'], chemistry=describe_molecule(smi),
                               metadata_source='original_identity_SDF', sdf=str(path))
            recovered.append(uid)
        except Exception as exc:
            result[uid] = dict(chemistry=None, metadata_source='UNRESOLVED', error=type(exc).__name__+':'+str(exc))
    # Avoid huge sequence copies in output; chains are kept only for final shortlist.
    put(out / 'chemistry_all.json', result)
    put(out / 'chemistry_summary.json', dict(metadata_present=len(result), recovered_from_SDF=len(recovered),
        unresolved=sum(r['chemistry'] is None for r in result.values()), original_SMILES_failures=len(failed),
        distinct_molecular_graphs=len(cache), classification='graph-feature heuristic; not biological role or difficulty'))
    print('CHEMISTRY', len(result), 'RECOVERED', len(recovered), flush=True)


def choose_cpus(count):
    import psutil
    reserved = set()
    for process in psutil.process_iter(['pid', 'cmdline', 'cpu_affinity'], ad_value=None):
        affinity = process.info.get('cpu_affinity') or []
        if process.pid != os.getpid() and process.info.get('cmdline') and 0 < len(affinity) <= 32:
            reserved.update(affinity)
    load = psutil.cpu_percent(interval=.5, percpu=True)
    available = [i for i in os.sched_getaffinity(0) if i not in reserved and load[i] <= 15]
    available.sort(key=lambda i: (load[i], i))
    cpus = []; physical = set()
    for cpu in available:
        p = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = ((p/'physical_package_id').read_text(), (p/'core_id').read_text())
        if key not in physical:
            cpus.append(cpu); physical.add(key)
        if len(cpus) == count: break
    if len(cpus) < count: raise RuntimeError('INSUFFICIENT_IDLE_UNRESERVED_CPUS')
    return cpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    put(out/'state.json', dict(status='INVENTORY_RUNNING', pid=os.getpid(), start_unix=started))
    with ExitStack() as stack:
        rt=json.loads((BASE/'outputs/evaluations/geometry_fm_v11_qualification_20261030_014900/baseline_runtime_reference.json').read_text())
        lock=stack.enter_context(Path(rt['shared_CPU_lock']).open('a'))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        own=stack.enter_context((out/'writer.lock').open('a'))
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpus=choose_cpus(args.workers)
        os.sched_setaffinity(0, set(cpus))
        put(out/'resource.json', dict(CPUs=cpus, workers=args.workers, no_GPU=True,
            no_NN=True, no_autograd=True, no_external_scoring=True, original_assets_read_only=True))
        rows=inventory(out)
        if args.inventory_only: return
        # Screen the full unique published population, not a chemistry shortlist.
        done=[]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(cpus,)) as pool:
            with (out/'geometry_all.jsonl').open('x') as stream:
                for result in pool.map(screen, rows, chunksize=16):
                    stream.write(json.dumps(result, ensure_ascii=False)+'\n')
                    done.append(result)
                    if len(done)%1000==0:
                        stream.flush()
                        put(out/'state.json', dict(status='ALL_UID_GEOMETRY_SCREEN_RUNNING',
                            completed=len(done), total=len(rows), elapsed=time.time()-started, pid=os.getpid()))
                        print('SCREENED',len(done),'/',len(rows),round(time.time()-started,1),flush=True)
        metadata(rows, out)
        good=[r for r in done if r['status']=='MEASURED']
        put(out/'completion.json', dict(status='ALL_PUBLISHED_PT_INPUT_REFERENCE_SCREEN_COMPLETE',
            unique_UIDs=len(rows), geometry_measured=len(good), geometry_unresolved=len(rows)-len(good),
            screen_CPU_seconds=sum(r['CPU_seconds'] for r in done),
            children_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            parent_CPU_seconds=time.process_time(),wall_seconds=time.time()-started,
            no_training=True,no_Generations=True,no_new_physical_tools=True,
            geometry_scope='PT target-only prealignment gauge, R5/R8 N/CA/C/O; shortlist must be remeasured with canonical common-core fit'))
        put(out/'state.json',dict(status='SCREEN_COMPLETE_SELECTION_PENDING',completed=len(done),total=len(rows)))


if __name__=='__main__':
    main()
