"""Inventory all published PT roots, remove proven duplicate builds, and preflight.

Run in the dedicated server code checkout. Sources/audit belong in datasets/cache;
this entry never modifies PT payloads or starts training by itself.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from multiflowdock.data_v2.loader import StrictPTV2Loader, _payload_equal
from multiflowdock.data_v2.contracts import BuildProfile


def family(root):
    if 'CryptoBench' in str(root):
        return 'cryptobench'
    if 'dockgen' in str(root).lower():
        return 'dockgen'
    return str(root)


def equivalent_builds(left, right):
    """Compare Static inputs/targets, not build IDs or Dynamic reachability diagnostics."""
    lm = json.loads((left / 'artifact_manifest.json').read_text())
    rm = json.loads((right / 'artifact_manifest.json').read_text())
    identities = ('ligand_identity_uid', 'ligand_atom_order_uid',
                  'protein_atom_order_uid', 'protein_residue_order_uid', 'canonical_seed_uid')
    if any(lm[k] != rm[k] for k in identities):
        return False
    la = {a['artifact_type']: a for a in lm['artifacts']}
    ra = {a['artifact_type']: a for a in rm['artifacts']}
    if la.keys() != ra.keys():
        return False
    for key, a in la.items():
        b = ra[key]
        if a['content_sha256'] == b['content_sha256']:
            continue
        lp, rp = left / a['relative_path'], right / b['relative_path']
        if lp.suffix == '.json' and rp.suffix == '.json':
            x, y = json.loads(lp.read_text()), json.loads(rp.read_text())
        elif lp.suffix == '.pt' and rp.suffix == '.pt':
            x = torch.load(lp, map_location='cpu', weights_only=False)
            y = torch.load(rp, map_location='cpu', weights_only=False)
        else:
            if lp.read_bytes() != rp.read_bytes():
                return False
            continue
        if isinstance(x, dict) and isinstance(y, dict):
            ignored = {'sample_uid', 'source_snapshot_uid', 'build_uid', 'aidocking_source_build_uid'}
            if key == 'target_graph':
                ignored.add('torsion_v2_reachability')
            x = {k: v for k, v in x.items() if k not in ignored}
            y = {k: v for k, v in y.items() if k not in ignored}
        if not _payload_equal(x, y):
            return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--old-sources', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--preflight-dir', type=Path, required=True)
    a = p.parse_args()
    a.workspace.mkdir(parents=True, exist_ok=False)
    a.preflight_dir.mkdir(parents=True, exist_ok=False)
    old = json.loads(a.old_sources.read_text())
    old_roots = [str(Path(s['root']).resolve()) for s in old['sources']]
    found, copies = [], []
    for cache in ('/data/fast2/users/wuzheyu/datasets/cache',
                  '/data/exp/users/wuzheyu/datasets/cache'):
        for here, dirs, files in os.walk(cache, followlinks=False):
            dirs[:] = [d for d in dirs if d not in (
                'samples', '.staging', '.quarantine', 'recovery_history', 'workspace',
                'source', 'raw', 'archive')]
            if 'root_manifest.json' not in files:
                continue
            dirs[:] = []
            root = Path(here).resolve()
            if 'restore_probe' in root.parts:
                suffix = root.parts[root.parts.index('restore_probe') + 1:]
                original = Path('/data/exp/users/wuzheyu/datasets/cache').joinpath(*suffix)
                if not original.is_dir() or (root/'root_manifest.json').read_bytes() != (
                        original/'root_manifest.json').read_bytes():
                    raise ValueError(f'STATIC_RESTORE_COPY_NOT_EQUIVALENT:{root}')
                copies.append({'root': str(root), 'original': str(original)})
            else:
                found.append(root)
    found.sort(key=lambda r: (0 if str(r) in old_roots else 1,
                             any(s in str(r).lower() for s in ('pilot', 'smoke', 'trial')),
                             old_roots.index(str(r)) if str(r) in old_roots else str(r)))
    seen, duplicates, sources, rows = {}, [], [], []
    for root in found:
        loader = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)
        input_loader = StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY)
        indices = []
        for i in range(len(loader)):
            directory, manifest = loader._manifest(i)
            raw = manifest['raw_sample_id']
            key = (family(root), raw)
            if key in seen:
                prior = seen[key]
                if not equivalent_builds(Path(prior['directory']), directory):
                    raise ValueError(f'STATIC_DUPLICATE_SCIENTIFIC_CONFLICT:{raw}')
                duplicates.append({'root': str(root), 'index': i, 'raw_sample_id': raw,
                                   'kept_root': prior['root'], 'kept_index': prior['index'],
                                   'reason': 'Static_scientific_payloads_equal_except_build_provenance_and_Dynamic_reachability_diagnostic'})
                continue
            row = dict(root=str(root), index=i, raw_sample_id=raw,
                       sample_uid=manifest['sample_uid'], family=family(root),
                       directory=str(directory))
            seen[key] = row
            rows.append(row)
            indices.append(i)
        if indices:
            source = dict(source=f'root_{len(sources):02d}_{root.parent.name}', root=str(root),
                          count=len(indices))
            if len(indices) != len(loader):
                source.update(root_count=len(loader), indices=indices)
            sources.append(source)
        print(f'[ROOT] {root} published={len(loader)} selected={len(indices)}', flush=True)
    spec = dict(format=old['format'], sources=sources, total=len(rows),
                evaluation_exposure='all_existing_PT_including_CryptoBench_test_and_DockGen_user_authorized',
                duplicate_policy='same_dataset_raw_pair_and_equal_Static_payloads_keep_formal_before_pilot')
    (a.workspace/'training_sources.json').write_text(json.dumps(spec, indent=2)+'\n')
    (a.workspace/'selected_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    audit = dict(total=len(rows), raw_published_rows=sum(len(json.loads(
        (r/'root_manifest.json').read_text())['samples']) for r in found),
        families=dict(Counter(r['family'] for r in rows)), duplicate_rows=duplicates,
        restored_copies=copies, checkpoint=str(a.checkpoint))
    (a.workspace/'selection_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print('[SELECTED]',len(rows),'duplicates',len(duplicates),'restore_copies',len(copies),flush=True)

    # Full strict INPUT and target reads for new data; historical roots are unchanged.
    checked = 0
    for source in sources:
        if source['root'] in old_roots:
            continue
        il = StrictPTV2Loader(source['root'], profile=BuildProfile.INPUT_ONLY)
        tl = StrictPTV2Loader(source['root'], profile=BuildProfile.GENERATOR_TRAINING)
        for i in source.get('indices', range(len(tl))):
            x, y = il.load_index(i), tl.load_index(i)
            if x.targets is not None or not y.targets or x.meta['sample_uid'] != y.meta['sample_uid']:
                raise ValueError('STATIC_EXPANSION_VISIBILITY_OR_IDENTITY')
            checked += 1
            if checked % 100 == 0:
                print('[PT_PREFLIGHT]',checked,flush=True)
        print('[ROOT_INPUT_TARGET_OK]',source['root'],source['count'],flush=True)

    # One actual forward/backward per added source, using the formal loss and decoder.
    from train_static_center import load_center_model, legacy_objective
    from evaluate_static_trunk_dynamic_init import frozen_item
    from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs, checkpoint_cfg_ns
    from static_trunk_v5_audit_utils import checkpoint_static_state, autocast_context
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.train.static_center_loss import static_center_loss
    device=torch.device('cuda:0')
    checkpoint,state=checkpoint_static_state(a.checkpoint)
    if checkpoint.get('save_reason') != 'graceful_stop':
        raise ValueError('STATIC_SOURCE_NOT_GRACEFULLY_STOPPED')
    first=StrictPTV2Loader(sources[0]['root'],profile=BuildProfile.INPUT_ONLY).load_index(0)
    cfg=checkpoint_cfg_ns(checkpoint)
    model,checkpoint=load_center_model(checkpoint,state,
        static_kwargs(prepare_batch(frozen_item(first),device),device,cfg),device)
    cfg=checkpoint_cfg_ns(checkpoint)
    model.train()
    results=[]
    for source in sources:
        if source['root'] in old_roots:
            continue
        i=source.get('indices',[0])[0]
        il=StrictPTV2Loader(source['root'],profile=BuildProfile.INPUT_ONLY)
        tl=StrictPTV2Loader(source['root'],profile=BuildProfile.GENERATOR_TRAINING)
        model.zero_grad(set_to_none=True)
        sample=tl.load_index(i)
        packed=prepare_batch(frozen_item(sample),device)
        collated=collate_strict_pt_v2([sample])
        inputs={k:v.to(device) if torch.is_tensor(v) else v for k,v in collated.inputs.items()}
        targets={k:v.to(device) if torch.is_tensor(v) else v for k,v in collated.targets.items()}
        kwargs=static_kwargs(prepare_batch(frozen_item(il.load_index(i)),device),device,cfg)
        with autocast_context(device):
            out=model(**kwargs)
            original,info=legacy_objective(out,packed,cfg,int(checkpoint['static_arch_update_step']),
                                          skip_ineligible=True,return_info=True)
            center=static_center_loss(out.center_logits_res,inputs,targets)
            loss=original+center['loss_center']+center['loss_support']
        if not torch.isfinite(loss):
            raise ValueError('STATIC_EXPANSION_NONFINITE_LOSS')
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('STATIC_EXPANSION_NONFINITE_GRAD')
        result=dict(source=source['source'],sample_uid=il._manifest(i)[1]['sample_uid'],
                    loss=float(loss.detach()),static_status=info['status'])
        results.append(result)
        print('[GPU_PREFLIGHT]',json.dumps(result),flush=True)
    receipt=dict(strict_new_rows_checked=checked,gpu_source_tests=results,source_stop_step=checkpoint['global_step'],
                 source_schedule_step=checkpoint['static_arch_update_step'],sources=str(a.workspace/'training_sources.json'),
                 sources_sha256=hashlib.sha256((a.workspace/'training_sources.json').read_bytes()).hexdigest())
    (a.preflight_dir/'preflight.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('[PREFLIGHT_COMPLETE]',json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
