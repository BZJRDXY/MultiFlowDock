"""Publish per-source views of completed PT artifacts; never rebuild samples."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _resolve_aidocking_root(report: dict, aidocking_base: Path | None) -> Path:
    recorded = Path(report['aidocking_root'])
    if (recorded / 'root_manifest.json').is_file():
        return recorded
    if aidocking_base is None:
        raise FileNotFoundError(recorded / 'root_manifest.json')
    base = aidocking_base.resolve()
    candidates = (base / recorded.parent.name / recorded.name, base / recorded.name)
    relocated = next(
        (candidate for candidate in candidates if (candidate / 'root_manifest.json').is_file()),
        None,
    )
    if relocated is None:
        raise FileNotFoundError(
            f'AIDocking root is missing at both recorded and relocated paths: '
            f'{recorded} ; {", ".join(str(candidate) for candidate in candidates)}'
        )
    return relocated


def publish_source(
    source: Path,
    destination: Path,
    *,
    aidocking_base: Path | None = None,
    sample_ids: set[str] | None = None,
) -> dict:
    from multiflowdock.data_v2.contracts import BuildProfile, PT_V2_CONTRACT
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2_candidate.identity import build_uid, canonical_json_bytes, sha256_bytes, sha256_file
    source = source.resolve()
    report_path = source / 'build_report.json'
    if not report_path.exists():
        report_path = source / 'root_manifest.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report['contract_version'] != PT_V2_CONTRACT or report['profile'] != 'generator_training':
        raise ValueError(f'Unexpected PT contract/profile: {source}')
    rows = report['samples']
    if not rows or len(rows) != report['n_published']:
        raise ValueError(f'Empty/inconsistent successful sample index: {source}')
    expected_uid = build_uid(manifest_sha256=report['sample_manifest_sha256'],
        protocol_bundle=report['root_protocol_bundle'], software_versions=report['root_software_versions'],
        build_parameters=report['root_build_parameters'])
    if expected_uid != report['root_build_uid'] or sha256_bytes(canonical_json_bytes(rows)) != report['sample_manifest_sha256']:
        raise ValueError(f'Build report identity mismatch: {source}')
    aidocking_root = _resolve_aidocking_root(report, aidocking_base)
    source_manifest = json.loads((aidocking_root / 'root_manifest.json').read_text(encoding='utf-8'))
    if source_manifest['root_build_uid'] != report['aidocking_root_build_uid']:
        raise ValueError('AIDocking source binding mismatch')
    if sample_ids is not None:
        if not sample_ids or not sample_ids <= {row['raw_sample_id'] for row in rows}:
            raise ValueError('Explicit sample selection is empty or contains unknown IDs')
        rows = [row for row in rows if row['raw_sample_id'] in sample_ids]
    # Derive only the successful selection from the producer's full report.
    # Sample build IDs, complete protocol and original software versions survive.
    manifest = copy.deepcopy(report)
    manifest.pop('execution', None)
    selected_sha256 = sha256_bytes(canonical_json_bytes(rows))
    manifest.update(samples=rows, sample_manifest_sha256=selected_sha256,
                    n_selected=len(rows), n_published=len(rows), n_failed=0, failures=[], selection_limit=0,
                    fixed_sample_manifest_sha256=selected_sha256)
    manifest['root_build_parameters'].update(n_selected=len(rows), selection_limit=0,
                    fixed_sample_manifest_sha256=selected_sha256)
    manifest['root_build_uid'] = build_uid(manifest_sha256=manifest['sample_manifest_sha256'],
        protocol_bundle=manifest['root_protocol_bundle'], software_versions=manifest['root_software_versions'],
        build_parameters=manifest['root_build_parameters'])
    staged = destination.with_name(destination.name + '.pending')
    if destination.exists():
        if json.loads((destination/'root_manifest.json').read_text(encoding='utf-8')) != manifest:
            raise ValueError(f'Existing subset differs: {destination}')
        root = destination
    else:
        staged.mkdir(parents=True, exist_ok=True)
        (staged/'samples').mkdir(exist_ok=True)
        for row in rows:
            original = source/'samples'/row['sample_directory']
            if sha256_file(original/'artifact_manifest.json') != row['sample_manifest_sha256']:
                raise ValueError(f'Sample manifest changed: {original}')
            link = staged/'samples'/row['sample_directory']
            if link.exists():
                if link.resolve() != original.resolve():
                    raise ValueError(f'Conflicting sample link: {link}')
            else:
                link.symlink_to(original, target_is_directory=True)
        (staged/'root_manifest.json').write_bytes(canonical_json_bytes(manifest))
        (staged/'source_build_report.json').write_bytes(report_path.read_bytes())
        root = staged
    loader = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)
    for i in range(len(loader)):
        loader.load_index(i)
        if (i+1)%25 == 0 or i+1 == len(loader):
            print(f'[PT_VERIFY] {destination.name} {i+1}/{len(loader)}', flush=True)
    if root == staged:
        os.replace(staged, destination)
    return {'root':str(destination.resolve()), 'source_root':str(source), 'count':len(loader)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('/home/dataset-local/data_local/wuzheyu'))
    p.add_argument('--output-root',type=Path,required=True)
    a=p.parse_args()
    specifications=[('pdbbind_original','pdbbind_experimental_apo_20260918_153942_1151937',223),
        ('pdbbind_repair','pdbbind_experimental_apo_20260918_165307_1255691',41),
        ('posebusters','posebusters_experimental_apo_20260918_153942_1151937',163)]
    a.output_root.mkdir(parents=True,exist_ok=True)
    sources=[]
    for name,dirname,expected in specifications:
        info=publish_source(
            a.base/'datasets/cache'/dirname/'pt_v2',
            a.output_root/name,
            aidocking_base=a.base/'datasets/aigen_doocking',
        )
        info['source']=name
        sources.append(info)
        if info['count'] != expected:
            raise ValueError(f'{name}: expected historical count {expected}, verified {info["count"]}; inspect source selection')
    index={'sources':sources,'total':sum(s['count'] for s in sources)}
    path=a.output_root/'evaluation_sources.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != index:
        raise ValueError('Evaluation source index changed')
    path.write_text(json.dumps(index,indent=2)+'\n',encoding='utf-8')
    print('[EVALUATION_SOURCES]',path,flush=True)

if __name__=='__main__': main()
