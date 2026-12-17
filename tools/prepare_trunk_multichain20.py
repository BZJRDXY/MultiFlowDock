"""Freeze every published multichain UID, without denoiser exclusions.

Uses the existing all-PT INPUT-chain audit, rebinding CURRENT root manifests.
No PT rewriting; no sample may be silently dropped.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    base=Path('/data/exp/users/wuzheyu')
    audit=base/'outputs/evaluations/trunk_case_template_audit_20261110_1110/full_screen/cases.jsonl'
    rows=[];roots={}
    with audit.open() as f:
        for line in f:
            raw=json.loads(line)
            if raw['actual_chain_n']<=1:continue
            root=Path(raw['root'])
            if str(root) not in roots:roots[str(root)]=json.loads((root/'root_manifest.json').read_text())
            published=roots[str(root)]['samples'][raw['index']]
            if published['sample_uid']!=raw['sample_uid']:raise ValueError('PUBLISHED_UID_INDEX_CHANGED:'+raw['id'])
            rows.append(dict(UID=raw['sample_uid'],id=raw['id'],root=str(root),input_index=raw['index'],
                build_uid=published['build_uid'],actual_chain_n=raw['actual_chain_n'],n_res=raw['n_res']))
    if len(rows)!=4246 or len({r['UID'] for r in rows})!=4246:raise ValueError('ALL_MULTICHAIN_POPULATION_CHANGED')
    quarantined=set(json.loads((base/'outputs/evaluations/a100_denoiser_multichain_cpu_audit_20261116/quarantined.json').read_text()))
    if not quarantined.issubset({r['UID'] for r in rows}):raise ValueError('DENOISER_QUARANTINED_MULTICHAINS_MISSING')
    policies={}
    for name in ('trunk_instance_pair16_20261115','trunk_four_instance_pair_20261116'):
        addition=json.loads((base/'outputs/evaluations'/name/'policies.json').read_text())
        if set(policies)&set(addition):raise ValueError('POLICY_UID_COLLISION')
        policies.update(addition)
    if not set(policies).issubset({r['UID'] for r in rows}):raise ValueError('POLICY_NOT_IN_MULTICHAIN_UNIVERSE')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'population.json').write_text(json.dumps({'training':rows,'evaluation':rows},indent=2))
    (a.output/'policies.json').write_text(json.dumps(policies))
    receipt=dict(status='ALL_MULTICHAIN_4246_FROZEN_NO_EXCLUSIONS',UID_count=len(rows),
        denoiser_quarantine_included=len(quarantined),excluded_UIDs=[],
        chain_histogram=dict(Counter(r['actual_chain_n'] for r in rows)),policies=len(policies),
        policy_scope='Only 12 previously source-reviewed policies; unreviewed samples retain original targets',
        root_version_scope='Current root manifests; old audit supplies INPUT chain counts, not old TARGET versions',
        PT_modified=False)
    (a.output/'population_contract.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=='__main__':main()
