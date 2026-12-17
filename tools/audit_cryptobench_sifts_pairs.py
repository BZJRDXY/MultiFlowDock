#!/usr/bin/env python3
"""Reconstruct unordered official pocket correspondences from residue-level SIFTS.

Only unique chain-bijective assignments covering both entire official selections
and unchanged observed residue names qualify. Never rank by coordinate RMSD.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
import gzip
import itertools
import json
from pathlib import Path
import shutil
import urllib.request
import xml.etree.ElementTree as ET

import gemmi


def sifts_mapping(path):
    tree=ET.fromstring(gzip.decompress(path.read_bytes()))
    mappings={}
    for residue in tree.iter():
        if residue.tag.rsplit('}',1)[-1]!='residue':continue
        refs=[child.attrib for child in residue if child.tag.rsplit('}',1)[-1]=='crossRefDb']
        pdb=[r for r in refs if r.get('dbSource')=='PDB' and r.get('dbResNum') not in (None,'null')]
        uniprot={(r['dbAccessionId'],r['dbResNum']) for r in refs if r.get('dbSource')=='UniProt'}
        if len(uniprot)!=1:continue
        for r in pdb:
            key=(r['dbChainId'],r['dbResNum'])
            if key in mappings and mappings[key]!=uniprot:raise ValueError('CONFLICTING_SIFTS_RESIDUE')
            mappings[key]=uniprot
    return mappings


def unique_assignment(row,apo_map,holo_map,apo_res,holo_res):
    def key(s):return tuple(s.rsplit('_',1))
    apos=list(map(key,row['apo_pocket_selection']));holos=list(map(key,row['holo_pocket_selection']))
    if len(set(apos))!=len(apos) or len(set(holos))!=len(holos):raise ValueError('DUPLICATE_OFFICIAL_RESIDUE')
    achains=sorted({k[0] for k in apos});hchains=sorted({k[0] for k in holos})
    if len(achains)!=len(hchains) or len(achains)>6:raise ValueError('UNSUPPORTED_CHAIN_CARDINALITY')
    if any(k not in apo_map for k in apos) or any(k not in holo_map for k in holos):raise ValueError('SIFTS_OFFICIAL_RESIDUE_MISSING')
    solutions=[]
    for permutation in itertools.permutations(achains):
        chains=dict(zip(hchains,permutation));pairs=[]
        for hk in holos:
            candidates=[ak for ak in apos if ak[0]==chains[hk[0]] and apo_map[ak]==holo_map[hk]]
            if len(candidates)!=1:break
            ak=candidates[0]
            # No mutation masking or nonstandard parent substitution here.
            if ak not in apo_res or hk not in holo_res or apo_res[ak]!=holo_res[hk]:break
            pairs.append(('_'.join(ak),'_'.join(hk)))
        if len(pairs)==len(holos) and {p[0] for p in pairs}==set(row['apo_pocket_selection']):
            solutions.append(dict(chain_mapping=chains,pairs=pairs))
    if len(solutions)!=1:raise ValueError('SIFTS_ASSIGNMENT_NOT_UNIQUE:'+str(len(solutions)))
    return solutions[0]


def observed_residues(st):
    if len(st)!=1:raise ValueError('MULTIPLE_MODELS')
    result={}
    for c in st[0]:
        for r in c:
            if r.entity_type!=gemmi.EntityType.Polymer:continue
            key=(c.name,str(r.seqid))
            if key in result:raise ValueError('DUPLICATE_POLYMER_RESIDUE')
            result[key]=r.name
    return result


def full_observed_pairs(apo_map,holo_map,apo_res,holo_res,chain_mapping):
    """Unique full-chain correspondence; same residue identity, no RMSD ranking."""
    pairs=[]
    for hc,ac in chain_mapping.items():
        apos={};holos={}
        for residues,authority,chain,index in ((apo_res,apo_map,ac,apos),(holo_res,holo_map,hc,holos)):
            for key,name in residues.items():
                if key[0]!=chain or key not in authority:continue
                uid=tuple(sorted(authority[key]))
                if len(uid)!=1:raise ValueError('FULL_SIFTS_IDENTITY_NOT_UNIQUE')
                index.setdefault(uid,[]).append(key)
        for uid,aks in apos.items():
            hks=holos.get(uid,[])
            if not hks:continue
            if len(aks)!=1 or len(hks)!=1:raise ValueError('FULL_SIFTS_RESIDUE_NOT_UNIQUE')
            ak,hk=aks[0],hks[0]
            if apo_res[ak]==holo_res[hk]:pairs.append(('_'.join(ak),'_'.join(hk)))
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--mapping-review',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(Path('/data/exp/users/wuzheyu/datasets/cache')):raise ValueError('DURABLE_PATH')
    output.mkdir(exist_ok=False);(output/'sifts').mkdir();shutil.copy2(__file__,output/Path(__file__).name)
    rows={r['sample_id']:r for r in map(json.loads,(args.source/'preparation/all_relations.jsonl').read_text().splitlines())}
    selected=set()
    for r in map(json.loads,args.review.read_text().splitlines()):
        if r['previous_reason']=='OFFICIAL_CHAIN_PAIR_NONBIJECTIVE':
            pairs=r['zipped_chain_pairs']
            if len({p['apo'] for p in pairs})==len({p['holo'] for p in pairs}):selected.add(r['sample_id'])
    for r in map(json.loads,args.mapping_review.read_text().splitlines()):
        problems=r.get('problems',[])
        if problems and all(x['kind'].startswith('PRESENT_SAME_RESNAME_') for x in problems):selected.add(r['sample_id'])
    pdbs=sorted({rows[s][state+'_pdb_id'] for s in selected for state in ('apo','holo')})
    def download(pdb):
        url=f'https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/{pdb}.xml.gz'
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'MultiFlowDock-CryptoBench-correspondence-audit/1'})
            with urllib.request.urlopen(request,timeout=35) as response:data=response.read()
            path=output/'sifts'/(pdb+'.xml.gz');path.write_bytes(data)
            sifts_mapping(path)
            return dict(pdb=pdb,url=url,status='DOWNLOADED')
        except Exception as exc:return dict(pdb=pdb,url=url,status='RETRY_REQUIRED',error=f'{type(exc).__name__}:{exc}')
    with ThreadPoolExecutor(max_workers=4) as pool:downloads=list(pool.map(download,pdbs))
    (output/'downloads.json').write_text(json.dumps(downloads,indent=2)+'\n')
    @lru_cache(maxsize=16)
    def observed(pdb):
        st=gemmi.read_structure(str(args.source/'preparation/cif'/(pdb+'.cif')))
        return observed_residues(st)
    accepted=[];counts=Counter();records=[]
    for sid in sorted(selected):
        row=rows[sid];record=dict(sample_id=sid,pRMSD=row['pRMSD'])
        try:
            a,h=row['apo_pdb_id'],row['holo_pdb_id']
            solution=unique_assignment(row,sifts_mapping(output/'sifts'/(a+'.xml.gz')),
                                       sifts_mapping(output/'sifts'/(h+'.xml.gz')),observed(a),observed(h))
            record.update(status='UNIQUE_SIFTS_CORRESPONDENCE',**solution)
            accepted.append(dict(row,validated_pocket_pairs=solution['pairs'],
                residue_correspondence_evidence=dict(protocol='sifts-residue-bijective-official-sets-v1',
                    apo_sifts=str(output/'sifts'/(a+'.xml.gz')),holo_sifts=str(output/'sifts'/(h+'.xml.gz')))))
        except Exception as exc:record.update(status='REVIEW',error=f'{type(exc).__name__}:{exc}')
        records.append(record);counts[record['status']]+=1
    (output/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (output/'candidate_relations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in accepted))
    summary=dict(time=datetime.now().astimezone().isoformat(),selected=len(selected),downloaded=sum(d['status']=='DOWNLOADED' for d in downloads),
        requested_structures=len(pdbs),counts=dict(counts),reasons=dict(Counter(r.get('error','').split(':',2)[1] for r in records if r['status']=='REVIEW')),
        stage='Authority audit only; still requires unchanged assembly/chemistry/PT mapping and full PT audit')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
