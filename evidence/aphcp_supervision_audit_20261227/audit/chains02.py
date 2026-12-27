from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from basis import *
import numpy as np,torch,traceback
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
torch.set_num_threads(1);torch.set_num_interop_threads(1)
@functools.lru_cache(maxsize=12)
def root(r):return Path(read(Path(r)/'root_manifest.json')['aidocking_root'])
def rec(r):
 uid=r["id"];p=Path(r['root'])/'samples'/uid
 m=read(checked(p/'artifact_manifest.json',r['sample_manifest_sha256']))
 assert m['sample_uid']==r['UID'] and m['build_uid']==r['build_uid']
 meta={z['relative_path']:z['content_sha256']for z in m['artifacts']}
 def get(f):return torch.load(checked(p/f,meta[f]),weights_only=True,map_location='cpu')
 ap=root(r['root']);f=ap.parents[1];f=H/'connections_through_p03'if f==H and Path(r['root']).parent.name=='supplement211'else f;n=f/'native'/uid
 cf=f/'prepared'/uid/'conversion.json';conv=read(cf);j=read(n/'pair.json');o=j['observation']
 assert r['sid']==o['sid']==conv['candidate_id']==j['candidate_id'] and o['cid']==r['cid'] and uid==o['raw_sample_id']
 am=read(ap/'samples'/uid/'artifact_manifest.json')
 assert am['build_uid']==m['aidocking_source_build_uid']and am['sample_uid']==r['UID']
 assets=j['assets']
 for k,file in [('apo','apo_protein.cif'),('holo','holo_protein.cif'),('ligand','holo_ligand.cif')]:checked(n/file,assets[k])
 checked(n/'holo_ligand.sdf',j['ligand']['sdf_sha256'])
 ligkey=hashlib.sha256(encode(sorted([(a['source_id'],a['name'],a['element'],a['xyz'])for a in j['ligand']['atoms']])).encode()).hexdigest()
 z=conv.get('target_residue_id_normalization')or {}
 def key(x):return ':'.join(map(str,x))
 mapping={key(ln['normalized']):ln['original']for ln in z.get('original_to_normalized',[])}
 ci=conv['apo_label_to_pdb'];ch=conv['holo_author_to_pdb'];cm=j['chain_mapping']
 assert len(set(cm.values()))==len(cm)
 ib={v:k for k,v in ch.items()};ia={v:k for k,v in ci.items()}
 h=get('target/alignment_target_provenance.pt');x=get('input/graph.pt')
 a=get('target/target_graph.pt')
 hm=h['target_mapped_holo_res_keys']
 assert len(hm)==r['nr']
 ty=x['prot_res_resname'];chain=x['prot_res_chain']
 pocket=bits(r['pocket']);slots={};wrong=0;unverified=0;norm_missing=0;renumber=0;dups=0
 for ix,hh in enumerate(hm):
  if not hh:continue
  if mapping and hh not in mapping:norm_missing+=1;continue
  old=mapping.get(hh,hh.split(':'));hn=ib.get(old[0]);an=ia.get(str(chain[ix]))
  if not hn or not an or hn not in cm:unverified+=1;continue
  if cm[hn]!=an:wrong+=1
  orig=(hn,str(old[1]),str(old[2]))
  if orig in slots:dups+=1
  if key(old)!=hh:renumber+=1
  slots[orig]=ix
 psite={k for k,v in slots.items()if (pocket>>v)&1}
 mismatch=wrong+unverified+dups+norm_missing
 odata=dict(i=r['i'],uid=r['UID'],mapping=cm,mid=o['mid'],qual=o['qualified_no'],pid=o['pid'],version=o['version'],pair=sha(n/'pair.json'),conversion=sha(cf),raw_assets=assets,sdf=j['ligand']['sdf_sha256'],ligand_atom_keys=ligkey,apo_sha=o['apo_sha'],holo_sha=o['holo_sha'],n_res=r['nr'],mapped=len(slots),wrong_chain=wrong,ambiguous_chain=unverified,normalization_unresolved=norm_missing,dup=dups,renumber=renumber,pocket_n=pocket.bit_count(),site_resolved=len(psite),discrepancy=bool(mismatch or len(psite)!=pocket.bit_count()),frame_rule=h['target_mapping_assembly_evidence'].get('status'))
 return dict(out=odata,slots=slots,xyz=x['prot_res_pos'].double().numpy(),ty=ty,lig=a['target_lig_atom_pos_holo_apo'].double().mean(0).numpy(),site=psite,raw_site=pocket)
def compare(a,b):
 x=a['out'];y=b['out']
 inter=a['site']&b['site'];u=a['site']|b['site'];common=sorted(a['slots'].keys()&b['slots'].keys())
 different=x['mapping']!=y['mapping']
 idok=all(x[k]==y[k]for k in ('ligand_atom_keys','apo_sha','holo_sha'))
 out=dict(i=x['i'],j=y['i'],different_map=different,raw_identity=idok,raw_file_exact=x['raw_assets']==y['raw_assets'],sdf_equal=x['sdf']==y['sdf'],same_input=inp[x['i']]==inp[y['i']],direct_fm=x['i']in fp and y['i']in fp,common=len(common),mapped_intersection=len(inter),mapped_union=len(u),mapped_equal=bool(u)and len(inter)==len(u),slot_disjoint=not bool(a['raw_site']&b['raw_site']),displacement=float(np.linalg.norm(a['lig']-b['lig'])))
 if len(common)>=3:
  ia=[a['slots'][k]for k in common];ib=[b['slots'][k]for k in common]
  out['different_resnames']=sum(a['ty'][i]!=b['ty'][j] for i,j in zip(ia,ib))
  ax=a['xyz'][ia];bx=b['xyz'][ib];ma=ax.mean(0);mb=bx.mean(0);ax=ax-ma;bx=bx-mb
  L,sc,R=np.linalg.svd(ax.T@bx);L[:,-1]*=np.linalg.det(L@R);rot=L@R
  out['apo_fit']=float(np.sqrt(((ax@rot-bx)**2).sum(-1).mean()))
  out['center_after_apo_fit']=float(np.linalg.norm((a['lig']-ma)@rot+mb-b['lig']))
  out['min_coverage']=len(common)/max(x['n_res'],y['n_res'])
 return out
def work(rr):
 safe();obs=[];issues=[]
 for r in rr:
  try:obs.append(rec(r))
  except Exception as ex:issues.append(dict(i=r['i'],err=repr(ex)[:155],trace=traceback.format_exc()[-280:]))
 edges=[compare(a,b)for a,b in itertools.combinations(obs,2)]
 status='CHECK_SOURCE'if issues else 'CHECK_MAPPING'if any(v['out']['discrepancy']for v in obs)or not all(v['raw_identity'] for v in edges)else 'REPEATED_OBSERVATION_DIFFERENT_MAPPING' if any(v['different_map']for v in edges)else 'REPEATED_OBSERVATION_SAME_MAPPING'
 return dict(key=[rr[0]['sid'],rr[0]['cid']],apo=rr[0]['apo'],holo=rr[0]['holo'],chem=rr[0]['chem'],members=[r['i']for r in rr],obs=[r['out']for r in obs],pairs=edges,errors=issues,decision=status)
if __name__=='__main__':
 fp={i for i,v in priority().items()if v[1]}
 rows=[dict(r)for r in d.execute("""select i,id,UID,build_uid,sample_manifest_sha256,root,inp,sid,cid,nr,apo,holo,chem,pocket from eligibility join (select sid,cid from bound where corpus='new' group by sid,cid having count(*)>1) using(sid,cid) where corpus='new' order by sid,cid,i""")]
 inp={r['i']:r['inp']for r in rows}
 groups=[list(a)for k,a in groupby(rows,lambda r:(r['sid'],r['cid']))];groups.sort(key=lambda x:x[0]['root'])
 assert (len(groups),len(rows))==(2745,5558)
 if len(sys.argv)>1:groups=[v for j,v in enumerate(groups) if j%100==0 or v[0]['i'] in (151821,224616)]
 label='chain' if len(groups)==2745 else 'trial'
 count=Counter();result=[]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('fork'))as pool:
  for v in pool.map(work,groups,chunksize=10):
   result.append(v);count[v['decision']]+=1
   if len(result)%400==0:log(len(result),count)
 meta=pack(label+'.jsonl.gz',result)
 emit(label+'.json',dict(**sign(),counts=count,table=meta,rows=sum(len(r['members']) for r in result)));log(count)
