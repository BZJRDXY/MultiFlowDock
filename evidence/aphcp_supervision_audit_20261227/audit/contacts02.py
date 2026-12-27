from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from basis import *
# Read-only reconciliation of original Holo contacts against the available Apo atom slots.
import torch,numpy as np,gemmi,io,traceback
from rdkit import Chem,RDLogger
from scipy.spatial import cKDTree
torch.set_num_threads(1);torch.set_num_interop_threads(1)
RDLogger.DisableLog('rdApp.*')
old=dict(db(A/'cat02/catalog.db').execute('select uid,source from oldinfo'))
@functools.lru_cache(maxsize=4)
def aid(root):return Path(read(Path(root)/'root_manifest.json')['aidocking_root'])
def sample(r):
 base=Path(r['root'])/'samples'/r['id']
 m=read(checked(base/'artifact_manifest.json',r['sample_manifest_sha256']))
 assert r['UID']==m['sample_uid'] and r['build_uid']==m['build_uid']
 md={v['relative_path']:v['content_sha256']for v in m['artifacts']}
 a=Path(old[r['UID']]) if r['corpus']=='old'else aid(r['root'])/'samples'/r['id']
 am=read(a/'artifact_manifest.json')
 assert am['sample_uid']==r['UID'] and am['build_uid']==m['aidocking_source_build_uid']
 ad={v['relative_path']:v['content_sha256']for v in am['artifacts']}
 def load(k):return torch.load(checked(base/k,md[k]),weights_only=True,map_location='cpu')
 prov=load('target/alignment_target_provenance.pt')
 aa=load('input/protein_atom_input.pt')
 prot=load('target/protein_endpoint_target.pt')
 target=load('target/target_graph.pt')['target_lig_atom_pos_holo_apo'].double().numpy()
 pr=prot['target_prot_atom_pos_holo_aligned'].double().numpy();ok=prot['target_prot_atom_valid'].flatten().bool().numpy()
 ri=aa['prot_atom_res_index'].long().numpy()
 keys=prov['target_mapped_holo_res_keys']
 pdb=gemmi.read_pdb_string(checked(a/'target/holo.pdb',ad['target/holo.pdb']).read_bytes())
 lig=Chem.MolFromMolBlock(checked(a/'target/ligand_holo_target.sdf',ad['target/ligand_holo_target.sdf']).read_text(),removeHs=False,sanitize=False,strictParsing=True)
 rawpos=lig.GetConformer().GetPositions()[[v.GetIdx()for v in lig.GetAtoms() if v.GetAtomicNum()>1]]
 assert len(target)==len(rawpos)
 tree=cKDTree(rawpos);dis=tree.query
 allpos=[];des=[]
 for chain in pdb[0]:
  for res in chain:
   if res.is_water():continue
   key=(chain.name.strip()or '_')+':'+str(res.seqid.num)+':'+(res.seqid.icode.strip()or '_')
   for atom in res:
    if not atom.element.is_hydrogen:
     allpos.append((atom.pos.x,atom.pos.y,atom.pos.z))
     des.append((key,res.name,atom.name.strip().upper(),atom.altloc))
 vals=dis(np.array(allpos),k=1,workers=1)[0];hit=defaultdict(list)
 for n0 in np.flatnonzero(vals<=8.01):
  key,nm,at,alt=des[n0];hit[key].append((float(vals[n0]),nm,at,alt))
 present=bits(r["site"] or r["pocket"]);result=[]
 for j,key in enumerate(keys):
  if not key or key not in hit:continue
  if min(v[0]for v in hit[key])<=7.99 and (present>>j)&1:continue
  if min(v[0]for v in hit[key])>7.99 and ((present>>j)&1)==int(min(v[0]for v in hit[key])<=8):continue
  sl=np.flatnonzero(ri==j)
  slots={str(aa['prot_atom_name'][h]).strip().upper():int(h)for h in sl}
  obs={k for k,h in slots.items()if ok[h]}
  index=[h for h in sl if ok[h]]
  dpt=float(cKDTree(target).query(pr[index],workers=1)[0].min())if len(index)else None
  if min(v[0]for v in hit[key])<=7.99:hit[key]=[v for v in hit[key]if v[0]<=7.99]
  v=sorted(hit[key]);at={i[2]for i in v}
  mn,refname,closest,_=v[0]
  apo=str(aa['prot_res_resname_raw'][j]).strip().upper()
  if at&obs:what='same_name_observed_different_contact'
  elif at&slots.keys():what='matching_slot_masked'
  else:what='no_contact_name_in_apo'
  result.append(dict(res_slot=j,src=key,apo=apo,holo=refname,reason=what,closest=closest,contacts=sorted(at),dist=round(mn,5),pt_min=round(dpt,5)if dpt is not None else None,alt=any(t[3]not in (' ','\x00')for t in v),empty=not index))
 source=gemmi.read_pdb_string(checked(a/'input/apo.pdb',ad['input/apo.pdb']).read_bytes())
 apomap={}
 for ch in source[0]:
  for res in ch:
   k=(ch.name.strip(),res.seqid.num,res.seqid.icode.strip())
   apomap[k]=(res.name,{at.name.strip()for at in res if not at.element.is_hydrogen})
 for x in result:
  j=x['res_slot'];k=(str(aa['prot_res_chain'][j]).strip(),int(aa['prot_res_resseq'][j]),str(aa['prot_res_icode'][j]).strip().replace('_',''))
  x.update(apo_slot=k)
  if k in apomap:
   name,atoms=apomap[k];x.update(source_apo=name,contact_names_on_apo=sorted(set(x['contacts'])&atoms),available_apo=sorted(atoms))
 return result
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
rows=[dict(r) for r in d.execute("select i,UID,id,root,build_uid,sample_manifest_sha256,site,corpus,holo,apo,pocket,trblock,fmblock,unknown from eligibility where fmblock like '%FM_8A_CONTEXT_MISSING%' or trblock like '%TRUNK_NATIVE_POS_AS_NEGATIVE%' or fmblock like '%8A_EDGE_REVIEW%' order by (fmblock not like '%FM_8A_CONTEXT_MISSING%'),root,input_index")]
def proc(r):
 assert not (Q/'STOP').exists()
 try:return r['i'],sample(r),None
 except Exception as exc:return r['i'],[],str(exc)[:150]

def main():
 records=[];counts=Counter();h=hashlib.sha256();n=0;trsum=0
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('fork'))as pool:
  for r,(i,items,err) in zip(rows,pool.map(proc,rows,chunksize=12),strict=True):
   assert i==r['i']
   if not n%300:safe();log(n,counts)
   n+=1
   if err or not items:
    log('read_problem',i,err)
    counts['errors']+=1
    records.append(dict(i=i,error=err or 'empty',slots=[]));continue
   core=[z for z in items if z['dist']<=7.99]
   if 'FM_8A_CONTEXT_MISSING'in r['fmblock']:
    h.update(json.dumps([i,core],sort_keys=True).encode())
   for x in items:
    j=x['res_slot'];present=bits(r['site']or r['pocket'])
    x['kind']='boundary'if x['dist']>7.99 else 'core'
    x['PT_positive']=bool((present>>j)&1);x['tr_known']=not bool((bits(r['unknown'])>>j)&1)
    if x['kind']=='boundary':reason='8A_THRESHOLD_SENSITIVITY'
    elif 'source_apo'not in x or x['source_apo']!=x['apo']:reason='CHECK_RESIDUE_MAP'
    elif x['contact_names_on_apo']:reason='CHECK_CONVERSION'
    elif x['apo']!=x['holo']:reason='MODIFIED_ATOM_MAPPING'
    elif x['contacts']==['OXT']:reason='CHAIN_END_POLICY'
    else:reason='INPUT_ATOM_ABSENT'
    x['disposition']=reason
    counts[reason]+=1
   records.append(dict(i=i,UID=r['UID'],apo=r['apo'],holo=r['holo'],fm_available=bool(r['site']),slots=items))
 assert len(records)==4055
 f=pack('contacts02.jsonl.gz',records)
 receipt=dict(**sign(),table=f,counts=counts,digest=h.hexdigest(),reproduced=h.hexdigest()=='50bb3b666c5d9667c90d07f87d071ace40641663eee059c11f3d2f2be4e6b1b7')
 emit('contacts02.json',receipt);log(receipt)
if __name__=='__main__':main()
