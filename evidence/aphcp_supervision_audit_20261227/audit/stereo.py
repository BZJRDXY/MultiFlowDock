from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from basis import *
import gemmi,rdkit,torch,numpy as np,re
from rdkit import Chem,RDLogger
from rdkit.Chem import rdCIPLabeler
torch.set_num_threads(1);RDLogger.DisableLog('rdApp.*')
engine=F/'projects/aphcp_pilot5000_20261225_02'
sys.path.insert(0,str(engine))
idp=checked(engine/'multiflowdock/chemistry/torsion_v2/identity.py','710b0e0da983826576dd16ae77ec90637dd05c579bf94296a9464303480caac1')
from multiflowdock.chemistry.torsion_v2.identity import heavy_identity_in_source_order
audit=read(H/'early_inputs1459.json')
prev={x['uid']:x for x in map(json.loads,open(checked(H/'early_inputs1459.jsonl',audit['table']))) if x['old_alert']}
def one(r):
 safe();prior=prev[r['UID']];assert prior['manifest']==r['sample_manifest_sha256']
 p=Path(r['root'])/'samples'/r['id'];m=read(checked(p/'artifact_manifest.json',r['sample_manifest_sha256']))
 assert m['sample_uid']==r['UID'] and m['build_uid']==r['build_uid']
 ap=Path(read(Path(r['root'])/'root_manifest.json')['aidocking_root'])
 n=ap.parents[1]/'native'/r['id'];j=read(n/'pair.json');lig=j['ligand'];code=lig['code']
 assert j['candidate_id']==r['sid'] and j['observation']['cid']==r['cid'] and prior['ccd']==code
 molp=checked(n/'holo_ligand.sdf',lig['sdf_sha256'])
 bl=gemmi.cif.read(str(checked(D/'aphcp_pt_v2_20261224/ccd'/(code+'.cif'),lig['block_sha256']))).sole_block()
 cat=bl.get_mmcif_category('_chem_comp_atom.');b=bl.get_mmcif_category('_chem_comp_bond.')
 ids=[v['name']for v in lig['atoms']]
 full=cat['atom_id'];heavy=[v for k,v in enumerate(full)if cat['type_symbol'][k]not in ('H','D')]
 assert len(set(ids))==len(heavy)==len(ids)and set(ids)==set(heavy)
 mol=Chem.MolFromMolBlock(molp.read_text(),removeHs=False,sanitize=True,strictParsing=True)
 assert mol.GetNumAtoms()==len(ids)
 raw=np.array([v['xyz']for v in lig['atoms']])
 xyz=mol.GetConformer().GetPositions()
 err=float(np.abs(xyz-raw).max())
 elems=all(a.GetSymbol().upper()==lig['atoms'][a.GetIdx()]['element'].upper() for a in mol.GetAtoms())
 assert err<.001 and elems
 graph=Chem.Mol(mol);graph.RemoveAllConformers()
 mid=heavy_identity_in_source_order(graph)[1].graph_identity.identity_uid
 am=read(ap/'samples'/r['id']/'artifact_manifest.json')
 assert am['build_uid']==m['aidocking_source_build_uid']
 md={v['relative_path']:v['content_sha256']for v in m['artifacts']}
 def pt(k):return torch.load(checked(p/k,md[k]),map_location='cpu',weights_only=True)
 g=pt('input/graph.pt');t=pt('target/target_graph.pt')
 identity=mid==m['ligand_identity_uid']==t['target_ligand_identity_uid']==am['ligand_identity_uid']
 di=bl.get_mmcif_category('_pdbx_chem_comp_descriptor.')
 options=[]
 for kind,program,desc in zip(di['type'],di['program'],di['descriptor']):
  if kind not in ('SMILES_CANONICAL','InChI'):continue
  q=Chem.MolFromInchi(desc) if kind=='InChI'else Chem.MolFromSmiles(desc)
  try:options.append([kind,program,Chem.MolToInchiKey(q)==lig['ikey'],heavy_identity_in_source_order(q)[1].graph_identity.identity_uid==mid])
  except Exception:options.append([kind,program,None,None])
 def config(t):
  Chem.AssignStereochemistryFrom3D(t,confId=0,replaceExistingTags=True);Chem.AssignStereochemistry(t,cleanIt=True,force=True)
  for a in [*t.GetAtoms(),*t.GetBonds()]:a.ClearProp('_CIPCode')
  rdCIPLabeler.AssignCIPLabels(t)
  return t
 mol=config(mol);ideal=Chem.Mol(mol)
 for k,name in enumerate(ids):
  ideal.GetConformer().SetAtomPosition(k,[float(cat['pdbx_model_Cartn_'+co+'_ideal'][full.index(name)])for co in 'xyz'])
 ideal=config(ideal)
 real=Chem.AddHs(mol,addCoords=False)
 potential={a.centeredOn for a in Chem.FindPotentialStereo(mol) if a.type==Chem.StereoType.Bond_Double}
 allH={a.centeredOn for a in Chem.FindPotentialStereo(real)if a.type==Chem.StereoType.Bond_Double}
 def label(u):
  if u.HasProp('_CIPCode'):return u.GetProp('_CIPCode')
  return {Chem.BondStereo.STEREOE:'E',Chem.BondStereo.STEREOZ:'Z'}.get(u.GetStereo(),'UNASSIGNED')
 checks=[]
 for l,h,typ,st in zip(b['atom_id_1'],b['atom_id_2'],b['value_order'],b['pdbx_stereo_config']):
  if st not in ('E','Z') or not(l in ids and h in ids):continue
  i,k=ids.index(l),ids.index(h);bond=mol.GetBondBetweenAtoms(i,k)
  nbr=lambda a:[(v if u==a else u)for u,v in zip(b['atom_id_1'],b['atom_id_2'])if a in (u,v)]
  checks.append(dict(names=[l,h],ccd_order=typ,graph_order=str(bond.GetBondType()),expected=st,ref=label(ideal.GetBondBetweenAtoms(i,k)),actual=label(bond),enum=str(bond.GetStereo()),old_suffix_E=str(bond.GetStereo()).endswith('E'),potential_heavy=bond.GetIdx()in potential,potential_plus_h=bond.GetIdx()in allH,full_neighbors=[nbr(l),nbr(h)],ring=bond.IsInRing()))
 assert checks
 unresolved=[o for o in checks if o['actual']!=o['expected']]
 cls='CCD_SINGLE_ANNOTATION'if all(x['ccd_order']=='SING'and x['graph_order']=='SINGLE'for x in checks) else 'DOUBLE_C_N_H_REVIEW'if all(x['ccd_order']=='DOUB'and x['graph_order']=='DOUBLE' and {cat['type_symbol'][full.index(k)] for k in x['names']}=={'C','N'}for x in checks)else 'OTHER_DOUBLE_REVIEW'
 return dict(i=r['i'],uid=r['UID'],code=code,holo=r['holo'],atom_count=len(ids),ccd_block=lig['block_sha256'],native_sdf=sha(molp),atom_delta=err,prior_check=prior['check'],identity=identity,descriptors=options,sites=checks,all_explicit=not bool(unresolved),tag=cls)
res=[]
for r in d.execute('select *from eligibility where ez order by i'):
 try:res.append(one(r))
 except Exception as e:log(r['i'],repr(e));raise
assert len(res)==len(prev)==42
emit('stereo.json',dict(**sign(),samples=res,groups=Counter(x['tag']for x in res),model_graph_equal=sum(x['identity']for x in res),rdkit=rdkit.__version__,old=audit['validator'],controls=audit['table']))
log(Counter(x['tag']for x in res))
