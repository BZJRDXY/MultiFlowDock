"""Independent read-only holdout of distance-based contact guards over dense recovery windows."""
from dsal_bank import *
def atoms(i,c):
    o=db.OLD.parent/'endpoint_backbone4_20261216'/f's{i}/end100/official'
    expected=rows[i,c.s]
    lut={key(z):n for n,z in enumerate(read(inp(i)/'ref/ready.json')['atom_keys'])}
    eb,_=mapped(o);ea,_=mapped(ref(i))
    hits=eb&ea
    records=[]
    for (kind,pro,lig),count in hits.items():
        prot=[lut[key(json.loads(a))] for a in pro if key(json.loads(a)) in lut]
        lig=[json.loads(t)[1] for t in lig if json.loads(t)[0]=='ligand_input_atom']
        if not prot or not lig:continue
        assert max(lig)<len(c.goal.lig_atom_pos)
        ds=torch.cdist(c.goal.prot_atom_pos[prot],c.goal.lig_atom_pos[lig])
        j,k=divmod(int(ds.argmin()),len(lig))
        records.append((kind,int(prot[j]),int(lig[k]),float(ds[j,k])))
    return records
def run(task):
    i,s,k=task
    path=ROOT/'bank'/db.tag(i,s);f=path/f'contact{k}.json'
    if f.exists():return
    selected=[q for q in plan['rows'][db.tag(i,s)]['windows'] if q['k']==k]
    if not selected:db.write(f,[]);return
    c=prep(i,s);q=load(path/'validated.pt')
    pairs=atoms(i,c)
    refk=repeat(c,q['nodes'][k],[db.field(q['v'],k+j) for j in range(4)],16)
    def profile(nodes):
        p=torch.stack([n.prot_atom_pos for n in nodes]);l=torch.stack([n.lig_atom_pos for n in nodes])
        contact=[(p[:,a]-l[:,b]).norm(dim=-1) for _,a,b,_ in pairs]
        return p,l,torch.stack(contact,-1) if contact else torch.zeros((len(nodes),0))
    pref,lref,refdist=profile(refk)
    result=[]
    for m in selected:
        zg=direction(c,q['nodes'][k],k,m['kind'])[0]
        targets=[motion(c,q['nodes'][k+j],zg,beta(j)*m['scale']*m['sign']) for j in range(5)]
        vel=[]
        for j in range(4):
            a=vee(targets[j],targets[j+1])
            vel.append(tuple(torch.where((dx!=0).any(dim=-1,keepdim=True) if dx.ndim>1 else dx!=0,t,o)
                 for dx,t,o in zip(zg,a,db.field(q['v'],k+j))))
        f1=repeat(c,targets[0],vel,16);f2=repeat(c,targets[0],[db.field(q['v'],k+j) for j in range(4)],16)
        for z in m['keys']:
            n=int(z.split('_')[0])-k
            assert state_error(f1[n*16],q['extra'][z]['state'])<.0005
        p,l,dist=profile(f1);_,_,ctrl=profile(f2)
        native=torch.tensor([d for _,_,_,d in pairs])
        formed=(refdist-native).abs()<=.35
        touched=formed&((ctrl-native).abs()<=.35)
        harm=(dist-native).abs()-(ctrl-native).abs()
        if touched.any():maxloss=float(harm[touched].max())
        else:maxloss=0.
        prox=float((dist-refdist).abs().max()) if pairs else 0.
        displ=float((l-lref).square().sum(-1).mean(-1).sqrt().max())
        changed=list(map(float,[max((a-b).abs().max().item() if a.numel() else 0. for a,b in zip([u[j] for u in vel],q['v'][j][k:k+4])) for j in range(6)]))
        result.append(dict(k=k,kind=m['kind'],sgn=m['sign'],keys=m['keys'],events=pairs,formed=int(touched.any(0).sum()),worst=maxloss,change=prox,lig_rms=displ,signals=changed,alert=maxloss>.2 or displ>.5))
    db.write(f,result)
if __name__=='__main__':
    plan=read(ROOT/'locked.json')
    with ProcessPoolExecutor(20) as pool:list(pool.map(run,[(i,s,k) for i,s in db.pairs() for k in db.WINDOWS]))
    z=sum([read(p) for p in sorted((ROOT/'bank').glob('*/contact*.json'))],[])
    print(len(z),sum(t['alert'] for t in z),max(a['worst'] for a in z),max(a['lig_rms'] for a in z),[sum(a['signals'][j]>1e-5 for a in z) for j in range(6)])
    db.write(ROOT/'contacts.json',dict(n=len(z),rows=z,alerts=sum(t['alert'] for t in z),plan=db.digest(ROOT/'locked.json')))
