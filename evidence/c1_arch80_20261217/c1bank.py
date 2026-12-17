"""Paired recovery demonstrations. A failed side rejects both sides, never the anchor."""
from c1paths import *
from c1schedule import types,schedule,counts
from collections import Counter
import math
import torch.nn.functional as F

SCALES=((.1,.5),(2.,10.),(5.,15.),(.05,.2),(1.,5.),(5.,20.))


def route(i,s):
    for mode in ['full','refine']:
        d=b.folder(i)/f'route_{s}_{mode}'
        if not (d/'pass.json').exists():continue
        a=read(d/'pass.json');review=read(Path(a['review']))
        assert not a['official']['fail'] and not review['fail'] and max(a['err'],a['raw'],a['off'],a['decode'])<.0005
        assert a['sha']==sha(Path(a['path'])) and a['official']['sha']==sha(d/'candidate.pt')
        return a,d
    raise ValueError(('No valid path',i,s))


def contacts(c,d):
    lookup={b.key(row):j for j,row in enumerate(read(b.inp(c.i)/'ref/ready.json')['atom_keys'])}
    old,miss=mapped(d/'official');nat,_=mapped(b.ref(c.i));result=[]
    for (kind,pro,lig),num in (old&nat).items():
        a=[lookup[b.key(json.loads(t))] for t in pro if b.key(json.loads(t)) in lookup]
        h=[json.loads(t)[1] for t in lig if json.loads(t)[0]=='ligand_input_atom']
        if not a or not h:continue
        assert max(h)<len(c.goal.lig_atom_pos) and min(h)>=0
        result.append((kind,a,h))
    return result,len(miss)


def pick(c,q,kind,large,order,rng):
    x=c.x;p=q.prot_atom_pos;l=q.lig_atom_pos;ri=x['prot_atom_res_index']
    d=torch.cdist(p,l,compute_mode='donot_use_mm_for_euclid_dist')-c.radii
    d[~(c.local&c.valid)]=1e4
    out=[torch.zeros_like(z[0]) for z in c.base];axes=[]
    def take(j,n,vec):
        if vec.ndim and vec.norm()<1.e-5:return False
        a=SCALES[j][large] if kind!='joint' else SCALES[j][0]*.5
        out[j][n]=(vec/vec.norm())*a*(1. if j in (0,3) else math.pi/180)
        axes.append((j,n));return True
    def rotor(j):
        chi=j==5;pre='prot_chi_' if chi else 'lig_torsion_';xyz=p if chi else l
        ids=x[pre+('group_index' if chi else 'group_indices')];ptr=x[pre+'group_ptr']
        bonds=x[pre+('axis' if chi else 'rotatable_bonds')]
        mask=c.masks['chi' if chi else 'tor']&x[pre+'action_valid'].bool()
        if chi:mask=mask&(c.weights['target_chi_loss_weight']>0)&c.site[x['prot_chi_res_index']]
        score=d.amin(1 if chi else 0);candidates=[]
        for n in torch.where(mask)[0].tolist():
            aa,bb=bonds[n];members=ids[ptr[n]:ptr[n+1]]
            unit=F.normalize(xyz[bb]-xyz[aa],dim=0)
            lever=torch.linalg.cross(unit.expand(len(members),3),xyz[members]-xyz[aa]).norm(dim=-1)
            pts=members[(lever>.25)&(score[members]<1.e3)]
            if len(pts):candidates.append((float(score[pts].min()),n))
        candidates.sort()
        if candidates:take(j,rng.choice(candidates[:6])[1],torch.tensor(1.))
    if kind in ('chi','joint'):rotor(5)
    if kind in ('torsion','joint'):rotor(2)
    if kind in ('joint','rigid','frame'):
        if kind!='rigid':
            d[~(c.masks['frame']&(c.weights['target_res_frame_loss_weight']>0)&x['prot_res_frame_action_valid'].bool())[ri]]=1e4
        ok=torch.where(d.flatten()<1.e3)[0];best=ok[d.flatten()[ok].argsort()[:18]]
        if len(best):
            a,h=divmod(rng.choice(best.tolist()),len(l));n=int(ri[a]);u=p[a]-l[h]
            if kind=='joint' or (kind=='rigid' and order==0):take(0,0,u)
            if kind=='joint' or (kind=='rigid' and order==1):take(1,0,torch.linalg.cross(l[h]-q.lig_translation[0],u))
            if kind=='joint' or (kind=='frame' and order%2==0):take(3,n,-u)
            if kind=='joint' or (kind=='frame' and order%2==1):
                origin=x['prot_res_frame_apo_t'][n]+q.prot_frame_translation[n]
                take(4,n,torch.linalg.cross(p[a]-origin,-u))
    return out,axes


def offset(c,q,delta,a):
    if not a:return q
    raw=db.advance(c.x,q,tuple(v*a for v in delta),1.,c.idx,False)
    return db.phys(c.x,replace(raw,t=q.t),c.idx)


def measure(c,q):
    p,l=q.prot_atom_pos,q.lig_atom_pos;idx=c.idx
    oc=b.deg(p[idx[:,[3,2,4]]]);ac=b.deg(p[idx[:,[1,2,4]]]);ev=c.safe.assess(q)
    z=(c.radii-1.-torch.cdist(p,l,compute_mode='donot_use_mm_for_euclid_dist')).relu()
    return NS(ev=ev,fold=(oc<30)|(ac>150),bond=inter_residue_covalent_metrics(q,c.x)['covalent_length_max_error_to_input_a'],
              deep=z,contact=torch.tensor([float(torch.cdist(p[a],l[h]).min()) for _,a,h in c.contacts]),
              quality=[float(z.sum()),float(z.max())]+[sum(ev[k].values()) for k in ('pp','ll','angle')])


def risk(test,ref,ctrl,final):
    if test.bond>=.0005 or (test.fold&~ref.fold).any():return 'fold_or_bond'
    for k,th,eps in [('pp',.6,.01),('ll',.6,.01),('angle',0.,.1)]:
        for a,v in test.ev[k].items():
            if v>th and v>ref.ev[k].get(a,0)+eps and v>ctrl.ev[k].get(a,0)+1.e-5:return k
    if (test.deep>torch.maximum(ref.deep,ctrl.deep)+.04).any():return 'transfer'
    formed=(ref.contact-final.contact).abs()<=.35
    if (formed&((test.contact-final.contact).abs()>(ctrl.contact-final.contact).abs()+.2)).any():return 'lost'
    return None


def solve(c,q,ref,v,k,delta,axes,sign,h,final):
    z=offset(c,q,delta,sign);right=c.path['nodes'][k+1]
    if state_error(z,q)<1.e-4 or state_error(z,q)>2.:return None,'amplitude'
    ctrl=advance(c,z,v,h);control=measure(c,ctrl)
    rho=(.85 if k<5 else .70 if k<14 else .50 if k<19 else 0.)**(h/.05)
    # Keep unperturbed axes exactly on their original branch. Rotations are spatial left increments.
    choices=[rho] if k==19 else [rho,rho*.5,0.]
    for retain in choices:
        target=offset(c,right,delta,sign*retain)
        u=[a.clone() for a in v];moves=endpoint_velocity(z,target)
        for j,n in axes:u[j][n]=moves[j][n]/h
        actual=advance(c,z,u,h);off=state_error(actual,target)
        assert off<.0005,(c.tag,k,axes,off)
        test=measure(c,actual);why=risk(test,ref,control,final)
        if why:continue
        if k!=19 and (state_error(actual,right)>.50 or state_error(actual,right)>state_error(ctrl,right)+.01):continue
        # Midpoint guard catches a temporary local transfer that a right-node score misses.
        half=advance(c,z,u,h/2);mid=measure(c,half)
        if risk(mid,measure(c,advance(c,q,v,h/2)),measure(c,advance(c,z,v,h/2)),final):continue
        if state_error(advance(c,half,u,h/2),actual)>=.0005:continue
        diff=[a-b for a,b in zip(control.quality,test.quality)]
        return (z,tuple(u)),dict(rho=retain,local_delta=diff,improved=any(x>.001 for x in diff) and min(diff)>-.01,
            err=off,ctrl=state_error(ctrl,right),err_to_ref=state_error(actual,right),actual_delta=state_error(actual,ctrl))
    return None,'geometry'


def create(p):
    i,s=db.pairs()[p];src,d=route(i,s);out=R/f'labels/{p}.json';file=D/f'labels/{p}.pt'
    if out.exists():return read(out)
    c=case(i,s);c.path=rt.load_st(Path(src['path']));c.contacts,missing=contacts(c,d)
    assert c.path['source']==c.old['initial'] and c.path['topology']==c.meta['topology']
    final=measure(c,c.path['nodes'][-1]);examples={};ledger=[]
    for cycle in [0,1]:
        for k,(kind,large,order) in enumerate(types(p,cycle)):
            rng=random.Random(20261217+p*300+k*2+cycle);v=db.field(c.path['v'],k)
            h=.025 if k==0 else .05;q=advance(c,c.path['nodes'][k],v,.05-h)
            ref=measure(c,c.path['nodes'][k+1]);key=f'{p}_{cycle}_{k}'
            row=dict(key=key,kind=kind,large=large,attempts=[],accepted=False)
            for trial in range(3):
                delta,axes=pick(c,q,kind,large,order,rng)
                if len(axes)<(2 if kind=='joint' else 1):row['attempts'].append('no_axis');continue
                pair=[solve(c,q,ref,v,k,delta,axes,sgn,h,final) for sgn in (1,-1)]
                if any(a is None for a,_ in pair):row['attempts'].append([b if a is None else 'single' for a,b in pair]);continue
                sides=[a for a,_ in pair];stats=[b for _,b in pair]
                if min(r['actual_delta'] for r in stats)<1.e-5:row['attempts'].append('no_response');continue
                row.update(accepted=True,axes=[list(a) for a in axes],stats=stats)
                examples[key]=dict(sides=sides,axes=axes);break
            ledger.append(row)
    g=c.g;safe=c.safe
    def allowed(group,n):
        keep,ban,off=group
        m=torch.ones(n,n,dtype=torch.bool).triu(1)
        a=torch.tensor(sorted(ban),dtype=torch.long);cols=len(safe.r)
        m[a//cols-off,a%cols-off]=False
        return m
    extra=dict(angles=torch.tensor(g['angles']),radii=safe.r,contacts=c.contacts,valid=c.valid,
               pp=allowed(safe.pp,len(c.q0.prot_atom_pos)),ll=allowed(safe.ll,len(c.q0.lig_atom_pos)))
    packet=dict(path=c.path,examples=examples,geometry=extra)
    digest=commit(file,packet)
    item=dict(i=i,s=s,p=p,src=src,file=str(file),sha=digest,contacts=c.contacts,unmapped=missing,rows=ledger,
              version=sha(Path(__file__)),n=len(examples))
    publish(out,item);print(c.tag,len(examples),'contacts',len(c.contacts),flush=True);return item


def seal():
    data=[read(R/f'labels/{p}.json') for p in range(18)]
    active=set();axes=Counter();unique=set();quality=Counter();accepted=Counter()
    for p,d in enumerate(data):
        assert d['version']==sha(Path(__file__)) and d['sha']==sha(Path(d['file']))
        i,s=db.pairs()[p];assert (d['i'],d['s'])==(i,s) and route(i,s)[0]==d['src']
        q=rt.load_st(Path(d['file']));assert q['path']['goal']==d['src']['goal']
        for row in d['rows']:
            if not row['accepted']:continue
            key=row['key'];assert key in q['examples'] and key not in active;active.add(key)
            for j,n in row['axes']:axes[j]+=1;unique.add((i,j,n))
            for z in row['stats']:quality['improved' if z['improved'] else 'other']+=1
            accepted[row['kind']]+=1
    batches=schedule();den=[counts(v,active) for v in batches];total=sum((Counter(z) for z in den),Counter())
    assert set(axes)==set(range(6)) and total['end']>36 and total['response']==len(active)
    report=dict(active=len(active),fallback=720-len(active),totals=total,axes=dict(axes),unique=len(unique),classes=accepted,quality=quality,
                end_updates=sum(x['end']>0 for x in den),bank=[dict(file=d['file'],sha=d['sha'],p=d['p']) for d in data])
    publish(D/'schedule.json',dict(batches=batches,den=den,active=sorted(active),bank=report['bank'],inputs=sha(D/'inputs.json'),evaluation=sha(D/'evaluation.json')))
    report['digest']=sha(D/'schedule.json');publish(R/'bank.json',report);print({k:v for k,v in report.items() if k!='bank'})


if __name__=='__main__':
    with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(create,range(18)))
    seal()
