"""Independent CPU scoring. B0 is only the uncorrected proposal at B's own node 19."""
import fcntl,subprocess
from functools import lru_cache
from c1paths import *


@lru_cache(maxsize=6)
def setup_case(i):
    c=context(i,'cpu',{});g=b.read(b.inp(i)/'geometry.json')
    assert sha(b.inp(i)/'geometry.json')==b.archive['files'][f's{i}/geometry.json']
    c.hp,c.hl,c.rad=masks_radii(g);c.ri=c.x['prot_atom_res_index'];c.local=c.site[c.ri]
    c.safe=Safety(g);return c


def dense_stats(c,states,vs,sub=16):
    assert len(states)==21 and len(vs)==6 and all(len(t)==20 for t in vs)
    pts=[states[0]];err=[]
    for j,v in enumerate(zip(*vs,strict=True)):
        for k in range(1,sub+1):
            st=db.advance(c.x,states[j],v,.05*k/sub,c.idx)
            pts.append(st if k<sub else states[j+1])
        err.append(state_error(st,states[j+1]))
    assert max(err)<.0005,('replay',max(err))
    p=torch.stack([z.prot_atom_pos for z in pts]);l=torch.stack([z.lig_atom_pos for z in pts])
    d=torch.cdist(p[:,c.hp],l[:,c.hl],compute_mode='donot_use_mm_for_euclid_dist')
    a,h=torch.where(c.rad-.4-d.amin(0)>0)
    if not len(a):a=h=torch.tensor([0])
    z=c.rad[a,h]-.4-d[:,a,h];ratio=(d/c.rad).flatten(1).amin(1);del d
    m=summarize_local(z,p,l,sub,c.ri[c.hp][a],c.local,len(c.site))
    oc=b.deg(p[:,c.idx[:,[3,2,4]]]);ac=b.deg(p[:,c.idx[:,[1,2,4]]])
    load=(z-.6).relu().sum(1);acute=(oc<30)|(ac>150)
    bond=max(inter_residue_covalent_metrics(q,c.x)['covalent_length_max_error_to_input_a'] for q in pts)
    m.update(sub=sub,replay=max(err),min_ratio_end=float(ratio[-1]),max_bond_error=bond,
        per_step_deep=load[1:].reshape(20,sub).mean(1).tolist(),node_gap=ratio[::sub].tolist(),
        ocn_min=float(oc.min()),acn_max=float(ac.max()),fold_any=int(acute.any(0).sum()),
        fold_frames=acute[::sub].sum(-1).tolist(),jump_ligand=tuple((l[::sub].diff(dim=0)).norm(dim=-1).max(-1).values.tolist()))
    return m


def official(c,d,q):
    i=c.i;dest=d/'candidate.pt';raw=d/'official';ref=b.ref(i)
    if not dest.exists():commit(dest,q)
    assert state_error(q,rt.load_st(dest))==0
    failures=[]
    try:
        z=assess_one(i,str(d.relative_to(b.folder(i))))
        assert z['source']==sha(dest)
    except Exception:
        failures.append(dict(stage='native',error=traceback.format_exc()))
        z=b.state_metrics(b.context(i),q)
    def tool(name):
        try:
            result=b.assess.native(name,raw,ref)
            if result['status']!='MEASURED':raise ValueError(result.get('error','unmeasured'))
            return result
        except Exception:
            failures.append(dict(stage=name,error=traceback.format_exc()));return {}
    pb=tool('PB');pl=tool('PLIF')
    passed=b.assess.pb_outcome(pb) if not pb.get('missing_check_columns') else None
    s2=bool(z['pose_A']<2.);joint=bool(passed and s2) if passed is not None else None
    rec=pl.get('count_recall');f1=pl.get('f1')
    contacts={str(k):v for k,v in (sig(raw)&sig(ref)).items()} if pl and (raw/'PLIF_participants.json').exists() else {}
    if pl and pl.get('true_positive')!=sum(contacts.values()):failures.append(dict(stage='contact_id',error='unmapped'))
    event=b.native(d) if 'pp' in z and 'ca' in z else {}
    prot={}
    for key,values in event.items():
        added=[v for v in values.values() if v['new']];assert len(added)==z[key]['new']
        prot[key]=len(added);prot[key+'_severity']=sum(v['absolute'] for v in added)
        prot[key+'_total']=z[key]['total'];prot[key+'_new_ids']=sorted(v['event_id'] for v in added)
        prot[key+'_worst']=max(added,key=lambda v:v['absolute'],default=None)
        prot[key+'_region']={k:sum(v['region']==k for v in added) for k in set(v['region'] for v in added)}
    p,l=q.prot_atom_pos,q.lig_atom_pos
    ac=b.deg(p[c.idx[:,[1,2,4]]]);oc=b.deg(p[c.idx[:,[3,2,4]]]);ratio=torch.cdist(p[c.hp],l[c.hl],compute_mode='donot_use_mm_for_euclid_dist')/c.rad
    return dict(pose=z['pose_A'],position=s2,pb=passed,joint=joint,recall=rec,f1=f1,hits=contacts,
          joint50=bool(joint and rec>=.5) if rec is not None and joint is not None else None,
          joint100=bool(joint and rec>=1.) if rec is not None and joint is not None else None,
          fail_pb=[k for k,v in pb.get('checks',{}).items() if v is False],gap=float(ratio.min()),
          fold=int(((oc<30)|(ac>150)).sum()),r5=z.get('BB_R5_A'),side=z.get('SC_R5_resmacro_A'),
          chi=z.get('chi_R5_resmacro_deg'),bond=z['covalent_error_A'],native=z.get('native'),
          candidate_sha=sha(dest),problems=failures,**prot)


def score_one(job,arm,j,trial):
    aa='B' if arm=='B0' else arm;sd=job/'infer'/aa;row=read(sd/'cases'/f'{j:02d}.json')
    rec=read(D/'evaluation.json')[j];i=rec['i'];c=setup_case(i)
    assert rec['uid']==c.uid and rec['build']==c.build and row['model']==read(job/'train'/aa/'epoch100.json')['model_sha']
    f=sd/f'{j:02d}.pt';assert f==Path(row['path']) and sha(f)==row['sha']
    q=rt.load_st(f);assert q['arm']==row['arm']==aa and q['decoder']==db.DEC
    assert all(q[k]==row[k]==v for k,v in rec.items())
    assert k20.state_hash(q['states'][0],torch)==rec['q0']==k20.state_hash(start(c,rec['seed']),torch)
    assert all(abs(float(z.t)-j/20)<1.e-5 for j,z in enumerate(q['states']))
    target=q['b0'] if arm=='B0' else q['states'][-1]
    folder=b.folder(i)/job.name/arm/f"{rec['number']}_v{trial}";folder.mkdir(parents=True,exist_ok=True)
    result=official(c,folder,target)
    if arm!='B0':
        try:result['path']=dense_stats(c,q['states'],q['v'])
        except Exception:result['problems'].append(dict(stage='replay',error=traceback.format_exc()))
    record=dict(**rec,**result,checkpoint=row['model'],arm=arm,index=j,src=row['sha'],dir=str(folder),
                seconds=row['wall'] if arm!='B0' else None,extra=q['extra'] if arm=='B' else [])
    publish(folder/'score.json',record);return record


def run_item(item):
    job,arm,j=item;out=job/'scores'/arm/f'{j:02d}.json'
    if out.exists():return True
    for trial in range(1,4):
        marker=job/'score_attempts'/arm/f'{j:02d}_{trial}.json'
        if marker.exists():continue
        try:
            row=score_one(job,arm,j,trial)
            if not row['problems'] or trial==3:
                publish(out,row);print(arm,j,row['joint'],round(row['pose'],3),'issues',len(row['problems']),flush=True);return True
            publish(marker,dict(failure=row['problems']))
        except Exception:
            publish(marker,dict(failure=traceback.format_exc()));print(arm,j,trial,traceback.format_exc(),flush=True)
    return False


def work(job):
    with (job/'score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (job/'gpu_done.json').exists():
            if (job/'error.json').exists() or (job/'restore_error.json').exists():raise RuntimeError('GPU job did not complete')
            if not Path('/proc/'+str(read(job/'preflight.json')['pid'])).exists():raise RuntimeError('GPU supervisor exited before receipt')
            time.sleep(15)
        assert read(job/'gpu_done.json')['count']==120 and read(job/'infer/exit.json')['ok']
        assert sha(D/'evaluation.json')==read(job/'infer/launch.json')['eval']
        jobs=[(job,arm,j) for arm in ('A','B','B0') for j in range(60)]
        with ProcessPoolExecutor(10,mp_context=multiprocessing.get_context('fork')) as pool:
            ok=list(pool.map(run_item,jobs))
        if not all(ok):raise RuntimeError(('score gaps',[v[1:] for k,v in zip(ok,jobs) if not k]))
        from c1summary import summarize
        summarize(job)


def test():
    i=1014;c=setup_case(i);folder=b.folder(i)/'route_101_refine';path=rt.load_st(Path(read(folder/'pass.json')['path']))
    result=official(c,folder,path['nodes'][-1]);assert result['joint100'] and not result['problems']
    path_stats=dense_stats(c,path['nodes'],path['v']);assert len(path_stats['node_gap'])==21
    print('TEST',result['pose'],result['pp'],result['ca'],result['recall'],path_stats['replay'],path_stats['joint_arc_integral'])


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='test':test();sys.exit(0)
    job=R/sys.argv[2];assert job.parent==R and job.name.startswith('job') and (job/'preflight.json').exists()
    if mode=='start':
        with (job/f'score_{time.time_ns()}.log').open('xb') as fp:
            proc=subprocess.Popen([sys.executable,'-Bu',str(P/'c1score.py'),'work',job.name],cwd=P,stdin=subprocess.DEVNULL,
                                  stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            print('CPU scoring',proc.pid,fp.name)
    elif mode=='work':
        try:work(job)
        except Exception:
            publish(job/f'scoring_error_{time.time_ns()}.json',dict(error=traceback.format_exc(),at=time.time()));raise
    else:raise ValueError(mode)
