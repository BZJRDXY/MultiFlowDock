"""CPU-only descriptive readback: score saved nodes, never run the model or change a trajectory."""
from statistics import mean
from c2_freeze import contract, load, read, sha, torch, rt, os, L, OUT, DEST, CASES, db, Path, frozen, chain_protection


@torch.no_grad()
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    root=OUT/'job01'
    scored=read(root/'scored.json')
    assert scored['n']==120 and not read(root/'cpu_exit.json')['code']
    assert all(sha(Path(f))==digest for f,digest in read(root/'preflight.json')['sha'].items())
    a=contract(); evaluation=read(DEST/'k10.json')
    assert sha(DEST/'k10.json')==a['evaluation'] and len(evaluation)==60
    rows=[]; spread={}
    for i,pdb in CASES.items():
        cache={}
        selected=[j for j,r in enumerate(a['sources']) if r['i']==i]
        assert len(selected)==6 and len({a['sources'][j]['goal'] for j in selected})==1
        teachers=[load(a,j,'cpu',cache) for j in selected]
        c=teachers[0];assert c.s==101
        t=c.nodes[-1]
        spread[pdb]=max(float((getattr(t,n)-getattr(v.nodes[-1],n)).norm(dim=-1).max())
                        for v in teachers for n in ('lig_atom_pos','prot_atom_pos'))
        assert spread[pdb]<.0005
        for j,item in enumerate(evaluation):
            if item['i']!=i:continue
            assert (item['uid'],item['build'])==(c.uid,c.build)
            for arm,m in scored['models'].items():
                score=read(root/'scores'/arm/f'{j:02d}.json')
                file=root/arm/f'{j:02d}.pt'
                assert sha(file)==score['sha'] and score['model']==m and not score['problems']
                packet=rt.load_st(file)
                assert packet['decoder']==db.DEC and packet['model']==m and packet['arm']==arm
                assert all(packet[k]==v==score[k] for k,v in item.items())
                states=packet['states'];assert len(states)==21
                q=states[-1];p,l=q.prot_atom_pos.float(),q.lig_atom_pos.float()
                end,parts=L.endpoint(c,p,l,t.prot_atom_pos.float(),t.lig_atom_pos.float())
                chain=float(chain_protection(c,p,t.prot_atom_pos.float()))
                assert abs(float(end)-sum(w*float(x) for w,x in zip((.2,.25,.2,.2,.15),parts)))<1e-4
                # Intermediate nodes have no single reference for a new start. Keep all six comparisons.
                profile=[]
                for k,state in enumerate(states):
                    values=[float(chain_protection(c,state.prot_atom_pos.float(),u.nodes[k].prot_atom_pos.float())) for u in teachers]
                    profile.append(dict(low=min(values),mean=mean(values),high=max(values)))
                assert profile[-1]['low']<=chain<=profile[-1]['high']
                rows.append(dict(pdb=pdb,index=j,seed=item['seed'],arm=arm,sha=score['sha'],pb=score['pb'],joint=score['joint'],
                    ca_inner=score['ca_inner'],pp_inner=score['pp_inner'],ca=score['ca'],ca_all=score['ca_severity'],
                    end=float(end),chain=chain,**dict(zip(('pose_term','gap_term','contact_term','rec_term','internal_term'),parts.tolist())),
                    profile=profile))
        print(pdb, len(rows), flush=True)
    assert len(rows)==120 and not torch.cuda.is_initialized()
    report=dict(data=rows,spread=spread,code=sha(Path(__file__)),scored=sha(root/'scored.json'),
                plan=sha(DEST/'full50.json'),network_calls=0,updates=0)
    path=OUT/'post_job01'/'proxy.json'
    path.parent.mkdir(exist_ok=True)
    frozen(path,report)
    print(sha(path))


if __name__=='__main__':main()
