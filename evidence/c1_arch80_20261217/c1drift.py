"""Measure movement of actual parameters on the snapshot grid shared by both arms."""
from c1moments import *


def snapshots(job,arm,n):
    d=job/'tracking'/arm;records=[read(f) for f in sorted(d.glob('modules_*.json')) if int(f.stem.split('_')[-1])<=n]
    assert records and records[0]['start']==0 and records[-1]['end']==n
    paths={0:records[0]['old']}
    for r in records:
        assert r['coverage'] and r['arm']==arm and r['old']==paths[r['start']]
        paths[r['end']]=r['new']
    return paths


def cosine(x,y,z):return ratio(x,root(y*z))


def compare(job,n):
    out=job/'tracking'/'drift';out.mkdir(exist_ok=True)
    paths={a:snapshots(job,a,n) for a in 'AB'};grid=sorted(set(paths['A'])&set(paths['B']))
    assert grid==[0,*range(60,n+1,30)]
    def snap(t):
        pkt={a:load(paths[a][t]) for a in 'AB'}
        assert all(p['arm']==a and p['step']==t for a,p in pkt.items())
        return {a:p['model'] for a,p in pkt.items()}
    init=snap(0);names={a:[k for k,sz,on in parameters(a)[0]] for a in 'AB'}
    assert names['A']==[k for k in names['B'] if not k.startswith('joint.')]
    assert all(torch.equal(init['A'][k],init['B'][k]) for k in names['A'])
    last={};code=sha(Path(__file__))
    for idx,t in enumerate(grid[1:],1):
        src=out/f'interval_{t:03d}.json';start=grid[idx-1]
        if src.exists():
            d=read(src);assert d['start']==start and d['code']==code
            last=d['rows'];continue
        now=snap(t);old=snap(start);prior=snap(grid[idx-2]) if idx>=2 else None
        table={};acc=defaultdict(Counter)
        def make(key,stats):
            x={};prior_row=last.get(key,{})
            for a in 'AB':
                if a+'2' not in stats:continue
                inc=root(stats[a+'2']);net=root(stats[a+'total']);arc=inc+prior_row.get(a+'_arc',0.)
                x.update({a+'_net':net,a+'_increment':inc,a+'_arc':arc,a+'_directness':ratio(net,arc),
                          a+'_turn':cosine(stats[a+'dot'],stats[a+'2'],stats[a+'prior']),
                          a+'_radial':cosine(stats[a+'out'],stats[a+'2'],stats[a+'old'])})
            if 'cross' in stats:
                x.update(step_cos=cosine(stats['cross'],stats['A2'],stats['B2']),
                         total_cos=cosine(stats['parallel'],stats['Atotal'],stats['Btotal']),
                         separation=root(stats['gap']),shared_count=int(stats['count']))
            table[key]=x
        for name in names['B']:
            data={};moved={};net={}
            for a in ('B' if name.startswith('joint.') else 'AB'):
                y=now[a][name].double();x=old[a][name].double();z=init[a][name].double()
                prev=(x-prior[a][name]) if prior else torch.zeros_like(x)
                moved[a]=y-x;net[a]=y-z;data[a]=(moved[a],net[a],prev,x-z)
            def measure(sl):
                r=Counter()
                for a,(v,w,b,c) in data.items():
                    for k,x in [('2',v),('total',w),('prior',b),('old',c)]:r[a+k]=float(x[sl].square().sum())
                    r[a+'dot']=float((v[sl]*b[sl]).sum());r[a+'out']=float((v[sl]*c[sl]).sum())
                if 'A' in data:
                    r['cross']=float((moved['A'][sl]*moved['B'][sl]).sum());r['parallel']=float((net['A'][sl]*net['B'][sl]).sum())
                    r['gap']=float((net['A'][sl]-net['B'][sl]).square().sum());r['count']=net['A'][sl].numel()
                return r
            r=measure(Ellipsis);make('tensor:'+name,r)
            for g in group_names(name):
                # Shared is explicitly the intersection. Never compare an extra branch to missing A weights.
                if g=='all':
                    if 'A' in data:acc['shared'].update(r)
                else:acc[g].update(r)
            if name in ('joint.readout.2.weight','joint.readout.2.bias'):
                acc['joint.request'].update(measure(slice(0,131)));acc['joint.edge_price'].update(measure(slice(131,None)))
        for g,r in acc.items():make('module:'+g,r)
        for k,x in table.items():
            assert all(v is None or math.isfinite(v) for v in x.values())
            assert all(abs(v)<=1.000001 for name,v in x.items() if name.endswith(('turn','radial','directness','cos')) and v is not None)
        totals=table['module:shared'];assert totals['shared_count']==73441713
        for a in 'AB':
            m=read(job/'tracking'/a/f'modules_{t:03d}.json')['groups']
            for k in ('backbone','inputs','heads','L01','L18'):
                assert math.isclose(m[k]['from_zero'],table['module:'+k][a+'_net'],abs_tol=1.e-7)
        print(start,t,*(round(totals[k],4) for k in ['step_cos','total_cos','A_directness','B_directness']),len(table))
        publish(src,dict(start=start,end=t,rows=table,code=code,at=time.time()));last=table


if __name__=='__main__':
    name,n=sys.argv[1:];job=R/name;assert job.parent==R and name.startswith('job') and not os.environ['CUDA_VISIBLE_DEVICES']
    compare(job,int(n))
