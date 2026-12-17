"""Read committed training receipts. A zero-response model is the diagnostic null."""
from collections import defaultdict,Counter
from statistics import mean,median
from pathlib import Path
import os,json,time,sys,math

ROOT=Path(os.environ['TMPDIR']).parent
HEADS=['translation','rotation','torsion','frame_t','frame_r','chi']
def read(f):return json.loads(f.read_bytes())
def avg(x):return mean(x) if x else None


def span(rows):
    term=defaultdict(list);active=Counter();err=defaultdict(list);branches=defaultdict(list)
    nodes=defaultdict(list);blocks=defaultdict(list);changes=[];end=[];clean=[];solves=[]
    for row in rows:
        for k,v in row['terms'].items():term[k].extend([v]*row['den'][k]);active[k]+=1
        for k,v in row['branch'].items():branches[k].append(v)
        for u in row['rows']:
            if u['slot']['kind']=='T':clean.append(sum(u['heads']))
            for (j,n),(dot,y2,v2) in zip(sorted(u['axes'],key=lambda z:z[0]),u.get('dot',[]),strict=True):
                if y2<1.e-10:continue
                for key in (HEADS[j],'all'):
                    # Units are h/s on both sides. Error ratio 1 is identical predictions.
                    err[key].append((y2+v2-2.*dot,y2,dot,v2))
            if 'end' in u:end.extend(u['end'])
            for v in u.get('proposals',[]):
                changes.append(v['delta']);solves.append(v['solve'][-1]);nodes['raw_request'].append(v['b']);nodes['assigned'].append(v['linear'])
    for k,events in err.items():
        e,t,d,v=zip(*events)
        blocks[k]=dict(n=len(t),relative_squared=sum(e)/sum(t),better=sum(a<b for a,b in zip(e,t)),
              projection=sum(d)/sum(t),positive=sum(z>0 for z in d),zero=sum(z<=1.e-12 for z in v),
              median_ratio=median(a/b for a,b in zip(e,t)))
    return dict(n=len(rows),from_step=rows[0]['step'],to_step=rows[-1]['step'],terms={k:mean(x) for k,x in term.items()},
                activated=dict(active),count={k:len(v) for k,v in term.items()},anchor=avg(clean),response=blocks,
                clipped=sum(r['preclip']>1. for r in rows),avg_preclip=mean(r['preclip'] for r in rows),
                cost={k:mean(v) for k,v in branches.items()},stepsize={k:mean(v) for k,v in zip(HEADS,zip(*changes))},
                end_terms=[mean(y) for y in zip(*end)],adapter={k:mean(v) for k,v in nodes.items()},
                mean_solver_iterations=avg(solves),mean_wall=mean(r['wall'] for r in rows),peak=max(r['peak'] for r in rows))


def logs(job,arm):
    fs=sorted((job/'train'/arm/'steps').glob('*.json'));data=[read(p) for p in fs]
    assert all(v['step']==int(p.stem) and v['seen']==6*v['step'] for v,p in zip(data,fs))
    return data


def train_report(rows):
    assert [q['step'] for q in rows]==list(range(1,601))
    assert sum(v['den']['clean']+2*v['den']['response'] for v in rows)==3600
    all_rows=span(rows);assert all_rows['count']==dict(clean=2172,response=714,common=714,step=642,end=108)
    assert all_rows['activated']['end']==36
    base={};errors=defaultdict(list)
    for r in rows:
        for u in r['rows']:
            s=u['slot']
            if s['kind']!='T':continue
            key=(s['p'],s['k'])
            if s['c']==0:base[key]=(s['f'],u['heads'])
            else:
                f,old=base.pop(key);assert f==s['f']
                for k,a,b in zip(HEADS+['sum'],[*old,sum(old)],[*u['heads'],sum(u['heads'])]):errors[k].append((a,b))
    assert not base and len(errors['sum'])==360
    def stats(v):return dict(n=len(v),median_first=median(a for a,b in v),median_second=median(b for a,b in v),better=sum(a>b for a,b in v))
    return dict(total=all_rows,quarter=[span(rows[i:i+150]) for i in range(0,600,150)],
        anchors={k:stats(v) for k,v in errors.items()},rollup=[span(rows[i:i+30]) for i in range(0,600,30)])


def status(job):
    p=read(job/'progress.json');print('stage',p['stage'],p.get('count'),time.strftime('%H:%M:%S'),flush=True)
    for flag in ['error','restore_error','verified_resume','gpu_done','report','scoring_error']:
        if (job/(flag+'.json')).exists():print(flag)
    for arm in 'AB':
        rows=logs(job,arm)
        if not rows:continue
        x=span(rows[-30:]);r=x['response'].get('all',{})
        print(arm,x['to_step'],'last',x['n'],'updates:',{k:round(v,4) for k,v in x['terms'].items()},
              'vs flat',round(r.get('relative_squared',0.),4),r.get('better'),r.get('n'),
              'wall',round(x['mean_wall'],2),'peak_GB',round(x['peak']/1.e9,2),flush=True)


if __name__=='__main__':
    job=ROOT/sys.argv[1];assert job.parent==ROOT and job.name.startswith('job')
    if len(sys.argv)>2:
        goal=sys.argv[2];until=time.monotonic()+int(sys.argv[3])
        while time.monotonic()<until:
            p=read(job/'progress.json')
            if any((job/f'{key}.json').exists() for key in ('error','restore_error','report')) or list(job.glob('scoring_error_*.json')):break
            if goal.isdigit() and (p['stage']!='train' or min(p['count'].values())>=int(goal)):break
            if not goal.isdigit() and (job/(goal+'.json')).is_file():break
            if p['stage'] in ['train','infer'] and time.time()-p['time']>240:break
            time.sleep(5)
    status(job)
