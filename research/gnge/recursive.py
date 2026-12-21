"""Repeated generator updates with fresh validation per update and final sealed test.
Also compare amortized end-to-end CPU process time, a measured but noisy budget.
"""
import argparse,json,time
import numpy as np
from nonlinear import H,D,init,fit,pack,align,gen,generated,family,task,mse

def one(seed):
    rng=np.random.default_rng(seed); f=family(rng); other=family(rng); ref=init(rng,H); anchors=rng.normal(size=(128,D)); zs=[]; ws=[]; stages=[]; versions=[]; active=None
    t0=time.process_time()
    for stage in range(4):
        for _ in range(12):
            z,x,y,_,_=task(rng,f); zs.append(z); ws.append(pack(align(fit(init(rng,H),x,y,60),ref,anchors)))
        proposal=gen(np.array(zs),np.array(ws)); dev=[task(rng,f) for _ in range(12)]
        def score(g): return float(np.mean([mse(fit(generated(g,z,H),x[:48],y[:48],12),x[48:],y[48:]) for z,x,y,_,_ in dev]))
        new=score(proposal); old=None if active is None else score(active); accepted=old is None or new<old
        if accepted: active=proposal
        versions.append(active.copy()); stages.append({'stage':stage,'sources':len(zs),'old_dev':old,'new_dev':new,'accepted':bool(accepted)})
    source_cpu=time.process_time()-t0
    # All versions frozen before any final target data are sampled. Timing covers source fitting,
    # alignment, generator, validation, gate, and training; excludes benchmark evaluation and setup.
    out={}; targets=72
    for name,ff,shift,width in [('related',f,0,H),('wider_shifted',f,1.5,12),('unrelated',other,0,H)]:
        losses={k:[] for k in ('initial_generator','final_generator','adaptive','random_cpu')}; cpug=[]; cpur=[]; steps=[]
        for _ in range(24):
            z,x,y,xt,yt=task(rng,ff,shift); r=init(rng,width)
            losses['initial_generator'].append(mse(fit(generated(versions[0],z,width),x,y,12),xt,yt)); losses['final_generator'].append(mse(fit(generated(active,z,width),x,y,12),xt,yt))
            t=time.process_time(); w=generated(active,z,width); ps=[r,w]; choice=int(np.argmin([mse(fit(p,x[:48],y[:48],6),x[48:],y[48:]) for p in ps])); end=fit(ps[choice],x,y,12); budget=time.process_time()-t+source_cpu/targets; cpug.append(budget); losses['adaptive'].append(mse(end,xt,yt))
            # Random gets at least this time, measured in 4-update increments. Cap prevents hang.
            t=time.process_time(); p=r; n=0
            while time.process_time()-t<budget and n<4096:
                p=fit(p,x,y,4); n+=4
            cpur.append(time.process_time()-t); steps.append(n); losses['random_cpu'].append(mse(p,xt,yt))
        out[name]={'mse':{k:float(np.mean(v)) for k,v in losses.items()},'adaptive_cpu_including_amortized_source':sum(cpug),'random_cpu':sum(cpur),'random_steps_mean':float(np.mean(steps)),'min_random_steps':min(steps)}
    return {'seed':seed,'stages':stages,'source_cpu':source_cpu,'splits':out}
def run(seeds=8):
    if seeds<2: raise ValueError('need >=2 seeds')
    rows=[one(7100+i) for i in range(seeds)]
    return {'runs':rows,'accepted_updates_after_initial':sum(sum(s['accepted'] for s in r['stages'][1:]) for r in rows),'attempted_updates_after_initial':3*seeds,'summary':{s:{'mse':{m:float(np.mean([r['splits'][s]['mse'][m] for r in rows])) for m in rows[0]['splits'][s]['mse']},'final_better_than_initial_seeds':sum(r['splits'][s]['mse']['final_generator']<r['splits'][s]['mse']['initial_generator'] for r in rows),'adaptive_cpu':sum(r['splits'][s]['adaptive_cpu_including_amortized_source'] for r in rows),'random_cpu':sum(r['splits'][s]['random_cpu'] for r in rows)} for s in rows[0]['splits']},'promotion':False,'note':'CPU timing is noisy and machine-specific; random baseline rounded up to four-step blocks; synthetic task families only.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=8);p.add_argument('--output',default='recursive_report.json');a=p.parse_args();open(a.output,'w').write(json.dumps(run(a.seeds),indent=2,allow_nan=False))
