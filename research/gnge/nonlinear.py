"""Nonlinear, permutation-aware, compute-accounted initialization research."""
import argparse, json, time
import numpy as np
from scipy.optimize import linear_sum_assignment

D,Z,H=5,3,8
RATE=.04

def init(rng,h):
    return (rng.normal(0,1/np.sqrt(D),(D,h)),np.zeros(h),rng.normal(0,1/np.sqrt(h),h),np.zeros(1))
def predict(p,x):
    a,b,c,d=p; return np.tanh(x@a+b)@c+d

def fit(p,x,y,steps):
    a,b,c,d=(q.copy() for q in p)
    for _ in range(steps):
        h=np.tanh(x@a+b); e=(h@c+d-y)/len(x); g=e[:,None]*c*(1-h*h)
        a-=RATE*x.T@g; b-=RATE*g.sum(0); c-=RATE*h.T@e; d-=RATE*e.sum()
    return a,b,c,d

def pack(p): return np.concatenate([a.ravel() for a in p])
def unpack(v,h=H): return v[:D*h].reshape(D,h),v[D*h:(D+1)*h],v[(D+1)*h:(D+2)*h],v[-1:]
def align(p,ref,anchors):
    a,b,c,d=p; ra,rb,_,_=ref
    v=np.tanh(anchors@a+b); u=np.tanh(anchors@ra+rb)
    # normalized activation cosine; tanh permits signed permutations.
    corr=(u.T@v)/(np.linalg.norm(u,axis=0)[:,None]*np.linalg.norm(v,axis=0)[None,:]+1e-12)
    rows,cols=linear_sum_assignment(-abs(corr)); order=cols[np.argsort(rows)]
    sign=np.where(corr[np.arange(len(order)),order]>=0,1.,-1.)
    return a[:,order]*sign,b[order]*sign,c[order]*sign,d.copy()
def widen(p,width):
    a,b,c,d=p; h=len(b)
    if width<h: raise ValueError('only widening supported')
    i=np.arange(width)%h; counts=np.bincount(i,minlength=h)
    return a[:,i].copy(),b[i].copy(),c[i]/counts[i],d.copy()
def gen(z,w):
    x=np.column_stack((np.ones(len(z)),z)); reg=np.diag([0]+[.2]*Z)
    return np.linalg.solve(x.T@x+reg,x.T@w)
def generated(g,z,width): return widen(unpack(np.r_[1.,z]@g),width)
def family(rng): return rng.normal(0,.7,(D,H)),rng.normal(0,.3,H),rng.normal(0,.6,(Z,H)),rng.normal(0,.3,H)
def task(rng,f,shift=0,n=64):
    a,b,m,c=f; z=rng.normal(size=Z)+shift; p=(a,b,z@m+c,np.zeros(1))
    x=rng.normal(size=(n,D)); xt=rng.normal(size=(128,D))
    return z,x,predict(p,x)+rng.normal(0,.05,n),xt,predict(p,xt)
def mse(p,x,y): return float(np.mean((predict(p,x)-y)**2))

def one(seed):
    rng=np.random.default_rng(seed); f=family(rng); other=family(rng); ref=init(rng,H); anchors=rng.normal(size=(128,D))
    zs=[]; ws=[]; raw=[]; checkpoints=[]
    t0=time.perf_counter()
    for j in range(48):
        z,x,y,_,_=task(rng,f); p=init(rng,H); start=p
        for k in range(3):
            p=fit(p,x,y,20)
            if j==0: checkpoints.append({'step':20*(k+1),'distance_from_init':float(np.linalg.norm(pack(p)-pack(start))), 'train_mse':mse(p,x,y)})
        zs.append(z); raw.append(pack(p)); ws.append(pack(align(p,ref,anchors)))
    g1=gen(np.array(zs[:24]),np.array(ws[:24])); g2=gen(np.array(zs),np.array(ws)); gu=gen(np.array(zs),np.array(raw))
    gm=gen(np.array(zs)[::-1],np.array(ws)); source_seconds=time.perf_counter()-t0
    # Separate development tasks; final test tasks never select the generator.
    dev=[task(rng,f) for _ in range(12)]
    def score(g): return np.mean([mse(fit(generated(g,z,H),x[:48],y[:48],12),x[48:],y[48:]) for z,x,y,_,_ in dev])
    s1,s2=score(g1),score(g2); accepted=bool(s2<s1); g=g2 if accepted else g1
    # Source work is amortized over 72 targets. Charge all 48*60*64 source and 24*12*48 dev training examples.
    # Width-normalized costs count hidden-unit/example updates; not exact FLOPs or wall-clock parity.
    source_work=48*60*64*H+24*12*48*H
    splits={}; timing={}
    for label,ff,shift,width in [('related',f,0,H),('wider_shifted',f,1.5,12),('unrelated',other,0,H)]:
        losses={k:[] for k in ['random12','shared12','unaligned12','shuffled12','generated12','random_budget','gated_budget']}; times={k:0. for k in losses}; selections=0
        # Gate: two 6-step candidates on 48 examples + 12 final updates on 64.
        gate_work=(2*6*48+12*64)*width
        baseline_steps=int(np.ceil((source_work/72+gate_work)/(64*width)))
        for _ in range(24):
            z,x,y,xt,yt=task(rng,ff,shift); r=init(rng,width); w=generated(g,z,width)
            starts={'random12':(r,12),'shared12':(widen(ref,width),12),'unaligned12':(generated(gu,z,width),12),'shuffled12':(generated(gm,z,width),12),'generated12':(w,12),'random_budget':(r,baseline_steps)}
            for name,(p,n) in starts.items():
                t=time.perf_counter(); out=fit(p,x,y,n); times[name]+=time.perf_counter()-t; losses[name].append(mse(out,xt,yt))
            t=time.perf_counter(); candidates=[r,w]; scores=[mse(fit(p,x[:48],y[:48],6),x[48:],y[48:]) for p in candidates]; choice=int(np.argmin(scores)); selections+=choice
            out=fit(candidates[choice],x,y,12); times['gated_budget']+=time.perf_counter()-t; losses['gated_budget'].append(mse(out,xt,yt))
        splits[label]={'mse':{k:float(np.mean(v)) for k,v in losses.items()},'selected_generated':selections,'random_budget_steps':baseline_steps,'gate_work':gate_work,'random_budget_work':baseline_steps*64*width}; timing[label]=times
    return {'seed':seed,'splits':splits,'recursive_update':{'accepted':accepted,'old_dev_mse':float(s1),'new_dev_mse':float(s2)},'source_work':source_work,'source_seconds':source_seconds,'target_seconds':timing,'example_trajectory':checkpoints}

def run(seeds=8):
    if seeds<2: raise ValueError('need >=2 seeds')
    runs=[one(2200+i) for i in range(seeds)]; summary={}; rng=np.random.default_rng(883)
    for s in runs[0]['splits']:
        vals={m:float(np.mean([r['splits'][s]['mse'][m] for r in runs])) for m in runs[0]['splits'][s]['mse']}; delta=np.array([r['splits'][s]['mse']['random_budget']-r['splits'][s]['mse']['gated_budget'] for r in runs]); boot=delta[rng.integers(0,seeds,(4000,seeds))].mean(1)
        summary[s]={'mse':vals,'gate_vs_budget_delta_95ci':np.quantile(boot,[.025,.975]).tolist(),'gate_seed_wins':int((delta>0).sum()),'generated_selected':sum(r['splits'][s]['selected_generated'] for r in runs),'target_count':24*seeds,'random_budget_steps':runs[0]['splits'][s]['random_budget_steps']}
    return {'summary':summary,'runs':runs,'recursive_accepts':sum(r['recursive_update']['accepted'] for r in runs),'cost_model':'hidden-unit x example x gradient update; includes source and dev gradient work, excludes alignment, generator solves, inference and scoring; runtime reported separately','production_promotion':False}
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=8); p.add_argument('--output',default='nonlinear_report.json'); a=p.parse_args()
    with open(a.output,'w') as f: json.dump(run(a.seeds),f,indent=2,allow_nan=False)
