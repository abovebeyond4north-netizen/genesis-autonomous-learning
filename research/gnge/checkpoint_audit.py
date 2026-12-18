"""Read public safetensors checkpoints, record provenance and layer trajectories; never unpickle."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def analyze(paths):
    if len(paths)<2: raise ValueError('at least two checkpoints required')
    previous=None; initial=None; output=[]
    for path in paths:
        current={k:v.astype(np.float64) for k,v in load_file(str(path)).items()}
        if not current or any(not np.isfinite(v).all() for v in current.values()): raise ValueError('invalid tensor values')
        if initial is None: initial=current
        if set(current)!=set(initial) or any(v.shape!=initial[k].shape for k,v in current.items()): raise ValueError('checkpoint tensor mismatch')
        layers={}
        for k,v in current.items():
            norm=float(np.linalg.norm(v.ravel())); i=initial[k]; ni=float(np.linalg.norm(i.ravel()))
            layers[k]={'shape':list(v.shape),'mean':float(v.mean()),'std':float(v.std()),'l2':norm,'absolute_initial_delta':float(np.linalg.norm((v-i).ravel())), 'relative_initial_delta':None if ni==0 else float(np.linalg.norm((v-i).ravel())/ni), 'absolute_previous_delta':None if previous is None else float(np.linalg.norm((v-previous[k]).ravel())), 'relative_previous_delta':None if previous is None or not np.linalg.norm(previous[k].ravel()) else float(np.linalg.norm((v-previous[k]).ravel())/np.linalg.norm(previous[k].ravel())), 'cosine_initial':float(np.vdot(v,i)/(norm*ni)) if norm*ni>0 else None}
        output.append({'file':str(path),'sha256':digest(path),'parameters':sum(v.size for v in current.values()),'layers':layers}); previous=current
    return output

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',default='EleutherAI/pythia-14m'); p.add_argument('--steps',type=int,nargs='+',default=[0,1000,10000]); p.add_argument('--local',nargs='+'); p.add_argument('--output',default='checkpoint_report.json'); a=p.parse_args()
    if a.local: paths=a.local; source={'local':True}
    else:
        from huggingface_hub import HfApi,hf_hub_download
        if sorted(set(a.steps))!=a.steps or len(a.steps)<2 or a.steps[0]<0: raise ValueError('steps must be strictly ascending')
        api=HfApi(); refs=[api.model_info(a.repo,revision=f'step{s}').sha for s in a.steps]
        paths=[hf_hub_download(a.repo,'model.safetensors',revision=r) for r in refs]; source={'repo':a.repo,'steps':a.steps,'revisions':refs}
    result={'source':source,'checkpoints':analyze(paths),'production_promotion':False}
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__': main()
