"""Resumable fixed-kernel production after finite warmup, same physical target.

Each particle is an independent random-walk chain during production. Ensembles
from both preserved initializations seed four labelled groups; these labels
remain visible in the output. No production adaptation/resampling occurs.
"""
import argparse,json,time,os
from pathlib import Path
import numpy as np
from numba import set_num_threads
from record_geometry import ROOT,DATA
from marginal_flight_model import MarginalModel,pack,unpack,LOW,HIGH
from wall_marginal_audit import marginal_outcomes,quadrature

GROUPS=[np.r_[0:11,12:29],np.arange(11),np.r_[12:18,25:29],np.arange(18,25),np.r_[0:4,7:10,12:18]]

def run(a):
    set_num_threads(a.threads);dest=ROOT/'results/sampling_followup';runs=dest/'runs';runs.mkdir(parents=True,exist_ok=True)
    path=runs/f'marginal_{a.seed}.npz';model=MarginalModel(ROOT/'results/inference_primary_extended')
    rng=np.random.default_rng(a.seed);wall=np.array(json.loads((DATA/'uncertainty_model/wall_trace.json').read_text())['world_xy_ft'])
    offsets,weights=quadrature(21);started=time.time();trace=[];derived=[];steps=[]
    if a.resume and path.exists():
        z=np.load(path);u=z['coordinates'];x=z['samples'];v=z['values'];scales=z['scales'];done=int(z['moves_done']);labels=z['initial_group'];cov=z['proposal_covariance'];meta=json.loads(path.with_suffix('.json').read_text());rng.bit_generator.state=meta['rng_state'];history=meta['history']
        if 'trace_samples' in z:
            trace=list(z['trace_samples']);derived=list(z['trace_outcomes']);steps=z['trace_steps'].tolist()
    else:
        paths=[ROOT/'results/inference_primary_extended/runs/first_contact_202610179.npz',ROOT/'results/inference_repeat_extended/runs/first_contact_202610182.npz']
        sources=[np.load(p)['samples'] for p in paths];x=np.concatenate([sources[i//2][rng.choice(len(sources[i//2]),a.chains//4,replace=False)] for i in range(4)])
        labels=np.repeat(np.arange(4),a.chains//4);u=pack(x,model.xyz);x=unpack(u,model.xyz);v=model.evaluate(x)
        if not np.all(np.isfinite(v[:,1])):raise ValueError('Non-finite initial state')
        scales=np.array([.6,.6,.7,.7,.6]);done=0;history=[];cov=None
    n=len(x);accepted=np.zeros(5);tried=np.zeros(5)
    def save(complete=False):
        generation=str(time.time_ns());scientific=x.copy();scientific[:,11]=v[:,6]
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,samples=scientific,coordinates=u,values=v,scales=scales,moves_done=done,initial_group=labels,proposal_covariance=cov,checkpoint_generation=generation,trace_samples=np.array(trace),trace_outcomes=np.array(derived),trace_steps=np.array(steps))
        os.replace(tmp,path)
        meta={'checkpoint_generation':generation,'complete':complete,'warmup':a.warmup,'production':a.production,'thin':a.thin,'chains':n,'seed':a.seed,'physical_target_unchanged':True,'unit_jacobian_transform':True,'auxiliary_time_integrated':True,'production_kernel_fixed':True,'history':history,'rng_state':rng.bit_generator.state,'initial_group_sources':['primary','primary','repeat','repeat']}
        tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(meta,indent=2)+'\n');os.replace(tmp,path.with_suffix('.json'))
    while done<a.warmup+a.production:
        warm=done<a.warmup
        if warm or cov is None:
            floor=(HIGH-LOW)*.00002;floor[0]=.0001;floor[11]=1e-6;floor[21:24]=[1e-5,1e-4,1e-4]
            cov=np.cov(u,rowvar=False)+np.diag(floor*floor)
        ch=[np.linalg.cholesky(cov[np.ix_(g,g)])*(2.38/np.sqrt(len(g)))*s for g,s in zip(GROUPS,scales)]
        stop=min(done+100,a.warmup if warm else a.warmup+a.production)
        accepted[:]=0;tried[:]=0
        while done<stop:
            gi=done%5;g=GROUPS[gi];prop=u.copy();prop[:,g]+=rng.normal(size=(n,len(g)))@ch[gi].T
            xp=unpack(prop,model.xyz);vp=model.evaluate(xp)
            delta=vp[:,0]+vp[:,1]-v[:,0]-v[:,1];accept=(np.log(rng.random(n))<delta)&np.isfinite(vp[:,1])
            u[accept]=prop[accept];x[accept]=xp[accept];v[accept]=vp[accept];accepted[gi]+=accept.sum();tried[gi]+=n;done+=1
            if done>a.warmup and (done-a.warmup)%a.thin==0:
                scientific=x.copy();scientific[:,11]=v[:,6];trace.append(scientific);derived.append(marginal_outcomes(x,wall,offsets,weights));steps.append(done)
        rate=accepted/np.maximum(tried,1)
        if warm:scales=np.clip(scales*np.exp(.8*(rate-.25)),.02,2.)
        rec={'moves':done,'phase':'warmup' if warm else 'fixed_production','acceptance':rate.tolist(),'seconds':round(time.time()-started,1),'distance_group_medians':[float(np.median(v[labels==i,2])) for i in range(4)]}
        history.append(rec)
        if done%500==0 or done==a.warmup:save();print(json.dumps(rec),flush=True)
    save(True);print('FINISHED',path,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=202610190);p.add_argument('--chains',type=int,default=128);p.add_argument('--warmup',type=int,default=1500);p.add_argument('--production',type=int,default=12000);p.add_argument('--thin',type=int,default=20);p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true');run(p.parse_args())
