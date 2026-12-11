"""Checkpointed SMC initialization and first-collision bridge; never edits frozen data."""
import argparse,json,time,os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
from numba import set_num_threads
from measured_flight_model import MeasuredModel,LOW,HIGH,draw_prior,base_logprior
from record_geometry import ROOT

def systematic(rng,w,n=None):
    n=len(w) if n is None else n
    return np.searchsorted(np.cumsum(w),(rng.random()+np.arange(n))/n)

def pack(x,target):
    y=x.copy();v=target-x[:,18:21];d=np.linalg.norm(v,axis=1)
    y[:,21]-=np.log(d);y[:,22]-=np.rad2deg(np.arctan2(v[:,0],v[:,1]));y[:,23]-=np.rad2deg(np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1])))
    return y

def unpack(y,target):
    x=y.copy();v=target-x[:,18:21];d=np.linalg.norm(v,axis=1)
    x[:,21]+=np.log(d);x[:,22]+=np.rad2deg(np.arctan2(v[:,0],v[:,1]));x[:,23]+=np.rad2deg(np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1])))
    return x

def checkpoint(path,x,v,qv,beta,scales,rng,history,settings,complete=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    generation=str(time.time_ns())
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,augmented_samples=x,values=v,source_values=qv,samples=(np.c_[x[:,:11],v[:,6],x[:,12:]] if settings['hard'] else x),beta=beta,scales=scales,checkpoint_generation=generation)
    os.replace(tmp,path)
    info={'checkpoint_generation':generation,'complete':complete,'status':'conditional_first_collision_posterior_pending_validation' if complete and settings['hard'] else 'initialization_only_not_scientific_result','settings':settings,'history':history,'rng_state':rng.bit_generator.state,'distance_q05_q10_q50_q90_q95':np.quantile(v[:,2],[.05,.1,.5,.9,.95]).tolist(),'unique_particles':len(np.unique(x,axis=0))}
    temp=path.with_suffix('.tmp.json');temp.write_text(json.dumps(info,indent=2)+'\n');os.replace(temp,path.with_suffix('.json'))

def run(a):
    set_num_threads(a.threads);rng=np.random.default_rng(a.seed);start=time.time();root=ROOT/'results'/a.root
    model=MeasuredModel(root,hard=a.hard,kernel=a.kernel,dt=a.dt,aux_sigma=a.aux_sigma)
    source=MeasuredModel(root,hard=False,kernel=a.kernel);target=model.xyz.mean(axis=(0,1))
    settings={'hard':a.hard,'particles':a.particles,'seed':a.seed,'moves':a.moves,'final_moves':a.final_moves,'kernel':a.kernel,'dt':a.dt,'aux_sigma':a.aux_sigma,'root':a.root,**model.settings}
    out=root/'runs'/f'{a.label}_{a.seed}.npz';n=a.particles
    if a.resume and out.exists():
        d=np.load(out);x=d['augmented_samples'];v=d['values'];qv=d['source_values'];beta=float(d['beta']);scales=d['scales'];meta=json.loads(out.with_suffix('.json').read_text());history=meta['history'];rng.bit_generator.state=meta['rng_state'];print('RESUMED',out,beta,flush=True)
    elif a.hard:
        d=np.load(a.source);x=d['samples'].copy();qv=source.evaluate(x);v=model.evaluate(x);ok=np.isfinite(v[:,1]);print('source particles with first contact on observed cable',int(ok.sum()),'/',len(x),flush=True)
        if ok.sum()<40:raise ValueError('Insufficient overlap with first-contact target')
        x=x[ok];qv=qv[ok];v=v[ok];idx=systematic(rng,np.ones(len(x))/len(x),n);x=x[idx].copy();v=v[idx].copy();qv=qv[idx].copy();beta=0.;scales=np.array([.15,.15,.6,.3,.15]);history=[]
    else:
        x=draw_prior(rng,n*5);v=model.evaluate(x);bp=np.array([base_logprior(z) for z in x]);lr=v[:,0]-bp;lr[~np.isfinite(v[:,1])]=-np.inf
        if not np.any(np.isfinite(lr)):raise ValueError('No finite starting particles')
        w=np.exp(lr-logsumexp(lr));idx=rng.choice(len(x),n,replace=True,p=w);x=x[idx].copy();v=v[idx].copy();qv=np.zeros_like(v);beta=0.;scales=np.array([.5,.5,.6,.5,.4]);history=[]
    groups=[np.arange(29),np.arange(12),np.r_[11:18,25:29],np.arange(18,25),np.r_[0:4,11:15]]
    def target_log(vv,qq,b):
        if not a.hard:return vv[:,0]+b*vv[:,1]
        if b>=1:return vv[:,0]+vv[:,1]
        return (1-b)*(qq[:,0]+qq[:,1])+b*(vv[:,0]+vv[:,1])
    step=max([h['stage'] for h in history] or [0])
    final_done=max([h.get('final_moves_done',0) for h in history] or [0])
    while beta<1-1e-10 or final_done<a.final_moves:
        tempering=beta<1-1e-10
        if tempering:
            ll=(v[:,0]+v[:,1]-qv[:,0]-qv[:,1]) if a.hard else v[:,1]
            def ess(b):
                w=np.exp((b-beta)*ll-logsumexp((b-beta)*ll));return 1/np.sum(w*w)
            new=1. if ess(1.)>=.8*n else brentq(lambda b:ess(b)-.8*n,beta+1e-13,1.,xtol=1e-12)
            ww=np.exp((new-beta)*ll-logsumexp((new-beta)*ll));ix=systematic(rng,ww);x=x[ix].copy();v=v[ix].copy();qv=qv[ix].copy();beta=new
        u=pack(x,target);jit=(HIGH-LOW)*.00005;jit[21:24]=[1e-5,1e-4,1e-4]
        cov=np.cov(u,rowvar=False)+np.diag(jit*jit)
        ch=[np.linalg.cholesky(cov[np.ix_(g,g)])*(2.38/np.sqrt(len(g)))*s for g,s in zip(groups,scales)]
        ac=np.zeros(5);tr=np.zeros(5);nm=a.moves if tempering else min(50,a.final_moves-final_done)
        for k in range(nm):
            gi=k%5;g=groups[gi];uu=u.copy();uu[:,g]+=rng.normal(size=(n,len(g)))@ch[gi].T;prop=unpack(uu,target)
            vv=model.evaluate(prop);qq=source.evaluate(prop) if a.hard and beta<1 else np.zeros_like(vv)
            with np.errstate(invalid='ignore'):
                diff=target_log(vv,qq,beta)-target_log(v,qv,beta)
            accept=(np.log(rng.random(n))<diff)&np.isfinite(vv[:,1]);x[accept]=prop[accept];u[accept]=uu[accept];v[accept]=vv[accept];qv[accept]=qq[accept];ac[gi]+=accept.sum();tr[gi]+=n
        rates=ac/np.maximum(tr,1);scales=np.clip(scales*np.exp(.8*(rates-.25)),.01,1.4)
        if tempering:step+=1
        else:final_done+=nm
        rec={'stage':step,'beta':float(beta),'final_moves_done':final_done,'acceptance':rates.tolist(),'distance_q05_q50_q95':np.quantile(v[:,2],[.05,.5,.95]).tolist(),'seconds':round(time.time()-start,1)};history.append(rec)
        checkpoint(out,x,v,qv,beta,scales,rng,history,settings)
        if step%4==0 or not tempering or beta>=1:print(json.dumps(rec),flush=True)
        if step>180:raise RuntimeError('Tempering did not finish; checkpoint retained')
    checkpoint(out,x,v,qv,beta,scales,rng,history,settings,complete=True);print('FINISHED',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='inference_primary');p.add_argument('--hard',action='store_true');p.add_argument('--source',type=Path);p.add_argument('--label',default='soft');p.add_argument('--seed',type=int,default=202610175);p.add_argument('--particles',type=int,default=2048);p.add_argument('--moves',type=int,default=60);p.add_argument('--final-moves',type=int,default=400);p.add_argument('--kernel',type=float,default=.125);p.add_argument('--dt',type=float,default=.01);p.add_argument('--aux-sigma',type=float,default=.005);p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true');run(p.parse_args())
