"""Reproduce an assumption-explicit posterior; defaults are saved in the report.
Run: python src/run_camera_uncertainty.py --prepare
Then: python src/run_camera_uncertainty.py --label reference --seed 20261008
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
from scipy.optimize import brentq
from camera_uncertainty_model import Model,draw_prior,distances,LOW,HIGH,NAMES,NORMAL_INDEX,NORMAL_MEAN,NORMAL_SD,base_logprior
from numba import set_num_threads

def weighted_q(x,w,q=(.05,.1,.5,.9,.95)):
    i=np.argsort(x);return np.interp(q,(np.cumsum(w[i])-.5*w[i])/np.sum(w),x[i]).tolist()
def resample(rng,w):
    p=(rng.random()+np.arange(len(w)))/len(w);return np.searchsorted(np.cumsum(w),p)
def prepare(root,n=100000):
    rng=np.random.default_rng(731010);x=draw_prior(rng,n);t=time.time();d=distances(x);print('physics cloud',n,'seconds',time.time()-t,flush=True)
    tab=pd.read_csv(root/'statcast_distance_prior.csv');assert not ((tab.game_pk==849830)&(tab.at_bat_number==76)).any()
    emp=tab.target_adjusted_distance_ft.to_numpy();w=tab.kernel_weight.to_numpy();w/=w.sum();bins=np.arange(0,651,.5);grid=(bins[:-1]+bins[1:])/2
    base=gaussian_filter1d(np.histogram(d,bins)[0].astype(float),6);base/=base.sum()*.5
    target=gaussian_filter1d(np.histogram(emp,bins,weights=w)[0],6);target/=target.sum()*.5
    ratio=np.log(np.maximum(target,1e-15))-np.log(np.maximum(base,1e-15))
    np.savez_compressed(root/'distance_density.npz',grid=grid,log_ratio=ratio,physical_density=base,empirical_density=target)
    iw=np.exp(np.interp(d,grid,ratio));iw/=iw.sum()
    # Keep a compact resampled no-camera ensemble with physical shapes for identical wall evaluation.
    choose=rng.choice(n,size=12000,replace=True,p=iw);np.savez_compressed(root/'no_camera_samples.npz',samples=x[choose].astype('float32'),distance=d[choose],weights=np.full(len(choose),1/len(choose)))
    summary={'n_physics_cloud':n,'seed':731010,'empirical_rows':len(emp),'empirical_effective_comparables':float(1/np.sum(w*w)),'density_smoothing_bandwidth_ft':3.,'empirical_quantiles_ft':weighted_q(emp,w),'matched_physics_quantiles_ft':weighted_q(d,iw),'physics_importance_ess':float(1/np.sum(iw*iw)),'target_play_excluded':True,'recorded_target_distance_used':False}
    (root/'prior_calibration.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

def smc(model,seed,n=2048,moves=25,label='reference'):
    rng=np.random.default_rng(seed);start=time.time();x=draw_prior(rng,n*3);v=model.evaluate(x);base=np.array([base_logprior(a) for a in x]);lr=v[:,0]-base
    valid=np.isfinite(v[:,1]);lr[~valid]=-np.inf
    if valid.sum()<n:print('feasible starting particles',valid.sum(),'of',len(x),flush=True)
    w=np.exp(lr-logsumexp(lr));idx=rng.choice(len(x),size=n,replace=True,p=w);x=x[idx].copy();v=v[idx].copy();beta=0.;stages=[];logZ=logsumexp(lr)-np.log(len(lr));
    groups=[np.arange(len(LOW)),np.arange(12),np.r_[11:18,25:29],np.arange(18,25),np.r_[0:4,11:15]];scales=np.array([.7,1.,.7,1.,.8]);step=0
    while beta<1-1e-10:
        ll=v[:,1]
        def ess_at(b):
            zz=(b-beta)*ll;ww=np.exp(zz-logsumexp(zz));return 1/np.sum(ww*ww)
        new=1. if ess_at(1.)>=.8*n else brentq(lambda b:ess_at(b)-.8*n,beta+1e-12,1.,xtol=1e-11)
        z=(new-beta)*ll;logZ+=logsumexp(z)-np.log(n);w=np.exp(z-logsumexp(z));ix=resample(rng,w);x=x[ix].copy();v=v[ix].copy();beta=new
        # Frozen covariances within each invariant Metropolis sweep; rescaled only between stages.
        covariance=np.cov(x,rowvar=False)+np.diag(((HIGH-LOW)*.0003)**2)
        chol=[np.linalg.cholesky(covariance[np.ix_(g,g)])*(2.38/np.sqrt(len(g)))*s for g,s in zip(groups,scales)]
        accept=np.zeros(len(groups));trials=np.zeros(len(groups));
        for k in range(moves):
            gi=k%len(groups);g=groups[gi];prop=x.copy();prop[:,g]+=rng.normal(size=(n,len(g)))@chol[gi].T
            vv=model.evaluate(prop);diff=vv[:,0]+beta*vv[:,1]-v[:,0]-beta*v[:,1];ok=np.log(rng.random(n))<diff;ok &= np.isfinite(vv[:,1]);x[ok]=prop[ok];v[ok]=vv[ok];accept[gi]+=ok.sum();trials[gi]+=n
        rates=accept/np.maximum(trials,1);scales=np.clip(scales*np.exp(.5*(rates-.25)),.12,1.8);step+=1
        rec={'stage':step,'beta':float(beta),'acceptance':rates.tolist(),'distance_q':np.quantile(v[:,2],[.1,.5,.9]).tolist(),'impact_height_q':np.quantile(v[:,3],[.1,.5,.9]).tolist(),'log_likelihood_max':float(v[:,1].max()),'seconds':round(time.time()-start,1)};stages.append(rec)
        if step%4==0 or beta>=1:print(json.dumps(rec),flush=True)
        if step>160:raise RuntimeError('Tempering failed to reach posterior within160 stages')
    # Extra invariant sweeps at the final target reduce ancestry duplication.
    for outer in range(4):
        covariance=np.cov(x,rowvar=False)+np.diag(((HIGH-LOW)*.0003)**2)
        chol=[np.linalg.cholesky(covariance[np.ix_(g,g)])*(2.38/np.sqrt(len(g)))*s for g,s in zip(groups,scales)]
        for k in range(moves):
            gi=k%len(groups);g=groups[gi];prop=x.copy();prop[:,g]+=rng.normal(size=(n,len(g)))@chol[gi].T;vv=model.evaluate(prop);ok=np.log(rng.random(n))<vv[:,0]+vv[:,1]-v[:,0]-v[:,1];ok &=np.isfinite(vv[:,1]);x[ok]=prop[ok];v[ok]=vv[ok]
    out=model.root/'runs';out.mkdir(exist_ok=True);name=f'{label}_{seed}';np.savez_compressed(out/(name+'.npz'),samples=x,values=v)
    info={'label':label,'seed':seed,'particles':n,'moves_per_stage':moves,'settings':model.settings,'stages':stages,'log_normalizing_estimate_without_common_gaussian_constants':float(logZ),'seconds':time.time()-start,'distance_q05_q10_q50_q90_q95':np.quantile(v[:,2],[.05,.1,.5,.9,.95]).tolist(),'impact_height_q05_q10_q50_q90_q95':np.quantile(v[:,3],[.05,.1,.5,.9,.95]).tolist(),'unique_particles':len(np.unique(x,axis=0))}
    (out/(name+'.json')).write_text(json.dumps(info,indent=2)+'\n');print('FINISHED',json.dumps({k:v for k,v in info.items() if k!='stages'}),flush=True)
    return x,v

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'data/reconstruction/uncertainty_model');ap.add_argument('--prepare',action='store_true');ap.add_argument('--particles',type=int,default=2048);ap.add_argument('--moves',type=int,default=25);ap.add_argument('--seed',type=int,default=20261008);ap.add_argument('--label',default='reference');ap.add_argument('--first-sys',type=float,default=8.);ap.add_argument('--second-sys',type=float,default=40.);ap.add_argument('--clearance-low',type=float,default=165.);ap.add_argument('--clearance-high',type=float,default=185.);ap.add_argument('--first-only',action='store_true');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--camera-index',type=int,default=-1);ap.add_argument('--propagated-motion',action='store_true');ap.add_argument('--motion-scale',type=float,default=1.);a=ap.parse_args();set_num_threads(a.threads)
    if a.prepare:prepare(a.root)
    else:
        model=Model(a.root,first_sys=a.first_sys,second_sys=a.second_sys,clearance_low=a.clearance_low,clearance_high=a.clearance_high,use_second=not a.first_only,propagated_motion=a.propagated_motion,motion_scale=a.motion_scale)
        if a.camera_index>=0:
            weights=np.full(len(model.data['camera_weights']),-1.e6);weights[a.camera_index]=0.;args=list(model.args);args[7]=weights;model.args=tuple(args);model.settings['camera_index']=a.camera_index
        smc(model,a.seed,a.particles,a.moves,a.label)
