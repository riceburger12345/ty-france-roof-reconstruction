"""Rank/folded split R-hat and initial-monotone-sequence ESS.

Method reference: https://mc-stan.org/docs/reference-manual/analysis.html
Independent chain trajectories are the chain dimension; SMC particle rows are
never treated as consecutive MCMC iterations. Thinning is for storage only.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,norm
from record_geometry import ROOT
from marginal_flight_model import MarginalModel,old
from numba import set_num_threads

def split(x):
    n=x.shape[1]//2
    return np.concatenate([x[:,:n],x[:,-n:]],axis=0)

def rank_normal(x):
    return norm.ppf((rankdata(x,method='average').reshape(x.shape)-.375)/(x.size-.25))

def basic_rhat(x):
    n=x.shape[1];w=np.var(x,axis=1,ddof=1).mean();b=n*np.var(x.mean(axis=1),ddof=1)
    return float(np.sqrt(((n-1)*w/n+b/n)/w)) if w>0 else (1. if b==0 else float('inf'))

def ess(x):
    m,n=x.shape;w=np.var(x,axis=1,ddof=1).mean();b=n*np.var(x.mean(axis=1),ddof=1);v=(n-1)/n*w+b/n
    if v==0:return float(m*n)
    centered=x-x.mean(axis=1,keepdims=True);length=1<<(2*n-1).bit_length()
    fft=np.fft.rfft(centered,n=length,axis=1);acov=np.fft.irfft(fft*fft.conj(),n=length,axis=1)[:,:n]/n
    rho=1-(w-acov.mean(axis=0))/v;rho[0]=1.;pairs=[]
    for k in range(0,n-1,2):
        p=rho[k]+rho[k+1]
        if p<=0:break
        if pairs:p=min(p,pairs[-1])
        pairs.append(p)
    tau=max(-1+2*sum(pairs),1/np.log10(m*n))
    return float(m*n/tau)

def diagnostics(draws):
    # Input is consecutive saved iteration, chain.
    x=np.asarray(draws).T;y=split(x);z=rank_normal(y)
    rhat=max(basic_rhat(z),basic_rhat(rank_normal(abs(y-np.median(y)))))
    raw=ess(y);bulk=ess(z);lo,hi=np.quantile(y,[.05,.95]);tail=min(ess((y<=lo).astype(float)),ess((y<=hi).astype(float)))
    return {'rank_folded_split_rhat':rhat,'bulk_ess':bulk,'tail_ess':tail,'mean_ess':raw,'mean_mcse':float(np.std(y,ddof=1)/np.sqrt(raw)),'mean':float(y.mean())}

def run(a):
    set_num_threads(4);p=Path(a.path).resolve();z=np.load(p);x=z['trace_samples'];o=z['trace_outcomes'];groups=z['initial_group'];meta=json.loads(p.with_suffix('.json').read_text())
    if len(x)<8:raise ValueError('Too few saved production states')
    start=int(len(x)*a.discard_fraction);x=x[start:];o=o[start:];rec={}
    for i,name in enumerate(old.NAMES):rec[name]=diagnostics(x[:,:,i])
    for i,name in enumerate(['distance_ft','wall_probability','landing_angle_deg','flight_time_s','fair_landing']):rec[name]=diagnostics(o[:,:,i])
    if a.full:
        if 'trace_logp' in z:lp=z['trace_logp'][start:]
        else:
            model=MarginalModel(ROOT/'results/inference_primary_extended');v=model.evaluate(x.reshape((-1,29)));lp=(v[:,0]+v[:,1]).reshape(x.shape[:2])
        rec['log_posterior']=diagnostics(lp)
    result={'run':str(p.relative_to(ROOT)),'complete':meta['complete'],'moves':int(z['moves_done']),'production_iterations_retained_per_chain':len(x),'thinning':meta['thin'],'discarded_production_fraction':a.discard_fraction,'chains':x.shape[1],'diagnostics':rec,'all_monitored_rhat_below_1_01':bool(max(v['rank_folded_split_rhat'] for v in rec.values())<1.01),'distance_q05_q10_q50_q90_q95':np.quantile(o[:,:,0],[.05,.1,.5,.9,.95]).tolist(),'wall_probability':float(o[:,:,1].mean()),'wall_probability_by_initial_group':[float(o[:,groups==i,1].mean()) for i in range(4)],'distance_quantiles_by_initial_group':[np.quantile(o[:,groups==i,0],[.05,.5,.95]).tolist() for i in range(4)],'wall_probability_first_second_half':[float(t[:,:,1].mean()) for t in np.array_split(o,2)],'reference':'https://mc-stan.org/docs/reference-manual/analysis.html'}
    out=p.with_name(p.stem+('_diagnostics_tail.json' if a.discard_fraction else '_diagnostics.json'));out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='diagnostics'},indent=2));print('WORST',sorted([(k,v['rank_folded_split_rhat']) for k,v in rec.items()],key=lambda t:-t[1])[:10]);print('OUTCOMES',{k:rec[k] for k in ['distance_ft','wall_probability','landing_angle_deg']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('--full',action='store_true');p.add_argument('--discard-fraction',type=float,default=0.);run(p.parse_args())
