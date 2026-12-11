"""Independent exact-target checks of hypothetical scenarios, not event updates.

Reuses the preserved full-support t-mixture and triangular proposal map. All
transforms have determinant one. Constant geometry/flight translations are
proposal coordinates only. An exact MH correction explores target support
beyond the transported baseline draws.
"""
import argparse,json,time,os
import numpy as np
from scipy.special import logsumexp
from numba import set_num_threads
from bootstrap import ROOT,BASE_INPUT,BASE_RUN,MEASURED,PROJECT
from marginal_flight_model import MarginalModel
from camera_line_coordinates import pack,unpack
from polynomial_transport import Transport
from independence_proposal import Proposal,ACTIVE
from wall_marginal_audit import marginal_outcomes,quadrature
from sampling_diagnostics import diagnostics
from evaluate_sensitivity import cache_base,flight_shift,jackknife
from bowed_model import load_model

def run(case,steps=24000,warmup=2000,seed=202610291,threads=2):
    set_num_threads(threads);rng=np.random.default_rng(seed)
    dest=ROOT/'results/cases'/case;out=dest/'direct_mcmc';out.mkdir(exist_ok=True)
    path=out/'chain.npz';meta_path=out/'chain.json'
    model=load_model(dest/'inputs');base=MarginalModel(BASE_INPUT)
    cache=cache_base(threads);shift=np.zeros(29)
    shift[18:21]=model.xyz.mean(axis=(0,1))-base.xyz.mean(axis=(0,1))
    shift[4:6],frecord=flight_shift(cache['u'],base,model)
    d=MEASURED/'results/sampling_followup';transport=Transport(d/'triangular_transport.npz');q=Proposal(d/'transport_proposal_8.npz')
    to_x=lambda v:unpack(transport.inverse(v)+shift,model)
    from_x=lambda x:transport.forward(pack(x,model)-shift)
    cov=np.load(BASE_RUN)['proposal_covariance'];groups=[ACTIVE,np.r_[12:18,25:29],np.arange(18,25)]
    ch=[np.linalg.cholesky(cov[np.ix_(g,g)])*2.38/np.sqrt(len(g))*s for g,s in zip(groups,[.66,.7,.5])]
    trace=[];logps=[];done=0;history=[];n=32;thin=40
    if path.exists():
        z=np.load(path);v=z['coordinates'];x=z['samples'];val=z['values'];done=int(z['moves_done']);trace=list(z['trace_samples']);logps=list(z['trace_logp'])
        rec=json.loads(meta_path.read_text());rng.bit_generator.state=rec['rng_state'];history=rec['history']
    else:
        arr=np.load(dest/'importance_flight_arrays.npz');lw=arr['log_weights'];w=np.exp(lw-logsumexp(lw))
        # Four disjoint original-chain groups supply eight starting states each.
        chain_ids=np.tile(np.arange(32),int(cache['shape'][0]));ix=[]
        for g in range(4):
            ids=np.where(chain_ids//8==g)[0];ww=w[ids]/w[ids].sum();ix.extend(rng.choice(ids,8,p=ww))
        x=unpack(cache['u'][ix]+shift,model);v=from_x(x);val=model.evaluate(x)
        assert np.isfinite(val[:,:2]).all()
    lq=q.logq(v);start=time.time()
    def save(complete=False):
        np.savez_compressed(path,samples=x,coordinates=v,values=val,moves_done=done,
                            trace_samples=np.array(trace),trace_logp=np.array(logps))
        meta={'case':case,'hypothetical_diagnostic_only':True,'event_estimate_updated':False,
              'complete':complete,'seed':seed,'warmup':warmup,'production':steps,'thin':thin,
              'chains':32,'fixed_exact_mh_kernel':True,'proposal_full_support':True,
              'proposal_map_only':frecord,'history':history,'rng_state':rng.bit_generator.state}
        meta_path.write_text(json.dumps(meta,indent=2)+'\n')
    while done<warmup+steps:
        acc=np.zeros(4);tried=np.zeros(4);stop=min(done+1000,warmup+steps)
        while done<stop:
            slot=done%10;gi=0 if slot<4 else (1 if slot<8 else slot-6)
            if gi==0:vp=q.draw(rng,n)
            else:
                vp=v.copy();g=groups[gi-1];vp[:,g]+=rng.normal(size=(n,len(g)))@ch[gi-1].T
            xp=to_x(vp);target=model.evaluate(xp);pq=q.logq(vp)
            delta=target[:,0]+target[:,1]-val[:,0]-val[:,1]
            if gi==0:delta+=lq-pq
            take=(np.log(rng.random(n))<delta)&np.isfinite(target[:,1])
            v[take]=vp[take];x[take]=xp[take];val[take]=target[take];lq[take]=pq[take]
            acc[gi]+=take.sum();tried[gi]+=n;done+=1
            if done>warmup and (done-warmup)%thin==0:
                scientific=x.copy();scientific[:,11]=val[:,6];trace.append(scientific);logps.append(val[:,0]+val[:,1])
        history.append({'moves':done,'acceptance':(acc/np.maximum(1,tried)).tolist(),'seconds':time.time()-start})
        if done%5000==0:save();print(case,history[-1],flush=True)
    save(True)
    xx=np.array(trace);wall=np.array(json.loads((PROJECT/'data/reconstruction/uncertainty_model/wall_trace.json').read_text())['world_xy_ft'])
    outcomes=marginal_outcomes(xx.reshape((-1,29)),wall,*quadrature(81)).reshape((*xx.shape[:2],5))
    np.savez_compressed(out/'outcomes81.npz',outcomes=outcomes)
    summary,se,jk=jackknife(outcomes.reshape((-1,5)),np.zeros(xx.shape[0]*n),xx.shape[:2])
    diag={name:diagnostics(xx[:,:,i]) for i,name in enumerate(__import__('measured_flight_model').old.NAMES) if i!=11}
    for i,name in enumerate(['distance','wall_probability','landing_angle','ground_time','fair_landing']):diag[name]=diagnostics(outcomes[:,:,i])
    diag['log_target']=diagnostics(np.array(logps))
    result={'case':case,'hypothetical_diagnostic_only':True,'summary_q05_q50_q95_probability':summary.tolist(),
      'chain_jackknife_mcse':se.tolist(),'diagnostics':diag,'max_rhat':max(a['rank_folded_split_rhat'] for a in diag.values()),
      'minimum_bulk_ess':min(a['bulk_ess'] for a in diag.values()),'minimum_tail_ess':min(a['tail_ess'] for a in diag.values()),
      'complete':True,'production_moves':steps,'warmup_moves':warmup}
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='diagnostics'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--steps',type=int,default=24000);p.add_argument('--warmup',type=int,default=2000);p.add_argument('--seed',type=int,default=202610291);p.add_argument('--threads',type=int,default=2);a=p.parse_args();run(a.case,a.steps,a.warmup,a.seed,a.threads)
