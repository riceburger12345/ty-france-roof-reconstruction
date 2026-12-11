"""Independent, unsmoothed importance cross-check of the unchanged target."""
import argparse,json,time
import numpy as np
from scipy.special import logsumexp
from numba import set_num_threads
from record_geometry import ROOT,DATA
from marginal_flight_model import MarginalModel
from camera_line_coordinates import unpack
from independence_proposal import Proposal
from wall_marginal_audit import marginal_outcomes,quadrature

def weighted_quantile(x,w,qs):
    ix=np.argsort(x);return np.interp(qs,np.cumsum(w[ix])-.5*w[ix],x[ix])

def main(a):
    set_num_threads(4);rng=np.random.default_rng(a.seed);dest=ROOT/'results/sampling_followup';m=MarginalModel(ROOT/'results/inference_primary_extended');q=Proposal(dest/a.proposal);wall=np.array(json.loads((DATA/'uncertainty_model/wall_trace.json').read_text())['world_xy_ft']);ss=[];vs=[];ws=[];batch=[];start=time.time()
    if a.transport:
        from polynomial_transport import Transport
        transport=Transport(dest/a.transport)
    for k in range(0,a.draws,2500):
        u=q.draw(rng,min(2500,a.draws-k));x=unpack(transport.inverse(u) if a.transport else u,m);v=m.evaluate(x);lw=v[:,0]+v[:,1]-q.logq(u);ok=np.isfinite(lw);ss.append(x[ok]);vs.append(v[ok]);ws.append(lw[ok]);batch.extend([k//2500]*ok.sum())
    x=np.concatenate(ss);v=np.concatenate(vs);lw=np.concatenate(ws);w=np.exp(lw-logsumexp(lw));o=marginal_outcomes(x,wall,*quadrature(41));p=float(w@o[:,1]);ess=float(1/(w@w));se=float(np.sqrt(np.sum(w*w*(o[:,1]-p)**2)))
    split=[];labels=np.array(batch)
    for ids in np.array_split(np.arange((a.draws+2499)//2500),4):
        ix=np.isin(labels,ids);ww=np.exp(lw[ix]-logsumexp(lw[ix]));split.append({'wall_probability':float(ww@o[ix,1]),'ess':float(1/(ww@ww)),'distance_median':float(weighted_quantile(o[ix,0],ww,[.5])[0])})
    rec={'seed':a.seed,'proposal':a.proposal,'transport':a.transport,'proposal_draws':a.draws,'finite_target_draws':len(x),'importance_ess':ess,'max_normalized_weight':float(w.max()),'wall_probability':p,'approximate_wall_probability_mcse':se,'distance_q05_q50_q95':weighted_quantile(o[:,0],w,[.05,.5,.95]).tolist(),'independent_quarters':split,'seconds':time.time()-start,'status':'cross_check_only_not_a_convergence_certificate'}
    path=dest/f'importance_check_{a.seed}';np.savez_compressed(path.with_suffix('.npz'),samples=x,values=v,logweights=lw,weights=w,outcomes=o,batch=labels);path.with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=60000);p.add_argument('--seed',type=int,default=202610194);p.add_argument('--proposal',default='line_proposal_8.npz');p.add_argument('--transport');main(p.parse_args())
