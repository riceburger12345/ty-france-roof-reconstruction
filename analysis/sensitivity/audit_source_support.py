"""Check inverse coverage against separately sampled target cases."""
import json
import numpy as np
from numba import set_num_threads
from bootstrap import ROOT,BASE_INPUT,MEASURED,INTERPRET
from evaluate_sensitivity import cache_base,flight_shift,bounded_flight_map,jackknife
from marginal_flight_model import MarginalModel
from camera_line_coordinates import pack,unpack
from contact_transport import map_tubes,curve_for

set_num_threads(2);cache=cache_base(2);base=MarginalModel(BASE_INPUT);ref=np.median(cache['u'][:,4:6],axis=0)
rng=np.random.default_rng(202610298);out=[]
cases=[('differential_z_p1',ROOT/'results/cases/differential_z_p1/inputs',ROOT/'results/cases/differential_z_p1/direct_mcmc/chain.npz'),
 ('shared_z_m1d5',MEASURED/'results/inference_lower',INTERPRET/'results/structural_interpretation/upper_row_reference/runs/accelerated_202610211.npz'),
 ('shared_z_p1d5',MEASURED/'results/inference_upper',INTERPRET/'results/structural_interpretation/lower_row_reference/runs/accelerated_202610212.npz')]
for case,inp,chain in cases:
    allx=np.load(chain)['trace_samples'].reshape((-1,29));x=allx[rng.choice(len(allx),4096,replace=False)];m=MarginalModel(inp)
    delta,_=flight_shift(cache['u'],base,m);u=pack(x,m);ub,lj,_=bounded_flight_map(u,delta,reference=ref,inverse=True);initial=unpack(ub,base)
    back,jac,stats=map_tubes(x,initial,x[:,0]-u[:,0],initial[:,0]-ub[:,0],curve_for(m),curve_for(base),base.radius)
    v=base.evaluate(back);ok=np.isfinite(jac)&np.isfinite(v[:,1]);r={'case':case,'states':len(x),'inverse_defined_and_source_target_finite_count':int(ok.sum()),'inverse_failure_count':int((~ok).sum()),'not_a_global_coverage_proof':True}
    out.append(r);print(r,flush=True)
(ROOT/'results/inverse_source_support_audit.json').write_text(json.dumps(out,indent=2)+'\n')
