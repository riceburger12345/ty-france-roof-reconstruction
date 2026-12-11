import json
import numpy as np
from numba import set_num_threads
from bootstrap import ROOT,BASE_INPUT
from evaluate_sensitivity import cache_base,flight_shift,bounded_flight_map
from marginal_flight_model import MarginalModel
from bowed_model import load_model
from camera_line_coordinates import pack,unpack
from contact_transport import map_tubes,curve_for

set_num_threads(2);c=cache_base(2);base=MarginalModel(BASE_INPUT);rng=np.random.default_rng(202610297)
ids=rng.choice(len(c['x']),512,replace=False);x=c['x'][ids];u=c['u'][ids];ref=np.median(c['u'][:,4:6],axis=0);records=[]
for case in ['3BL_z_p0','differential_z_p1','3BL_H2_z_m1','3BL_transverse_p1','3BL_along_p1','3BL_bow_z_p0d25']:
    m=load_model(ROOT/'results/cases'/case/'inputs');delta,_=flight_shift(c['u'],base,m)
    z,lj,rec=bounded_flight_map(u,delta,reference=ref);initial=unpack(z,m)
    mapped,jac,stats=map_tubes(x,initial,x[:,0]-u[:,0],initial[:,0]-z[:,0],curve_for(base),curve_for(m),base.radius)
    uu=pack(mapped,m);ub,blj,_=bounded_flight_map(uu,delta,reference=ref,inverse=True);back0=unpack(ub,base)
    back,bjac,_=map_tubes(mapped,back0,mapped[:,0]-uu[:,0],back0[:,0]-ub[:,0],curve_for(m),curve_for(base),base.radius)
    defined=np.isfinite(jac)&np.isfinite(bjac)
    err=np.delete(back-x,11,axis=1)[defined];v=m.evaluate(mapped)
    r={'case':case,'states':len(x),'finite_map_fraction':float(np.isfinite(jac).mean()),'finite_target_fraction':float(np.isfinite(v[:,1]).mean()),
       'defined_both_directions_fraction':float(defined.mean()),
       'roundtrip_max_parameter_error':float(np.max(abs(err))),'forward_reverse_max_log_jacobian_sum':float(np.max(abs((lj+blj+jac+bjac)[defined])))}
    r['reversibility_pass_on_defined_maps']=bool(r['roundtrip_max_parameter_error']<2e-5 and r['forward_reverse_max_log_jacobian_sum']<2e-5)
    r['undefined_map_fraction_is_recorded_not_discarded']=True
    assert r['reversibility_pass_on_defined_maps']
    # Finite differences check the EV/angle and bearing diagonal determinants.
    eps=1e-5;fd=[]
    for k in [4,5]:
        up=u.copy();um=u.copy();up[:,k]+=eps;um[:,k]-=eps
        yp=bounded_flight_map(up,delta,reference=ref)[0];ym=bounded_flight_map(um,delta,reference=ref)[0]
        fd.append((yp[:,k]-ym[:,k])/(2*eps))
    r['flight_map_log_jacobian_finite_difference_max_error']=float(np.max(abs(np.log(fd[0]*fd[1])-lj)))
    records.append(r);print(r,flush=True)
(ROOT/'results/bounded_map_validation.json').write_text(json.dumps(records,indent=2)+'\n')
