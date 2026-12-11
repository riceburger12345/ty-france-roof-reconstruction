"""Independent numerical checks of the new diagnostic coordinate maps."""
import json
import numpy as np
from numba import set_num_threads
from bootstrap import ROOT,BASE_INPUT
from evaluate_sensitivity import cache_base,flight_shift
from camera_line_coordinates import pack,unpack
from contact_transport import map_tubes,curve_for
from bowed_model import load_model,BowedModel,predicted_lines
from marginal_flight_model import MarginalModel

set_num_threads(2);c=cache_base(2);base=MarginalModel(BASE_INPUT);rng=np.random.default_rng(202610296)
ids=rng.choice(len(c['x']),512,replace=False);x=c['x'][ids];u=c['u'][ids];out=[]
for case in ['3BL_z_p0','differential_z_p1','3BL_H2_z_m1','3BL_transverse_p1','3BL_along_p1','3BL_bow_z_p0d25']:
    m=load_model(ROOT/'results/cases'/case/'inputs');shift=np.zeros(29);shift[4:6],_=flight_shift(c['u'],base,m);shift[18:21]=m.xyz.mean((0,1))-base.xyz.mean((0,1))
    z=u+shift;initial=unpack(z,m)
    mapped,jac,stats=map_tubes(x,initial,x[:,0]-u[:,0],initial[:,0]-z[:,0],curve_for(base),curve_for(m),base.radius)
    uu=pack(mapped,m);back0=unpack(uu-shift,base)
    back,backjac,_=map_tubes(mapped,back0,mapped[:,0]-uu[:,0],back0[:,0]-(uu-shift)[:,0],curve_for(m),curve_for(base),base.radius)
    error=np.delete(back-x,11,axis=1);vals=m.evaluate(mapped)
    rec={'case':case,'states':len(x),'finite_map_fraction':float(np.isfinite(jac).mean()),'finite_target_fraction':float(np.isfinite(vals[:,1]).mean()),
      'roundtrip_max_parameter_error':float(np.nanmax(abs(error))), 'forward_reverse_max_log_jacobian_sum':float(np.nanmax(abs(jac+backjac))),
      'contact_fraction_range':np.nanquantile(stats[:,2],[0,1]).tolist()}
    assert rec['finite_map_fraction']==1 and rec['roundtrip_max_parameter_error']<2e-5 and rec['forward_reverse_max_log_jacobian_sum']<2e-5
    if hasattr(m,'curves'):
        finer=BowedModel(m.root,subdivisions=128);fine=finer.evaluate(mapped);ok=np.isfinite(vals[:,1])&np.isfinite(fine[:,1]);dif=(fine[:,:2]-vals[:,:2]).sum(1)
        rec['bow_64_to_128']={'same_finite_status':bool(np.array_equal(np.isfinite(vals[:,1]),np.isfinite(fine[:,1]))),'max_log_target_change':float(np.max(abs(dif[ok]))),'max_contact_time_change_s':float(np.max(abs(fine[ok,6]-vals[ok,6])))}
        curvature=np.array([predicted_lines(z,m.ends,m.amp,m.trace_x,m.args)[1] for z in mapped])
        rec['projected_curve_residual_rms_px_q05_q50_q95_by_strand']=np.quantile(curvature,[.05,.5,.95],axis=0).tolist()
    out.append(rec);print(rec,flush=True)
(ROOT/'results/transport_validation.json').write_text(json.dumps(out,indent=2)+'\n')
