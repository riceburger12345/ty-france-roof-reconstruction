"""Numerical, contact, pixel and wall checks for completed conditional runs."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from numba import njit,prange,set_num_threads
from scipy.special import logsumexp
from record_geometry import ROOT,PROJECT,DATA
from measured_flight_model import MeasuredModel,first_entry,segment_distance,old
sys.path.insert(0,str(PROJECT/'src'))
from summarize_camera_uncertainty import outcomes

@njit(cache=True,parallel=True)
def collision_checks(xs,xyz,radius):
    out=np.empty((len(xs),12))
    for i in prange(len(xs)):
        x=xs[i];y,g,d=old.integrate(x,.01);T,j=first_entry(y[:,:3]/old.FT,.01,xyz,radius);y5,g5,d5=old.integrate(x,.005);T5,j5=first_entry(y5[:,:3]/old.FT,.005,xyz,radius);y4,g4,d4=old.integrate(x,.04);T4,j4=first_entry(y4[:,:3]/old.FT,.04,xyz,radius)
        p=old.interp_state(y,T,.01);pf=p[:3]/old.FT;axis=xyz[0,1]-xyz[0,0];u=((pf-xyz[0,0])@axis)/(axis@axis);closest=xyz[0,0]+u*axis;n=pf-closest;incoming=n@p[3:]
        out[i]=np.array([T,j,T5,j5,T4,j4,T-x[11],d5-d,d4-d,u,segment_distance(pf,xyz[0,0],xyz[0,1])-radius,incoming])
    return out

def summarize(a):
    set_num_threads(4);p=Path(a.run);info=json.loads(p.with_suffix('.json').read_text())
    if not info['complete'] or not info['settings']['hard']:raise ValueError('Only completed first-contact runs can be summarized')
    d=np.load(p);xs=d['samples'];model=MeasuredModel(p.parent.parent,hard=True);v=model.evaluate(xs)
    if not np.all(np.isfinite(v[:,1])):raise ValueError('Saved physical samples fail target')
    wall=np.array(json.loads((DATA/'uncertainty_model/wall_trace.json').read_text())['world_xy_ft']);rng=np.random.default_rng(66623);n=len(xs)
    out=outcomes(xs,wall,rng.uniform(-3,3,n),rng.uniform(7,9,n));lo=outcomes(xs,wall,np.full(n,6.),np.full(n,10.));hi=outcomes(xs,wall,np.full(n,-6.),np.full(n,6.));c=collision_checks(xs,model.xyz,model.radius)
    first=[];second=[];weights=[];line_ll=[]
    for x in xs[::max(1,n//256)]:
        pred=model.predict(x);e=pred[0]-model.data['xy1'];ll=np.array([-.5*old.quad2(z,model.prec1) for z in e])+np.log(model.data['camera_weights']);w=np.exp(ll-logsumexp(ll));weights.append(w)
        first.append(np.sqrt(np.sum(w*np.mean(np.sum(e*e,axis=2),axis=1))));second.append(np.sqrt(np.mean(np.sum((pred[1]-model.data['xy2'])**2,axis=1))))
    avg=np.mean(weights,axis=0)
    ans={'status':'conditional_measured_record_posterior_pending_all_gates','file':str(p.relative_to(ROOT)),'particles':n,'distance_q05_q10_q50_q90_q95_ft':np.quantile(out[:,0],[.05,.1,.5,.9,.95]).tolist(),'fair_wall_clearance_probability':float(out[:,4].mean()),'wall_geometry_stress_range':[float(lo[:,4].mean()),float(hi[:,4].mean())],'impact_height_q05_q50_q95_ft':np.quantile(v[:,3],[.05,.5,.95]).tolist(),'impact_time_q05_q50_q95_s':np.quantile(xs[:,11],[.05,.5,.95]).tolist(),'first_collision_on_observed_strand_fraction':float(np.mean(c[:,1]==0)),'finer_dt_on_same_strand_fraction':float(np.mean(c[:,3]==0)),'coarse_dt_on_same_strand_fraction':float(np.mean(c[:,5]==0)),'max_finer_dt_impact_time_difference_s':float(np.max(abs(c[c[:,3]==0,2]-c[c[:,3]==0,0]))),'max_finer_dt_distance_difference_ft':float(np.max(abs(c[:,7]))),'max_coarse_dt_distance_difference_ft':float(np.max(abs(c[:,8]))),'contact_segment_fraction_q01_q50_q99':np.quantile(c[:,9],[.01,.5,.99]).tolist(),'max_cylinder_surface_error_ft':float(np.max(abs(c[:,10]))),'incoming_contact_fraction':float(np.mean(c[:,11]<0)),'first_pixel_vector_rms_q05_q50_q95':np.quantile(first,[.05,.5,.95]).tolist(),'second_pixel_vector_rms_q05_q50_q95':np.quantile(second,[.05,.5,.95]).tolist(),'first_calibration_mean_weight_ess':float(1/(avg@avg)),'camera2_center_ft_q05_q50_q95':np.quantile(xs[:,18:21],[.05,.5,.95],axis=0).tolist(),'camera2_z_below_5ft_fraction':float(np.mean(xs[:,20]<5)),'settings':info['settings']}
    dest=p.with_name(p.stem+'_validation.json');dest.write_text(json.dumps(ans,indent=2)+'\n');np.savez_compressed(p.with_name(p.stem+'_validation_arrays.npz'),outcomes=out,wall_hard=lo,wall_easy=hi,contacts=c,first_calibration_mean_weights=avg);print(json.dumps(ans),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');summarize(p.parse_args())
