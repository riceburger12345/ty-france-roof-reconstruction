"""Validate completed fixed-kernel chains and refine wall integration accuracy."""
import argparse,json
from pathlib import Path
import numpy as np
from numba import set_num_threads
from scipy.special import logsumexp
from record_geometry import ROOT,DATA,nodes
from marginal_flight_model import MarginalModel,old
from validate_measured_posterior import collision_checks
from check_posterior_sensitivity import earlier_collision_checks
from wall_marginal_audit import marginal_outcomes,quadrature
from sampling_diagnostics import diagnostics

def run(a):
    set_num_threads(4);p=Path(a.run).resolve();z=np.load(p);meta=json.loads(p.with_suffix('.json').read_text());assert meta['complete']
    xs=z['trace_samples'].reshape((-1,29));shape=z['trace_samples'].shape[:2];wall=np.array(json.loads((DATA/'uncertainty_model/wall_trace.json').read_text())['world_xy_ft'])
    out=marginal_outcomes(xs,wall,*quadrature(81));oldout=z['trace_outcomes'].reshape((-1,5));rng=np.random.default_rng(202610198)
    ix=np.unique(np.r_[rng.choice(len(xs),min(2048,len(xs)),replace=False),np.argsort(out[:,0])[:128],np.argsort(out[:,0])[-128:],np.argsort(xs[:,11])[:32],np.argsort(xs[:,11])[-32:]])
    x=xs[ix];model=MarginalModel(ROOT/'results/inference_primary_extended');v=model.evaluate(x);fine=MarginalModel(model.root,dt=.005);vf=fine.evaluate(x);contact=collision_checks(x,model.xyz,model.radius)
    ties=[];hangers=[];labels=[]
    for name in ['2BL','3BL','4BL']:
        nn=nodes(name,True);axis=nn[1]-nn[0];normal=np.cross(axis,[0,0,1]);normal/=np.linalg.norm(normal)
        if normal[0]<0:normal=-normal
        for seg in range(len(nn)-1):
            for k,(aa,bb) in enumerate([(1.5,1.5),(-1.5,1.5),(1.5,-1.5),(-1.5,-1.5)]):ties.append(nn[seg:seg+2]+normal*aa+[0,0,bb]);labels.append(f'{name}_segment{seg}_strand{k}')
        for node in nn[1:]:hangers.append([node,np.r_[node[:2],330.]])
    neighbors=earlier_collision_checks(x,np.array(ties),np.array(hangers),model.radius);want=labels.index('3BL_segment2_strand0');fd=np.isfinite(vf[:,1]);delta=(vf[:,0]+vf[:,1])-(v[:,0]+v[:,1]);o2=marginal_outcomes(x,wall,*quadrature(81),dt=.02)
    pixels=[]
    for xx in x[::max(1,len(x)//256)]:
        pred=model.predict(xx);e=pred[0]-model.data['xy1'];ll=np.array([-.5*old.quad2(ee,model.prec1) for ee in e])+np.log(model.data['camera_weights']);w=np.exp(ll-logsumexp(ll));pixels.append([np.sqrt(w@np.mean(np.sum(e*e,axis=2),axis=1)),np.sqrt(np.mean(np.sum((pred[1]-model.data['xy2'])**2,axis=1)))])
    diag=diagnostics(out[:,1].reshape(shape));groups=z['initial_group'];oo=out.reshape((*shape,5))
    result={'run':str(p.relative_to(ROOT)),'physical_target_unchanged':True,'full_trace_draws':len(xs),'numerical_stress_check_states':len(ix),'stress_selection':'2048 randomly selected states plus distance and impact-time extremes; validation only, not reweighting the estimate','distance_q05_q10_q50_q90_q95_ft':np.quantile(out[:,0],[.05,.1,.5,.9,.95]).tolist(),'fair_wall_clearance_probability':float(out[:,1].mean()),'wall_diagnostics_81point':diag,'wall_probability_by_initial_group':[float(oo[:,groups==j,1].mean()) for j in range(4)],'quadrature_probability_difference_81_minus_21':float(np.mean(out[:,1]-oldout[:,1])),'quadrature_max_per_trajectory_difference':float(np.max(abs(out[:,1]-oldout[:,1]))),'finer_wall_dt_probability_difference_in_stress_subset':float(np.mean(o2[:,1]-out[ix,1])),'all_stress_states_valid_at_dt_0_01':bool(np.all(np.isfinite(v[:,1]))),'finer_contact_valid_fraction':float(fd.mean()),'max_finer_contact_time_difference_s':float(np.max(abs(contact[fd,2]-contact[fd,0]))),'max_finer_distance_difference_ft':float(np.max(abs(contact[:,7]))),'finer_log_target_change_q01_q50_q99':np.quantile(delta[fd],[.01,.5,.99]).tolist(),'incoming_contact_fraction':float(np.mean(contact[:,11]<0)),'earlier_other_tie_fraction':float(np.mean((neighbors[:,1]!=want)&(neighbors[:,0]<x[:,11]-.002))),'earlier_hanger_envelope_fraction':float(np.mean(neighbors[:,2]<x[:,11]-.002)),'neighbor_screen_scope':'2BL/3BL/4BL ties through H6 and conservative vertical hanger envelopes; not a complete roof mesh','first_second_pixel_vector_rms_q05_q50_q95':np.quantile(pixels,[.05,.5,.95],axis=0).tolist(),'accepted_final_event_estimate':False,'remaining_structural_limitation':'Loaded 3BL H2-H3 cable centerline and S603B profile reference are not certified by this numerical check.'}
    p.with_name(p.stem+'_followup_validation.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(p.with_name(p.stem+'_followup_validation.npz'),outcomes=out.reshape((*shape,5)),stress_indices=ix,stress_contacts=contact,stress_neighbors=neighbors,finer_values=vf,stress_values=v);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');run(p.parse_args())
