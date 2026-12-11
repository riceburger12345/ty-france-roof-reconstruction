"""Reweight completed physical-contact samples under independent calibration checks."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from numba import set_num_threads,njit,prange
from record_geometry import ROOT,nodes
from measured_flight_model import MeasuredModel,old,first_entry

def wq(x,w,q=(.05,.1,.5,.9,.95)):
    i=np.argsort(x);return np.interp(q,(np.cumsum(w[i])-.5*w[i])/w.sum(),x[i]).tolist()

@njit(cache=True,parallel=True)
def earlier_collision_checks(xs,ties,hangers,radius):
    out=np.empty((len(xs),4))
    for i in prange(len(xs)):
        y,g,d=old.integrate(xs[i],.01);t,j=first_entry(y[:,:3]/old.FT,.01,ties,radius);th,jh=first_entry(y[:,:3]/old.FT,.01,hangers,.0366/old.FT+1/12)
        out[i]=np.array([t,j,th,jh])
    return out

def run(a):
    set_num_threads(4);p=Path(a.run);z=np.load(p);x=z['samples'];primary=MeasuredModel(p.parent.parent,hard=True);v=primary.evaluate(x);out=np.load(p.with_name(p.stem+'_validation_arrays.npz'))['outcomes'];n=len(x);result={}
    def record(label,vv):
        logw=vv[:,0]+vv[:,1]-v[:,0]-v[:,1];w=np.exp(logw-logsumexp(logw));ess=1/(w@w)
        result[label]={'importance_ess':float(ess),'fraction_of_particles':float(ess/n),'adequate_overlap':bool(ess>=.2*n),'distance_quantiles_ft':wq(out[:,0],w),'fair_wall_clearance_probability':float(w@out[:,4]),'maximum_weight':float(w.max())}
    for label in ['inference_draw192','inference_weight10']:
        alt=MeasuredModel(ROOT/'results'/label,hard=True);record(label,alt.evaluate(x))
    base=primary.cov2.copy();prop=np.load(primary.root/'manual_motion_covariance.npz')['covariance']
    for scale in [.75,1.25]:
        cov=base+(scale*scale-1)*prop;args=list(primary.args);args[14]=np.linalg.inv(cov);primary.args=tuple(args);record(f'motion_scale_{scale}',primary.evaluate(x))
    args=list(primary.args);args[14]=np.linalg.inv(base);primary.args=tuple(args)
    original_lines=primary.lines.copy()
    for shift in [-3.,3.]:
        primary.lines=original_lines.copy();primary.lines[:,1]+=shift;record(f'cable_trace_common_shift_{shift}_px',primary.evaluate(x))
        # A known, invertible pose shear improves overlap for this check.
        # x23 += g(x21); the full Jacobian determinant is exactly one.
        # It only proposes samples; exact target weights below retain all
        # perspective, motion-chain, support and pixel effects.
        xx=x.copy();lf=primary.data['logf2_grid'];ff=primary.data['focal2'][:,-1]
        focal=np.interp(xx[:,21],lf,ff);xx[:,23]+=np.rad2deg(np.arctan(shift/focal))
        record(f'cable_trace_shift_{shift}_pose_shear',primary.evaluate(xx))
    primary.lines=original_lines
    ties=[];hangers=[];labels=[];hl=[]
    for name in ['2BL','3BL','4BL']:
        nn=nodes(name,True);axis=nn[1]-nn[0];normal=np.cross(axis,[0,0,1]);normal/=np.linalg.norm(normal)
        if normal[0]<0:normal=-normal
        for seg in range(len(nn)-1):
            for k,(aa,bb) in enumerate([(1.5,1.5),(-1.5,1.5),(1.5,-1.5),(-1.5,-1.5)]):
                ties.append(nn[seg:seg+2]+normal*aa+[0,0,bb]);labels.append(f'{name}_segment{seg}_strand{k}')
        for j,node in enumerate(nn[1:],1):hangers.append([node,np.r_[node[:2],330.]]);hl.append(f'{name}_H{j}')
    c=earlier_collision_checks(x,np.array(ties),np.array(hangers),primary.radius);want=labels.index('3BL_segment2_strand0')
    result['neighbor_screen']={'tie_first_on_identified_segment_fraction':float(np.mean(c[:,1]==want)),'earlier_other_tie_fraction':float(np.mean((c[:,1]!=want)&(c[:,0]<x[:,11]-.002))),'earlier_hanger_envelope_fraction':float(np.mean(c[:,2]<x[:,11]-.002)),'scope':'2BL/3BL/4BL ties from outfield bearing through H6; conservative hanger envelopes to 330 ft, not asserted actual top elevations; not a complete roof mesh','tie_labels':labels,'hanger_labels':hl}
    p.with_name(p.stem+'_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(p.with_name(p.stem+'_neighbor_checks.npz'),checks=c);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');run(p.parse_args())
