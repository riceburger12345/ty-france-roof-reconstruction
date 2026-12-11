"""Transport/reweight existing converged draws, with overlap and paired MC checks.

The geometry-to-geometry contact/camera transforms are the previously validated
unit-Jacobian shears. Each hypothetical case gets its own exact target weights.
No geometry distribution or cross-case posterior mixture is constructed.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,expit,logit
from scipy.stats import genpareto
from scipy.optimize import root
from numba import set_num_threads
from bootstrap import ROOT,MEASURED,INTERPRET,PROJECT,BASE_INPUT,BASE_RUN
from scenarios import case_id
from marginal_flight_model import MarginalModel
from camera_line_coordinates import pack,unpack
from wall_marginal_audit import marginal_outcomes,quadrature
from measured_flight_model import old
from marginal_flight_model import radial_fraction
from bowed_model import load_model
from measured_flight_model import LOW,HIGH

def bounded_flight_map(u,delta,reference=None,inverse=False):
    """Bijective flight proposal on the unchanged hard EV/angle support."""
    ref=np.median(u[:,4:6],axis=0) if reference is None else np.asarray(reference)
    lo=LOW[4:6];hi=HIGH[4:6];r=(ref-lo)/(hi-lo)
    shift=delta/((hi-lo)*r*(1-r));p=(u[:,4:6]-lo)/(hi-lo)
    q=expit(logit(p)+(-shift if inverse else shift));out=u.copy();out[:,4:6]=lo+(hi-lo)*q
    lj=np.log(q*(1-q)/(p*(1-p))).sum(1)
    return out,lj,{'reference_EV_angle':ref.tolist(),'logit_translations':shift.tolist(),'bounds_unchanged':True,'proposal_map_only':True}

def flight_shift(u,base,new):
    """One constant, unit-Jacobian EV/angle translation selected at median u.

    Matching nominal r,z at a fixed 3 seconds only constructs a proposal map.
    It is not a new observation, prior, contact-time constraint or target change.
    """
    ref=np.median(u,axis=0);ref[0]=0.;ref[11]=3.
    def point(v):
        y,_,_=old.integrate(v,.02);p=old.interp_state(y,3.,.02)[:3]/old.FT
        return np.array([np.hypot(p[0],p[1]),p[2]])
    p=point(ref);a=base.xyz[0,0];v=base.xyz[0,1]-a
    fake=np.array([0.,p[0]*old.FT,p[1]*old.FT]);s=radial_fraction(fake,a,v)
    if not np.isfinite(s):raise RuntimeError('Reference radial mapping unavailable')
    oldq=a+s*v;newq=new.xyz[0,0]+s*(new.xyz[0,1]-new.xyz[0,0])
    target=np.array([np.hypot(newq[0],newq[1]),p[1]+newq[2]-oldq[2]])
    def fun(delta):
        x=ref.copy();x[4:6]+=delta;return point(x)-target
    fit=root(fun,[0.,0.],tol=1e-10)
    # MINPACK may report stagnation for an already-zero displacement. The
    # actual coordinate residual, not that status flag, tests this proposal map.
    if not np.all(np.isfinite(fit.x)) or np.max(abs(fun(fit.x)))>1e-7:raise RuntimeError('Reference flight-map solve failed')
    return fit.x,{'fixed_reference_time_s':3.,'reference_segment_fraction':float(s),
                  'EV_translation_mph':float(fit.x[0]),'launch_angle_translation_deg':float(fit.x[1]),
                  'reference_match_residual_ft':fun(fit.x).tolist(),'jacobian_determinant':1.,
                  'proposal_map_only':True}

def quantile(x,w,qs=(.05,.5,.95)):
    ix=np.argsort(x);return np.interp(qs,(np.cumsum(w[ix])-.5*w[ix])/w.sum(),x[ix])

def summarize(o,lw):
    w=np.exp(lw-logsumexp(lw))
    q=quantile(o[:,0],w);return np.r_[q,w@o[:,1]]

def jackknife(o,lw,shape,blocks=32):
    # Delete one complete independent-chain history. Preserves all within-chain
    # autocorrelation; also computes paired differences using the same deletions.
    ids=np.arange(len(o)).reshape(shape);full=summarize(o,lw);vals=[]
    for j in range(shape[1]):
        mask=np.ones(shape,bool);mask[:,j]=False;take=ids[mask]
        vals.append(summarize(o[take],lw[take]))
    vals=np.array(vals);se=np.sqrt((len(vals)-1)/len(vals)*np.sum((vals-vals.mean(0))**2,axis=0))
    return full,se,vals

def cache_base(threads):
    set_num_threads(threads);dest=ROOT/'results/base_transport.npz'
    if dest.exists():return np.load(dest)
    z=np.load(BASE_RUN);x=z['trace_samples'];shape=x.shape[:2];x=x.reshape((-1,29));m=MarginalModel(BASE_INPUT)
    start=time.time();v=m.evaluate(x);lp=v[:,0]+v[:,1];saved=z['trace_logp'].ravel();delta=lp-saved
    if np.max(abs(delta))>1e-6:raise RuntimeError('Re-evaluation differs from preserved target: '+str(np.max(abs(delta))))
    u=pack(x,m);back=unpack(u,m)
    if np.max(abs(np.delete(back-x,11,axis=1)))>1e-7:raise RuntimeError('Coordinate roundtrip failed')
    o=np.load(BASE_RUN.with_name(BASE_RUN.stem+'_followup_validation.npz'))['outcomes'].reshape((-1,5))
    np.savez_compressed(dest,x=x,u=u,lp=lp,outcomes=o,shape=shape)
    print(json.dumps({'baseline_re_evaluation_seconds':time.time()-start,'max_target_error':float(np.max(abs(delta))),'roundtrip_pass':True}),flush=True)
    return np.load(dest)

def run(mode,amp,threads=4,reuse=None,translate_camera=False,translate_flight=False,tube=False,bounded=False):
    set_num_threads(threads);cache=cache_base(threads);x,u,base_lp,bo=cache['x'],cache['u'],cache['lp'],cache['outcomes'];shape=tuple(cache['shape'])
    cid=case_id(mode,amp);dest=ROOT/'results/cases'/cid;dest.mkdir(parents=True,exist_ok=True)
    stem='importance_bounded' if bounded else ('importance_tube' if tube else ('importance_flight' if translate_flight else ('importance_translated' if translate_camera else 'importance')))
    if (dest/(stem+'.json')).exists():return
    if reuse:inp=MEASURED/'results'/reuse
    else:inp=dest/'inputs'
    m=load_model(inp);start=time.time()
    flight_record=None;flight_logjac=np.zeros(len(x));bounded_record=None
    if translate_camera or translate_flight:
        # Constant camera-center translation has determinant one and preserves
        # the static four-line projection exactly for a rigid tie translation.
        # The physical priors and all ball pixels are still re-evaluated.
        base=MarginalModel(BASE_INPUT);u=u.copy()
        if not bounded:u[:,18:21]+=m.xyz.mean(axis=(0,1))-base.xyz.mean(axis=(0,1))
        if translate_flight:
            delta,flight_record=flight_shift(u,base,m)
            if bounded:u,flight_logjac,bounded_record=bounded_flight_map(u,delta)
            else:u[:,4:6]+=delta
    xx=unpack(u,m);logjac=np.zeros(len(x));tube_stats=np.empty((0,5))
    if tube:
        from contact_transport import map_cached,source_bounds,curve_for
        source_path=ROOT/'results/source_tube_bounds.npy'
        if not source_path.exists():
            np.save(source_path,source_bounds(x,x[:,0]-cache['u'][:,0],curve_for(base),base.radius))
        xx,logjac,tube_stats=map_cached(xx,xx[:,0]-u[:,0],np.load(source_path),curve_for(m),base.radius)
    v=m.evaluate(xx);lw=v[:,0]+v[:,1]-base_lp+logjac+flight_logjac
    w=np.exp(lw-logsumexp(lw));ess=1/(w@w)
    wall=np.array(json.loads((PROJECT/'data/reconstruction/uncertainty_model/wall_trace.json').read_text())['world_xy_ft'])
    o=marginal_outcomes(xx,wall,*quadrature(81));out,se,jk=jackknife(o,lw,shape)
    b,bse,bjk=jackknife(bo,np.zeros(len(bo)),shape);diffjk=jk-bjk
    dse=np.sqrt((shape[1]-1)/shape[1]*np.sum((diffjk-diffjk.mean(0))**2,axis=0))
    # Tail shape is an additional warning statistic, never a replacement for ESS.
    ws=np.sort(w[w>0]);n_tail=min(len(ws)//5,int(3*np.sqrt(len(ws))));threshold=ws[-n_tail-1]
    try:k=float(genpareto.fit(ws[-n_tail:]/threshold-1,floc=0)[0])
    except Exception:k=None
    group_summaries=[]
    labels=np.load(BASE_RUN)['initial_group'];ix=np.arange(len(x)).reshape(shape)
    for g in range(4):
        ii=ix[:,labels==g].ravel();group_summaries.append(summarize(o[ii],lw[ii]).tolist())
    adequate=bool(ess>=.2*len(x) and (k is None or k<.7) and se[3]<.005)
    record={'case':cid,'mode':mode,'amplitude_ft':amp,'hypothetical_diagnostic_only':True,
      'measured_deformation':False,'validated_physical_bound':False,'geometry_prior_assigned':False,
      'method':'Exact target weighting with contact-tube interval map and width-ratio Jacobian' if tube else 'Exact target importance weighting after preserved unit-Jacobian geometry/contact/camera shears',
      'contact_tube_support_map':tube,
      'bounded_flight_map':bounded_record,
      'tube_map_finite_fraction':float(np.isfinite(logjac).mean()),
      'constant_camera_center_translation_in_transport':bool((translate_camera or translate_flight) and not bounded),
      'constant_flight_transport':flight_record,
      'first_camera_recalibrated_or_preserved_matching_fit':True,'second_camera_pose_and_focal_transported_and_reweighted':True,
      'reference_case_inputs_reused':reuse,'draws':len(x),'finite_fraction':float(np.isfinite(lw).mean()),
      'importance_ess':float(ess),'ess_fraction':float(ess/len(x)),'maximum_weight':float(w.max()),
      'tail_shape_diagnostic_k':k,'adequate_overlap':adequate,'distance_q05_q50_q95_ft':out[:3].tolist(),
      'fair_wall_probability':float(out[3]),'chain_jackknife_mcse_q05_q50_q95_probability':se.tolist(),
      'difference_from_preserved_baseline_q05_q50_q95_probability':(out-b).tolist(),
      'paired_difference_mcse':dse.tolist(),'group_summaries':group_summaries,'seconds':time.time()-start,
      'scope':'Scenario-conditional reconstruction only, not an updated event estimate or a geometry-averaged posterior.'}
    np.savez_compressed(dest/(stem+'_arrays.npz'),log_weights=lw,outcomes=o,jackknife=jk,paired_difference_jackknife=diffjk,tube_stats=tube_stats,flight_log_jacobian=flight_logjac)
    (dest/(stem+'.json')).write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('amplitude',type=float);p.add_argument('--threads',type=int,default=4);p.add_argument('--reuse');p.add_argument('--translate-camera',action='store_true');p.add_argument('--translate-flight',action='store_true');p.add_argument('--tube',action='store_true');p.add_argument('--bounded',action='store_true');a=p.parse_args();run(a.mode,a.amplitude,a.threads,a.reuse,a.translate_camera,a.translate_flight,a.tube,a.bounded)
