"""Verify public saved arrays and arithmetic. This is NOT the private 71-check audit."""
import argparse, hashlib, importlib.util, platform
import numpy as np
from common import ROOT,read,write_json,output_dir,ordinary,scenario

def verify():
    checks=[]
    def check(name,a,b,tol=1e-9):
        a=np.asarray(a);b=np.asarray(b)
        ok=a.shape==b.shape and np.allclose(a,b,rtol=0,atol=tol,equal_nan=False)
        err=float(np.max(np.abs(a-b))) if a.size and a.shape==b.shape else None
        if not ok: raise AssertionError((name,err,tol))
        checks.append(dict(name=name,passed=True,max_absolute_error=err,tolerance=tol))
    manifest=read('PUBLIC_MANIFEST.json')
    for e in manifest['files']:
        p=ROOT/e['path']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=e['sha256']: raise AssertionError('Hash mismatch: '+e['path'])
    checks.append(dict(name='Public manifest payload hashes',passed=True,files=len(manifest['files'])))
    b=read('results/authoritative/followup_decision.json')
    metrics=read('results/authoritative/report_metrics.json')
    with np.load(ROOT/'data/derived/principal_validation.npz',allow_pickle=False) as z: o=z['outcomes']
    if o.shape!=(2400,32,5) or not np.isfinite(o).all(): raise AssertionError('Principal outcome shape/values')
    if not np.all((o[:,:,1]>=0)&(o[:,:,1]<=1)):raise AssertionError('Probability support')
    base=ordinary(o)
    check('Principal 81-node outcomes',base,[*np.asarray(b['distance_quantiles_ft'])[[0,2,4]],b['wall_probability']])
    check('Report principal',base,[*metrics['principal']['q05_median_q95_ft'],metrics['principal']['fair_wall_probability']])
    check('Fair landing is a different quantity',o[:,:,4].mean(),metrics['principal']['landing_fair_fraction_separate_quantity'])
    with np.load(ROOT/'data/derived/principal_trace.npz',allow_pickle=False) as z:
        check('Impact time quantiles',np.quantile(z['trace_samples'][:,:,11],[.05,.5,.95]),metrics['principal']['impact_time_q05_q50_q95_s'])
        v=read('results/authoritative/validation.json')
        check('Wall 81 minus 21 node mean',(o[:,:,1]-z['trace_outcomes'][:,:,1]).mean(),v['quadrature_probability_difference_81_minus_21'])
    no=read('results/authoritative/no_camera_comparison.json')
    with np.load(ROOT/'data/derived/no_camera_samples.npz',allow_pickle=False) as z:
        check('No-camera distance quantiles (saved rounding tolerance)',np.quantile(z['distance'],[.05,.1,.5,.9,.95]),no['distance_q05_q10_q50_q90_q95_ft'],1e-4)
    nq=np.asarray(no['distance_q05_q10_q50_q90_q95_ft'])[[0,2,4]]
    check('Median shift',base[1]-nq[1],metrics['comparison']['median_shift_ft'])
    check('Interval width reduction',1-(base[2]-base[0])/(nq[2]-nq[0]),metrics['comparison']['interval_width_reduction_fraction'])
    check('Clearance shift, percentage points',100*(base[3]-no['fair_wall_probability_81point']),metrics['comparison']['clearance_shift_percentage_points'])
    spec=importlib.util.spec_from_file_location('geometry',ROOT/'analysis/measured/record_geometry.py')
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    saved=read('data/geometry/record_geometry_candidate.json')
    for panel in ['3BL','4BL']:check(panel+' nominal nodes',g.nodes(panel),saved['nodes'][panel])
    with np.load(ROOT/'data/model_inputs/structural_inputs.npz',allow_pickle=False) as z:
        check('Four nominal strands',z['strands_ft'],g.strands())
        check('Collision radius ft',z['ball_radius_ft']+z['cable_radius_ft'],.0366/.3048+2/12)
    d=read('results/authoritative/diagnostics.json')['diagnostics']
    for key,field,func in [('rank_folded_split_rhat','maximum_rhat',max),('bulk_ess','minimum_bulk_ess',min),('tail_ess','minimum_tail_ess',min)]:
        check('Saved diagnostics reconciliation: '+key,func(x[key] for x in d.values()),b[field])
    s=read('results/sensitivity/summary.json')
    check('Sensitivity baseline',s['preserved_conditional_q05_q50_q95_probability'],base)
    for pair in s['selected_pairs']:
        vals=[]
        for sign in ['minus','plus']:
            item=pair[sign];v=scenario(item['case']);vals.append(v)
            check('Scenario '+item['case'],v,item['values'])
        check('Slope '+pair['mode'],(vals[1]-vals[0])/(2*pair['amplitude_ft']),pair['slope_per_foot'])
    for c in s['combined_corners']:
        inch=c['each_basis_coefficient_halfwidth_inches'];amp='0d0833333' if inch==1 else '0d166667';v=[]
        for sign,label in [('m','minus'),('p','plus')]:
            case=f'joint_budget_{sign}{amp}';x=scenario(case);v.append(x);check('Corner '+case,x,c[label])
        check(f'Corner spread {inch} inch',v[1]-v[0],c['full_difference'])
    return dict(status='passed',audit='Public saved-result audit; not the original 71-check private audit',checks=checks,principal_q05_median_q95_probability=base.tolist(),runtime=dict(python=platform.python_version(),numpy=np.__version__),scope_limits=[
        'No inference, camera optimization, or new geometry is run.',
        'No-camera 81-node wall probability is a saved summary; its distance quantiles are independently recomputed.',
        'Convergence and fine-step diagnostics are reconciled saved results here; not recomputed by this command.',
        'Selected scenario outcomes and weights are independently summarized; transformed states and calibration raw matches are excluded.',
        'Source interpretation and installed geometry cannot be verified from a hash.'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='build/verification');a=p.parse_args()
    result=verify();write_json(output_dir(a.output)/'public_verification.json',result)
    print(f"PASS: {len(result['checks'])} public saved-result checks. No posterior run.")
    print(result['principal_q05_median_q95_probability'])
