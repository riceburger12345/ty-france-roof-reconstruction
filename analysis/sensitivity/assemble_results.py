"""Summarize separate diagnostic cases; never mix geometry posteriors."""
import json
import numpy as np
from bootstrap import ROOT,INTERPRET
from scenarios import case_id,MODES
from evaluate_sensitivity import jackknife

LABELS={'shared_z':'Shared vertical shift','differential_z':'3BL minus 4BL height difference',
 '3BL_z':'3BL vertical shift','4BL_z':'4BL vertical shift','3BL_slope_z':'3BL H1–H3 rise change',
 '4BL_slope_z':'4BL H1–H3 rise change','3BL_H2_z':'3BL H2 bend','4BL_H2_z':'4BL H2 bend',
 '3BL_transverse':'3BL transverse position','4BL_transverse':'4BL transverse position',
 '3BL_along':'3BL along-span position','4BL_along':'4BL along-span position','3BL_bow_z':'3BL inter-hanger bow'}
AMPS={'shared_z':1.5,'differential_z':.5,'3BL_z':.5,'4BL_z':1.,'3BL_slope_z':1.,'4BL_slope_z':1.,
 '3BL_H2_z':.5,'4BL_H2_z':1.,'3BL_transverse':.5,'4BL_transverse':1.,'3BL_along':.5,'4BL_along':1.,'3BL_bow_z':.25}
comparison=json.loads((INTERPRET/'results/structural_interpretation/comparison.json').read_text())
base=comparison['reference_cases'][1];baseline=np.r_[base['distance_q05_q50_q95_ft'],base['fair_wall_probability']]

def get(mode,amp):
    if mode=='shared_z' and abs(amp)==1.5:
        key='upper_row_reference' if amp<0 else 'lower_row_reference';r=next(x for x in comparison['reference_cases'] if x['id']==key)
        oo=np.load(INTERPRET/'results/structural_interpretation'/key/'validated_outcomes.npz')['outcomes'];_,se,jk=jackknife(oo.reshape((-1,5)),np.zeros(oo.shape[0]*oo.shape[1]),oo.shape[:2])
        return {'case':case_id(mode,amp),'values':np.r_[r['distance_q05_q50_q95_ft'],r['fair_wall_probability']],
                'se':se,'jk':jk,'adequate':True,'ess_fraction':None,'finite_fraction':1.,'source':'Completed preserved reference-case MCMC, reused unchanged'}
    dest=ROOT/'results/cases'/case_id(mode,amp);stem='importance_flight' if mode.startswith('4BL') else 'importance_bounded'
    j=json.loads((dest/(stem+'.json')).read_text());z=np.load(dest/(stem+'_arrays.npz'))
    return {'case':j['case'],'values':np.r_[j['distance_q05_q50_q95_ft'],j['fair_wall_probability']],
      'se':np.array(j['chain_jackknife_mcse_q05_q50_q95_probability']),'jk':z['jackknife'],
      'adequate':j['adequate_overlap'],'ess_fraction':j['ess_fraction'],'finite_fraction':j['finite_fraction'],
      'source':stem,'record':j}

def summarize_pair(mode,amp):
    minus=get(mode,-amp);plus=get(mode,amp);delta=plus['values']-minus['values'];slope=delta/(2*amp)
    if mode=='shared_z' and amp==1.5:se=np.sqrt(minus['se']**2+plus['se']**2)/(2*amp)
    else:
        jk=(plus['jk']-minus['jk'])/(2*amp);se=np.sqrt(31/32*np.sum((jk-jk.mean(0))**2,axis=0))
    thresholds=np.array([10,5,10,.05]);limit=np.divide(thresholds,2*abs(slope),out=np.full(4,np.inf),where=abs(slope)>0)
    conservative=thresholds/(2*(abs(slope)+2*se))
    row={'mode':mode,'label':LABELS[mode],'amplitude_ft':amp,'minus':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in minus.items() if k not in ['jk','record']},
         'plus':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in plus.items() if k not in ['jk','record']},
         'signed_full_difference_q05_q50_q95_probability':delta.tolist(),'absolute_full_difference':abs(delta).tolist(),
         'slope_per_foot':slope.tolist(),'slope_mcse':se.tolist(),'local_linear_halfwidth_limits_ft':limit.tolist(),
         'limiting_halfwidth_ft':float(min(limit)),'mcse_conservative_linear_halfwidth_ft':float(min(conservative)),
         'limiting_metric':['q05','median','q95','wall_probability'][int(np.argmin(limit))],
         'one_at_a_time_thresholds_pass_at_tested_amplitude':bool(np.all(abs(delta)<thresholds)),
         'all_overlap_flags_pass':bool(minus['adequate'] and plus['adequate'])}
    return row

rows=[summarize_pair(mode,amp) for mode,amp in AMPS.items()]
local={r['mode']:r for r in rows}
# Local shared derivative is used only for the joint linear diagnostic budget;
# authoritative +/-1.5-ft numbers above remain the completed MCMC comparison.
local['shared_z']=summarize_pair('shared_z',.5)
basis=[k for k in AMPS if k not in ['3BL_z','4BL_z']]
S=np.array([local[k]['slope_per_foot'] for k in basis]);SE=np.array([local[k]['slope_mcse'] for k in basis]);sumabs=abs(S).sum(0)
limits=np.array([10,5,10,.05])/(2*sumabs)
corners=[]
for a in [1/12,2/12]:
    mm=get('joint_budget',-a);pp=get('joint_budget',a);diff=pp['values']-mm['values'];jk=pp['jk']-mm['jk'];se=np.sqrt(31/32*np.sum((jk-jk.mean(0))**2,axis=0))
    coefficients=json.loads((ROOT/'results/cases'/case_id('joint_budget',a)/'joint_coefficients.json').read_text())['coefficients_ft']
    signs=np.array([coefficients[k]/a for k in basis])
    corners.append({'each_basis_coefficient_halfwidth_inches':a*12,'minus':mm['values'].tolist(),'plus':pp['values'].tolist(),
     'full_difference':diff.tolist(),'full_difference_mcse':se.tolist(),'thresholds_pass':bool(np.all(abs(diff)<np.array([10,5,10,.05]))),
     'overlap_flags_pass':bool(mm['adequate'] and pp['adequate']),'finite_fractions':[mm['finite_fraction'],pp['finite_fraction']],
     'aligned_corner_linear_prediction_full_difference':(2*a*(S*signs[:,None]).sum(0)).tolist(),
     'local_l1_full_spread_budget_by_metric':(2*a*sumabs).tolist(),'not_an_exhaustive_nonlinear_bound':True})

all_records=[]
for f in sorted((ROOT/'results/cases').glob('*/importance_bounded.json')):all_records.append(json.loads(f.read_text()))
for f in sorted((ROOT/'results/cases').glob('4BL*/importance_flight.json')):all_records.append(json.loads(f.read_text()))
fits=[json.loads(f.read_text()) for f in (ROOT/'results/cases').glob('*/camera/refinement_summary.json')]
cal={'new_fit_count':len(fits),'all_optimizer_success':all(j['optimizer_success'] for j in fits),'all_roof_positive_depths':all(j['roof_positive_depths'] for j in fits)}
for key in ['cost','roof_vector_rms_px','initial_landmark_rms_scalar_px']:
    cal[key+'_range']=[min(j[key] for j in fits),max(j[key] for j in fits)]
for view in ['first','wide']:
    cal[view+'_heldout_median_px_range']=[min(j['heldout_background'][view]['median_native_px'] for j in fits),max(j['heldout_background'][view]['median_native_px'] for j in fits)]

result={'status':'hypothetical_geometry_sensitivity_and_accuracy_planning_only','event_estimate_updated':False,
 'geometry_distribution_assigned':False,'geometry_averaged_posterior_created':False,'preserved_conditional_q05_q50_q95_probability':baseline.tolist(),
 'prior_materiality_full_spread':{'median_ft':5,'interval_endpoint_ft':10,'wall_probability':.05},
 'selected_pairs':rows,'independent_local_basis':basis,'local_l1_slope_sum':sumabs.tolist(),
 'local_equal_halfwidth_linear_limits_inches':(12*limits).tolist(),
 'local_equal_halfwidth_conservative_linear_limits_inches':(12*np.array([10,5,10,.05])/(2*(abs(S)+2*SE).sum(0))).tolist(),
 'local_linear_budget_not_a_physical_or_global_nonlinear_bound':True,'combined_corners':corners,'calibration_checks':cal,
 'scenario_records':all_records,
 'caveats':['The grid is not a measured displacement range or a probability distribution.',
 'One-at-a-time accuracy limits do not apply simultaneously.',
 'Linear threshold crossings outside tested amplitudes are planning extrapolations, not certified tolerances.',
 'Finite contact and prior-support boundaries are audited; importance diagnostics do not prove global posterior coverage.',
 'The second-camera coordinates remain nuisance parameters; importance weights include their priors and all preserved pixel likelihoods.',
 'The first camera uses the existing conditional calibration model and 48 Laplace draws; residual/error scales remain conditional.',
 'A parabolic bow is one diagnostic shape, not a structural model or bound on all possible strand shapes.']}
(ROOT/'results/geometry_sensitivity_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'rows':len(rows),'calibrations':cal,'joint':corners,'local_limits_inches':result['local_equal_halfwidth_linear_limits_inches']},indent=2))
