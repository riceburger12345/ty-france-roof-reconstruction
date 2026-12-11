import contextlib,json
from bootstrap import ROOT
from scenarios import case_id
from evaluate_sensitivity import run

cases=[('shared_z',-1.5,'inference_lower'),('shared_z',1.5,'inference_upper'),('3BL_z',0.,None)]
cases += [(m,a,None) for m in ['differential_z','3BL_z','3BL_slope_z','3BL_H2_z','3BL_transverse','3BL_along'] for a in [-1.,1.]]
cases += [(m,a,None) for m in ['shared_z','differential_z','3BL_z','3BL_H2_z','3BL_transverse','3BL_along'] for a in [-.5,.5]]
cases += [('3BL_bow_z',a,None) for a in [-.25,.25]]
for mode,amp,reuse in cases:
    cid=case_id(mode,amp)
    with (ROOT/'results'/f'tube_{cid}.log').open('w') as f,contextlib.redirect_stdout(f):
        run(mode,amp,2,reuse,True,True,True)
    j=json.loads((ROOT/'results/cases'/cid/'importance_tube.json').read_text())
    print(json.dumps({k:j[k] for k in ['case','distance_q05_q50_q95_ft','fair_wall_probability','adequate_overlap','finite_fraction','ess_fraction','paired_difference_mcse']}),flush=True)
