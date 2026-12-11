"""Sequential, isolated hypothetical calibrations; originals are read-only."""
import contextlib,json,time
from bootstrap import ROOT
from scenarios import MODES,case_id
from prepare_case import prepare

cases=[(m,a) for m in MODES if m!='shared_z' for a in [-1.,1.]]
(ROOT/'results/scenario_plan.json').write_text(json.dumps({'hypothetical_only':True,'no_probabilities':True,
 'units':'feet','modes':MODES,'initial_grid':cases,'materiality_full_spread':{'median_ft':5,'interval_endpoint_ft':10,'wall_probability':.05},
 'amplitudes_are_measured_or_validated_bounds':False},indent=2)+'\n')
for mode,amp in cases:
    log=ROOT/'results'/f'calibration_{case_id(mode,amp)}.log'
    start=time.time()
    with log.open('w') as f,contextlib.redirect_stdout(f):prepare(mode,amp)
    print(json.dumps({'ready':case_id(mode,amp),'seconds':round(time.time()-start,2)}),flush=True)
