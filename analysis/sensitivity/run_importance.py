import contextlib,json,time
from bootstrap import ROOT
from scenarios import MODES,case_id
from evaluate_sensitivity import run

cases=[('shared_z',-1.5,'inference_lower')]+[(m,a,None) for m in MODES if m!='shared_z' for a in [-1.,1.]]
for mode,amp,reuse in cases:
    cid=case_id(mode,amp)
    with (ROOT/'results'/f'weighting_{cid}.log').open('w') as f,contextlib.redirect_stdout(f):
        run(mode,amp,4,reuse,True,True)
    rec=json.loads((ROOT/'results/cases'/cid/'importance_flight.json').read_text())
    print(json.dumps({k:rec[k] for k in ['case','importance_ess','adequate_overlap','distance_q05_q50_q95_ft','fair_wall_probability','paired_difference_mcse']}),flush=True)
