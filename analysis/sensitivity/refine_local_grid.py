"""Half-step checks near zero; hypothetical diagnostic coordinates only."""
import contextlib,json
from bootstrap import ROOT
from prepare_case import prepare
from evaluate_sensitivity import run
from scenarios import case_id
for mode in ['shared_z','differential_z','3BL_z','3BL_H2_z','3BL_transverse','3BL_along']:
    for amp in [-.5,.5]:
        cid=case_id(mode,amp)
        with (ROOT/'results'/f'local_{cid}.log').open('w') as f,contextlib.redirect_stdout(f):
            prepare(mode,amp);run(mode,amp,2,translate_camera=True,translate_flight=True)
        j=json.loads((ROOT/'results/cases'/cid/'importance_flight.json').read_text())
        print(json.dumps({k:j[k] for k in ['case','distance_q05_q50_q95_ft','fair_wall_probability','adequate_overlap','paired_difference_mcse']}),flush=True)
