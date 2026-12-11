"""Primary sensitivity grid; support-preserving proposal transformations."""
import contextlib,json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from bootstrap import ROOT
from scenarios import case_id
from evaluate_sensitivity import run
cases=[('shared_z',-1.5,'inference_lower'),('shared_z',1.5,'inference_upper'),('3BL_z',0.,None)]
cases += [(m,a,None) for m in ['differential_z','3BL_z','3BL_slope_z','3BL_H2_z','3BL_transverse','3BL_along'] for a in [-1.,1.]]
cases += [(m,a,None) for m in ['shared_z','differential_z','3BL_z','3BL_H2_z','3BL_transverse','3BL_along'] for a in [-.5,.5]]
cases += [('3BL_bow_z',a,None) for a in [-.25,.25]]
def one(item):
    mode,amp,reuse=item
    cid=case_id(mode,amp)
    if not (ROOT/'results/cases'/cid/'importance_bounded.json').exists():
        cmd=[sys.executable,str(ROOT/'analysis/evaluate_sensitivity.py'),mode,str(amp),'--threads','2','--translate-flight','--tube','--bounded']
        if reuse:cmd.extend(['--reuse',reuse])
        with (ROOT/'results'/f'bounded_{cid}.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    j=json.loads((ROOT/'results/cases'/cid/'importance_bounded.json').read_text())
    return {k:j[k] for k in ['case','distance_q05_q50_q95_ft','fair_wall_probability','adequate_overlap','finite_fraction','ess_fraction','paired_difference_mcse']}

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(one,item) for item in cases]
        for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
