"""Measure finer-contact-step effects on the entire retained posterior trace."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from numba import set_num_threads
from record_geometry import ROOT
from marginal_flight_model import MarginalModel
from independent_importance_check import weighted_quantile

def run(a):
    set_num_threads(4);p=Path(a.run).resolve();z=np.load(p);x=z['trace_samples'].reshape((-1,29));lp=z['trace_logp'].ravel();o=z['trace_outcomes'].reshape((-1,5));m=MarginalModel(ROOT/'results/inference_primary_extended',dt=.005);v=m.evaluate(x);delta=v[:,0]+v[:,1]-lp;finite=np.isfinite(delta);w=np.exp(delta-logsumexp(delta));n=len(x);nominal=weighted_quantile(o[:,0],np.ones(n)/n,[.05,.5,.95]);refined=weighted_quantile(o[:,0],w,[.05,.5,.95]);p0=o[:,1].mean();p1=float(w@o[:,1])
    # Boundary states get a second refinement to distinguish interpolation
    # ambiguity from an incorrectly chosen strand or a substantive new mode.
    edge=np.where(~finite)[0];quarter=MarginalModel(m.root,dt=.0025);edgevalues=quarter.evaluate(x[edge]) if len(edge) else np.empty((0,7))
    rec={'run':str(p.relative_to(ROOT)),'retained_draws':n,'finite_at_halved_contact_step':int(finite.sum()),'invalid_at_halved_contact_step':int((~finite).sum()),'invalid_fraction':float((~finite).mean()),'importance_ess':float(1/(w@w)),'importance_ess_fraction':float(1/(w@w)/n),'maximum_weight':float(w.max()),'nominal_distance_q05_q50_q95':nominal.tolist(),'halved_step_reweighted_distance_q05_q50_q95':refined.tolist(),'distance_quantile_change_ft':(refined-nominal).tolist(),'nominal_wall_probability':float(p0),'halved_step_reweighted_wall_probability':p1,'wall_probability_change':p1-float(p0),'log_target_change_q001_q50_q999':np.quantile(delta[finite],[.001,.5,.999]).tolist(),'halved_step_invalid_states_valid_at_quarter_step':int(np.isfinite(edgevalues[:,1]).sum()),'adequate_overlap':bool(1/(w@w)>.99*n),'interpretation':'Numerical sensitivity check only. Tiny contact-support changes are disclosed; no states are silently deleted from the nominal posterior.'}
    p.with_name(p.stem+'_full_finer_target.json').write_text(json.dumps(rec,indent=2)+'\n');np.savez_compressed(p.with_name(p.stem+'_full_finer_target.npz'),log_target_change=delta,normalized_weights=w,edge_indices=edge,quarter_step_edge_values=edgevalues);print(json.dumps(rec,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');run(p.parse_args())
