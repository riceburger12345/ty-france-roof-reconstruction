"""Computational proposal learned from completed baseline chain, never a prior."""
import json
import numpy as np
from numba import set_num_threads
from bootstrap import ROOT,BASE_INPUT
from evaluate_sensitivity import cache_base
from polynomial_transport import fit_transport
from independence_proposal import fit
from camera_line_coordinates import unpack
from marginal_flight_model import MarginalModel

set_num_threads(2);d=ROOT/'results/refined_proposal';d.mkdir(exist_ok=True)
c=cache_base(2);rng=np.random.default_rng(202610295);ids=rng.choice(len(c['u']),18000,replace=False);u=c['u'][ids]
t=fit_transport(u,d/'transport.npz');v=t.forward(u);np.save(d/'covariance.npy',np.cov(v,rowvar=False)+np.eye(29)*1e-12)
q=fit(v,16,202610295,d/'proposal.npz');p=q.draw(rng,8192);model=MarginalModel(BASE_INPUT);x=unpack(t.inverse(p),model);target=model.evaluate(x)
i=rng.integers(len(u),size=len(p));delta=target[:,0]+target[:,1]-c['lp'][ids[i]]+q.logq(v[i])-q.logq(p)
r={'training_draws':len(u),'source':'completed baseline 240000-move chain','mean_independence_acceptance':float(np.exp(np.minimum(0,delta)).mean()),'finite_fraction':float(np.isfinite(target[:,1]).mean()),'no_physical_model_changes':True}
(d/'pilot.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
