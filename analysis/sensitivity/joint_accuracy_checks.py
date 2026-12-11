"""Hypothetical signed corners of a LOCAL linear accuracy budget.

Not a physical displacement envelope or exhaustive nonlinear worst-case proof.
One/two-inch amplitudes apply to each named independent basis coefficient,
not directly to every XYZ coordinate. There are no scenario probabilities.
"""
import json,contextlib
import numpy as np
from bootstrap import ROOT
from scenarios import geometry,case_id
from prepare_case import prepare
from evaluate_sensitivity import run

SIGNS={'shared_z':1,'differential_z':1,'3BL_slope_z':1,'4BL_slope_z':-1,
       '3BL_H2_z':1,'4BL_H2_z':-1,'3BL_transverse':1,'4BL_transverse':1,
       '3BL_along':-1,'4BL_along':-1,'3BL_bow_z':-1}
_,_,original=geometry('shared_z',0)
for amp in [-1/12,1/12,-2/12,2/12]:
    nodes={p:n.copy() for p,n in original.items()}
    for mode,sign in SIGNS.items():
        if mode=='3BL_bow_z':continue
        _,_,nn=geometry(mode,amp*sign)
        for p in nodes:nodes[p]+=nn[p]-original[p]
    anchors=np.vstack([nodes['3BL'][[2,1,0]],nodes['4BL'][[2,1,0]]]);ends=nodes['3BL'][[1,2]]
    v=ends[1]-ends[0];normal=np.cross(v,[0,0,1]);normal/=np.linalg.norm(normal)
    if normal[0]<0:normal=-normal
    strands=np.array([ends+normal*a+[0,0,b] for a,b in [(1.5,1.5),(-1.5,1.5),(1.5,-1.5),(-1.5,-1.5)]])
    cid=case_id('joint_budget',amp)
    with (ROOT/'results'/f'joint_{cid}.log').open('w') as f,contextlib.redirect_stdout(f):
        dest=prepare('joint_budget',amp,override=(anchors,strands,nodes),definition='Signed local wall-probability corner; see joint_coefficients.json')
        np.savez_compressed(dest/'inputs/bow_geometry.npz',endpoints_ft=strands,amplitude_ft=-amp)
        (dest/'joint_coefficients.json').write_text(json.dumps({'coefficient_amplitude_ft':amp,'coefficients_ft':{k:amp*v for k,v in SIGNS.items()},'hypothetical_only':True,'nonlinear_global_bound':False},indent=2)+'\n')
        run('joint_budget',amp,2,translate_camera=True,translate_flight=True,tube=True,bounded=True)
    j=json.loads((dest/'importance_bounded.json').read_text());print(json.dumps({k:j[k] for k in ['case','distance_q05_q50_q95_ft','fair_wall_probability','adequate_overlap','paired_difference_mcse']}),flush=True)
