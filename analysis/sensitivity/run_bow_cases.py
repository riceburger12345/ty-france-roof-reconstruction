import shutil,json
import numpy as np
from numba import set_num_threads
from bootstrap import ROOT,BASE_INPUT
from bowed_model import BowedModel,predicted_lines
from marginal_flight_model import MarginalModel
from scenarios import case_id
from evaluate_sensitivity import run,cache_base

set_num_threads(2);base=MarginalModel(BASE_INPUT);cache=cache_base(2)
for amp in [0.,-.25,.25,-1.,1.]:
    dest=ROOT/'results/cases'/case_id('3BL_bow_z',amp);inp=dest/'inputs';inp.mkdir(parents=True,exist_ok=True)
    for f in BASE_INPUT.glob('*.npz'):shutil.copyfile(f,inp/f.name)
    np.savez_compressed(inp/'bow_geometry.npz',endpoints_ft=base.xyz,amplitude_ft=amp)
    (dest/'ready.json').write_text(json.dumps({'mode':'3BL_bow_z','amplitude_ft':amp,
      'hypothetical_diagnostic_only':True,'measured_or_bounded_deformation':False,
      'definition':'All four strands: z(s) -= amplitude*4*s*(1-s), endpoints H2/H3 fixed; positive amplitude bows down.',
      'first_camera_fit_reused_reason':'All six saddle controls are unchanged. Reusing exactly matching baseline fit is consistent.',
      'second_camera_fully_free':True,'new_pixel_observations':False,'subdivisions':64},indent=2)+'\n')
    if amp==0:
        m=BowedModel(inp);x=cache['x'][::16];v=m.evaluate(x);bv=base.evaluate(x)
        ok=np.isfinite(v[:,1]);err=v[ok]-bv[ok]
        r={'finite_fraction':float(ok.mean()),'max_target_difference':float(abs(err[:,:2].sum(1)).max()),'max_contact_time_difference_s':float(abs(err[:,6]).max())}
        assert ok.all() and r['max_target_difference']<1e-6
        (ROOT/'results/bow_zero_validation.json').write_text(json.dumps(r,indent=2)+'\n');print('ZERO_BOW',r,flush=True)
        continue
    run('3BL_bow_z',amp,2,translate_camera=True,translate_flight=True)
