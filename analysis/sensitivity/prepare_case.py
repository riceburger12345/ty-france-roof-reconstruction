"""Recalibrate all first-view poses/lens terms and their Laplace uncertainty."""
import argparse,json,shutil,time
import numpy as np
import cv2
from scipy.sparse import load_npz
from bootstrap import ROOT,MEASURED,PROJECT,BASE_INPUT
from scenarios import geometry,case_id,MODES
from calibrator import refine

def prepare(mode,amp,draws=48,override=None,definition=None):
    dest=ROOT/'results/cases'/case_id(mode,amp);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'ready.json').exists():return dest
    anchors,strands,nodes=geometry(mode,amp) if override is None else override
    camera=dest/'camera';source=MEASURED/'results/camera_primary'
    start=time.time()
    refine(PROJECT,1.,100,PROJECT/'data/reconstruction/camera_center_check/additional_links.json',
           'principal_radial',camera,0.,anchors,np.load(source/'joint_parameters.npy'))
    summary=json.loads((camera/'refinement_summary.json').read_text())
    if not summary['optimizer_success'] or not summary['roof_positive_depths']:raise RuntimeError('Calibration failed: '+str(dest))
    x=np.load(camera/'joint_parameters.npy');J=load_npz(camera/'jacobian.npz');H=(J.T@J).toarray();cov=np.linalg.inv(H)
    eig=np.linalg.eigvalsh(H)
    if eig[0]<=0:raise RuntimeError('Calibration Hessian is not positive definite')
    rng=np.random.default_rng(202610171);L=np.linalg.cholesky((cov+cov.T)/2);xxs=[];rejected=0
    while len(xxs)<draws:
        xx=x+L@rng.normal(size=len(x))
        if not(-.15<xx[-1]<.15 and 240<xx[-3]<720 and 135<xx[-2]<405):rejected+=1;continue
        xxs.append(xx)
    d=dict(np.load(BASE_INPUT/'inputs.npz'));ids=[summary['nodes'].index(str(f)) for f in d['frames1']];me=summary['motion_end']
    RR=[];CC=[];FF=[];PP=[];KK=[]
    for xx in xxs:
        m=np.vstack([np.r_[np.zeros(3),xx[6]-np.log(2)],xx[7:me].reshape(-1,4)])
        RR.append([cv2.Rodrigues(m[i,:3])[0]@cv2.Rodrigues(xx[:3])[0] for i in ids]);CC.append(xx[3:6]*.3048)
        FF.append(np.exp(m[ids,3])*2);PP.append(xx[-3:-1]*2);KK.append(xx[-1])
    d.update(R1=np.array(RR),C1=np.array(CC),focal1=np.array(FF),pp1=np.array(PP),k1=np.array(KK),camera_weights=np.ones(draws)/draws)
    inp=dest/'inputs';inp.mkdir(exist_ok=True);np.savez_compressed(inp/'inputs.npz',**d)
    for name in ['distance_density.npz','manual_motion_covariance.npz']:shutil.copyfile(BASE_INPUT/name,inp/name)
    ss=dict(np.load(BASE_INPUT/'structural_inputs.npz'));ss['strands_ft']=strands
    np.savez_compressed(inp/'structural_inputs.npz',**ss)
    protected=['frames1','frames2','xy1','xy2','pts1','pts2','reg_a','reg_b','reg_pts']
    original=np.load(BASE_INPUT/'inputs.npz');assert all(np.array_equal(d[k],original[k]) for k in protected)
    rec={'case':case_id(mode,amp),'mode':mode,'amplitude_ft':amp,'definition':definition or MODES[mode],
         'hypothetical_diagnostic_only':True,'measured_or_bounded_deformation':False,'scenario_probability':None,
         'camera_recalibrated':True,'calibration_draws':draws,'draw_seed':202610171,'rejected_draws':rejected,
         'anchors_ft':anchors.tolist(),'strands_ft':strands.tolist(),'nodes_ft':{k:v.tolist() for k,v in nodes.items()},
         'hessian_minimum_eigenvalue':float(eig[0]),'observations_unchanged':True,'seconds':time.time()-start}
    (dest/'ready.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:rec[k] for k in ['case','seconds','camera_recalibrated']}),flush=True)
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=list(MODES));p.add_argument('amplitude',type=float);a=p.parse_args();prepare(a.mode,a.amplitude)
