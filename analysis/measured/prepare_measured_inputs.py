"""Use original pixels/timing; rebuild only calibration and structural input arrays."""
import argparse,json,shutil,sys
import numpy as np
import cv2
from scipy.sparse import load_npz
from scipy.spatial.transform import Rotation,Slerp
from scipy.ndimage import gaussian_filter1d
from record_geometry import ROOT,DATA,strands

def rays(p,f):
    a=np.c_[(p-[960,540])/f,np.ones(2)];return a/np.linalg.norm(a,axis=1)[:,None]

def chain(pa,pb,nt,pts,f0):
    rot=[Rotation.identity()];f=[f0]
    for p,q in zip(pa,pb):
        a=rays(p,f[-1]);c=a[0]@a[1];aa=q[0]-[960,540];bb=q[1]-[960,540];dot=aa@bb
        roots=np.roots([1-c*c,2*dot-c*c*(aa@aa+bb@bb),dot*dot-c*c*(aa@aa)*(bb@bb)])
        valid=[float(z.real) for z in roots if abs(z.imag)<1e-6 and z.real>0]
        if not valid:raise ValueError('No focal root')
        f.append(np.sqrt(max(valid)));rr,_=Rotation.align_vectors(rays(q,f[-1]),a);rot.append(rr*rot[-1])
    sl=Slerp(nt,Rotation.concatenate(rot));return (sl(pts)*sl(pts[-1]).inv()).as_matrix(),np.exp(np.interp(pts,nt,np.log(f)))

def static_lines():
    im=cv2.imread(str(ROOT/'inspection/frame-1245.png'),0).astype(float)
    sm=gaussian_filter1d(im,1.,axis=0)
    fits=[];traces=[]
    for y0,m in [(217.65,.06085),(298.6,.05931),(418.39,.05756),(500.61,.05589)]:
        xx=np.arange(80,1501,3);xx=xx[(xx<520)|(xx>690)];yy=[]
        for x in xx:
            mid=int(round(y0+m*(x-600)));lo,hi=mid-9,mid+10
            yy.append(lo+np.argmin(sm[lo:hi,x]))
        yy=np.array(yy);good=np.ones(len(xx),bool)
        for _ in range(4):
            p=np.polyfit(xx[good]-600,yy[good],1);e=yy-np.polyval(p,xx-600);good=abs(e)<5
        fits.append([float(p[0]),float(p[1]),float(np.sqrt(np.mean(e[good]**2)))]);traces.append({'x':xx.tolist(),'y':yy.tolist(),'used':good.tolist()})
    (ROOT/'results/replay_cable_traces.json').write_text(json.dumps({'frame':1245,'ball_corridor_excluded_x':[520,690],'line_order':'top to bottom','slope_y_at_x600_rms':fits,'traces':traces,'likelihood_sigma_px':3,'sigma_is_assumption':True},indent=2)+'\n')
    return np.array(fits)

def main(a):
    old=DATA/'uncertainty_model';d=dict(np.load(old/'inputs.npz'))
    c=ROOT/'results'/a.camera;out=ROOT/'results'/a.output;out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((c/'refinement_summary.json').read_text());x=np.load(c/'joint_parameters.npy');J=load_npz(c/'jacobian.npz');H=(J.T@J).toarray();cov=np.linalg.inv(H);e=np.linalg.eigvalsh(H)
    if e[0]<=0:raise ValueError('Non-identifiable calibration Hessian')
    rng=np.random.default_rng(202610171);L=np.linalg.cholesky((cov+cov.T)/2);draw=[];rejected=0
    while len(draw)<a.draws:
        xx=x+L@rng.normal(size=len(x));pp=xx[-3:-1]
        if not (-.15<xx[-1]<.15 and 240<pp[0]<720 and 135<pp[1]<405):rejected+=1;continue
        draw.append(xx)
    ns=summary['nodes'];ids=[ns.index(str(f)) for f in d['frames1']];me=summary['motion_end'];RR=[];CC=[];FF=[];PP=[];KK=[]
    for xx in draw:
        m=np.vstack([np.r_[np.zeros(3),xx[6]-np.log(2)],xx[7:me].reshape(-1,4)])
        RR.append([cv2.Rodrigues(m[i,:3])[0]@cv2.Rodrigues(xx[:3])[0] for i in ids]);CC.append(xx[3:6]*.3048);FF.append(np.exp(m[ids,3])*2);PP.append(xx[-3:-1]*2);KK.append(xx[-1])
    d.update(R1=np.array(RR),C1=np.array(CC),focal1=np.array(FF),pp1=np.array(PP),k1=np.array(KK),camera_weights=np.ones(a.draws)/a.draws)
    lg=np.linspace(np.log(1500),np.log(30000),181);rg=[];fg=[]
    for l in lg:
        r,f=chain(d['reg_a'],d['reg_b'],d['reg_pts'],d['pts2'],np.exp(l));rg.append(r);fg.append(f)
    d.update(logf2_grid=lg,R2_rel=np.array(rg),focal2=np.array(fg));np.savez_compressed(out/'inputs.npz',**d)
    # Linearized anchor uncertainty, conditioned on the final zoom which the
    # static four-cable image also constrains. Existing ball clicks are unchanged.
    f0=11146.425776;r0,fbase=chain(d['reg_a'],d['reg_b'],d['reg_pts'],d['pts2'],f0)
    q=np.c_[(d['xy2']-[960,540])/fbase[:,None],np.ones(len(fbase))];qref=np.einsum('nji,nj->ni',r0,q)
    rng=np.random.default_rng(849830);err=[];zoom=[]
    for _ in range(300):
        rr,ff=chain(d['reg_a']+rng.normal(0,4,d['reg_a'].shape),d['reg_b']+rng.normal(0,4,d['reg_b'].shape),d['reg_pts'],d['pts2'],f0)
        qq=np.einsum('nij,nj->ni',rr,qref);pp=qq[:,:2]/qq[:,2,None]*ff[:,None]+[960,540]
        err.append((pp-d['xy2']).ravel());zoom.append(np.log(ff[-1]/fbase[-1]))
    joint=np.cov(np.c_[err,zoom],rowvar=False);cond=joint[:-1,:-1]-np.outer(joint[:-1,-1],joint[-1,:-1])/joint[-1,-1];cond=(cond+cond.T)/2
    np.savez_compressed(out/'manual_motion_covariance.npz',covariance=cond,unconditioned=joint[:-1,:-1],zoom_covariance=joint[:-1,-1],zoom_variance=joint[-1,-1])
    shutil.copy2(old/'distance_density.npz',out/'distance_density.npz')
    lines=static_lines();np.savez_compressed(out/'structural_inputs.npz',strands_ft=strands(a.offset),line_slope_y600=lines[:,:2],line_sigma_px=3.,profile_offset_ft=a.offset,ball_radius_ft=.0366/.3048,cable_radius_ft=2/12)
    info={'camera_directory':a.camera,'calibration_draws':a.draws,'rejected_out_of_support_draws':rejected,'covariance':'Laplace inverse J^T J at static joint fit, conditional on residual scales and geometry','hessian_extreme_eigenvalues':[float(e[0]),float(e[-1])],'calibration_draw_seed':202610171,'geometry_profile_offset_ft':a.offset,'motion_covariance':{'anchor_sigma_px':4.,'draws':300,'seed':849830,'focal959_linearization':f0,'conditioned_on_final_log_zoom':True,'maximum_coordinate_sd_px':float(np.sqrt(np.diag(cond)).max())},'protected_observations_unchanged':all(np.array_equal(d[k],np.load(old/'inputs.npz')[k]) for k in ['frames1','frames2','xy1','xy2','pts1','pts2','reg_a','reg_b','reg_pts']),'focal959_support':[1500,30000],'focal_support_reason':'measured four-strand spacing reaches the old upper limit; expanded before inference','recorded_event_distance_used':False}
    (out/'input_review.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--camera',default='camera_primary');p.add_argument('--output',default='inference_primary');p.add_argument('--offset',type=float,default=0.);p.add_argument('--draws',type=int,default=48);main(p.parse_args())
