from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation,Slerp
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from camera_uncertainty_model import Model,look_rotation,integrate,warp,interp_state
root=Path(__file__).resolve().parents[1]/'data/reconstruction/uncertainty_model';m=Model(root);d=m.data;sam=np.load(root/'runs/pilot_731.npz');x=sam['samples'][np.argmax(sam['values'][:,:2].sum(axis=1))];f0=np.exp(x[21]);pts=d['pts2'];pa=d['reg_a'];pb=d['reg_b'];nt=d['reg_pts'];rng=np.random.default_rng(849830)
y,_,_=integrate(x);T=x[11];b2=14.300589+x[27]*(14.317467-14.300589);e2=20.798544+x[28]*(20.815367-20.798544);xyz=np.array([interp_state(y,T*warp((t-b2)/(e2-b2),x[15:18]))[:3] for t in pts]);q=(xyz-x[18:21]*.3048)@look_rotation(*x[22:25]).T

def unit(p,f):
 a=np.c_[(p-[960,540])/f,np.ones(2)];return a/np.linalg.norm(a,axis=1)[:,None]
def chain(a,b):
 r=[Rotation.identity()];f=[f0]
 for p,q in zip(a,b):
  uu=unit(p,f[-1]);co=uu[0]@uu[1];aa=q[0]-[960,540];bb=q[1]-[960,540];dot=aa@bb
  roots=np.roots([1-co*co,2*dot-co*co*(aa@aa+bb@bb),dot*dot-co*co*(aa@aa)*(bb@bb)]);w=max(float(z.real) for z in roots if abs(z.imag)<1e-6 and z.real>0);f.append(np.sqrt(w));rr,_=Rotation.align_vectors(unit(q,f[-1]),uu);r.append(rr*r[-1])
 sl=Slerp(nt,Rotation.concatenate(r));rel=(sl(pts)*sl(pts[-1]).inv()).as_matrix();ff=np.exp(np.interp(pts,nt,np.log(f)));return rel,ff
R0,F0=chain(pa,pb);Q0=np.einsum('nij,nj->ni',R0,q);p0=Q0[:,:2]/Q0[:,2,None]*F0[:,None]+[960,540];res=[]
for k in range(300):
 r,f=chain(pa+rng.normal(0,4,pa.shape),pb+rng.normal(0,4,pb.shape));qq=np.einsum('nij,nj->ni',r,q);pp=qq[:,:2]/qq[:,2,None]*f[:,None]+[960,540];res.append(pp-p0)
r=np.array(res);summary={'seed':849830,'draws':300,'assumed_anchor_click_sigma_native_px':4,'focal_at_frame959':f0,'purpose':'Scale check only, conditional on pilot trajectory/pose/focal. Does not establish feature correctness or calibrate all uncertainty.','per_frame_xy_sd_px':np.std(r,axis=0).tolist(),'per_coordinate_sd_range_px':[float(np.std(r,axis=0).min()),float(np.std(r,axis=0).max())]};(root/'manual_motion_error_check.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='per_frame_xy_sd_px'}))
np.savez_compressed(root/'manual_motion_covariance.npz',covariance=np.cov(r.reshape(300,-1),rowvar=False),mean=np.mean(r,axis=0))
