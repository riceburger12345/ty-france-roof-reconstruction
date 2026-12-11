"""Conditional fixed-center rotation/zoom model, using background matches only.

This is a diagnostic, not validated 3-D calibration. The initial focal length and
principal point are assumptions supplied by the first-frame conditional fit.
"""
from pathlib import Path
import argparse,json,csv
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--tracking',type=Path,required=True);p.add_argument('--initial-camera',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--max-evaluations',type=int,default=100)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
summary=json.loads((a.tracking/'tracking_summary.json').read_text())
if not summary['fixed_stride_paths']['1']['complete']:raise SystemExit('Refusing to bridge an incomplete tracking path.')
initial=json.loads(a.initial_camera.read_text())
if initial.get('landmark_video_sha256')!=summary['video_sha256'] or summary['frame_range'][0]!=0:
 raise SystemExit('Initial camera and tracking must describe the same video, starting at frame 0.')
f0=initial['focal_px']/summary['analysis_to_original_pixel_scale']
frames=summary['fixed_stride_paths']['1']['frames'];index={v:k for k,v in enumerate(frames)}
hs=np.load(a.tracking/'accepted_homographies.npz');matches=np.load(a.tracking/'matched_points.npz');center=np.array([480.,270.])
def K(f):return np.array([[f,0,480],[0,f,270],[0,0,1.]])
def warp(H,x):return cv2.perspectiveTransform(x.reshape(-1,1,2).astype(float),H).reshape(-1,2)
H=np.eye(3);params=[np.r_[np.zeros(3),np.log(f0)]]
for x,y in zip(frames,frames[1:]):
 H=hs[f'{x}_{y}']@H;H/=H[2,2]
 B=np.array([[1,0,-480],[0,1,-270],[0,0,1.]])@H@K(f0)
 f=np.sqrt((B[0]@B[0]+B[1]@B[1])/(2*(B[2]@B[2])))
 C=np.diag([1/f,1/f,1])@B
 if np.linalg.det(C)<0:C=-C
 u,s,vt=np.linalg.svd(C);R=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
 params.append(np.r_[cv2.Rodrigues(R)[0].ravel(),np.log(f)])
params=np.array(params)
train_edges=[];test_edges=[]
for key in hs.files:
 x,y=map(int,key.split('_'));u=matches[key+'_from'];v=matches[key+'_to']
 order=np.random.default_rng(x*10000+y).permutation(len(u));test=order[::5];train=np.setdiff1d(order,test)
 error=np.linalg.norm(warp(hs[key],u)-v,axis=1);train=train[error[train]<2]
 if len(train)>60:train=train[np.linspace(0,len(train)-1,60,dtype=int)]
 train_edges.append((index[x],index[y],u[train],v[train]));test_edges.append((index[x],index[y],u[test],v[test]))
N=sum(len(e[2])*2 for e in train_edges);sparsity=lil_matrix((N,(len(frames)-1)*4),dtype=int);row=0
for i,j,u,v in train_edges:
 for k in [i,j]:
  if k:sparsity[row:row+len(u)*2,(k-1)*4:k*4]=1
 row+=len(u)*2

def predict(parameters,edges):
 pp=np.vstack([params[0],parameters.reshape(-1,4)]);rs=[cv2.Rodrigues(v[:3])[0] for v in pp];fs=np.exp(pp[:,3]);out=[]
 for i,j,u,v in edges:
  rays=np.c_[(u-center)/fs[i],np.ones(len(u))];rot=rs[j]@rs[i].T;q=rays@rot.T
  pred=q[:,:2]/q[:,2,None]*fs[j]+center;out.append(pred-v)
 return out

def residual(x):return np.concatenate([r.ravel() for r in predict(x,train_edges)])
print('Joint fit:',len(frames),'frames,',N//2,'training matches',flush=True)
x0=params[1:].ravel();before=float(np.median(np.concatenate([np.linalg.norm(r,axis=1) for r in predict(x0,test_edges)])))
sol=least_squares(residual,x0,jac_sparsity=sparsity.tocsr(),loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=a.max_evaluations,ftol=1e-7,xtol=1e-7,gtol=1e-7)
pp=np.vstack([params[0],sol.x.reshape(-1,4)]);errors=np.concatenate([np.linalg.norm(r,axis=1) for r in predict(sol.x,test_edges)])
rows=[]
for frame,v in zip(frames,pp):
 rows.append({'frame_index':frame,'relative_rvec_x':v[0],'relative_rvec_y':v[1],'relative_rvec_z':v[2],'focal_px_original':np.exp(v[3])*summary['analysis_to_original_pixel_scale']})
with open(a.output/'conditional_rotation_zoom.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result={'status':'conditional_fixed_center_model_not_validated_calibration','optimizer_success':bool(sol.success),'optimizer_message':str(sol.message),'evaluations':int(sol.nfev),'initial_focal_px_original':initial['focal_px'],'principal_point_original':[960,540],'frame_range':[frames[0],frames[-1]],'training_matches':N//2,'heldout_matches':len(errors),'heldout_initial_median_error_px_analysis':before,'heldout_final_median_error_px_analysis':float(np.median(errors)),'heldout_final_p90_error_px_analysis':float(np.quantile(errors,.9)),'heldout_final_p99_error_px_analysis':float(np.quantile(errors,.99)),'analysis_to_original_pixel_scale':summary['analysis_to_original_pixel_scale'],'final_focal_px_original':rows[-1]['focal_px_original'],'assumptions':['Camera center fixed through the shot','Principal point fixed at image center; square pixels; no lens distortion','Initial focal length from conditional first-frame fit','Framewise orientation and focal length fitted jointly; no time/velocity prior'],'limitations':['A low local prediction error does not validate absolute orientation or 3-D position.','Held-out matches participated in initial edge acceptance; this is a conditional within-clip diagnostic, not external validation.','The initial camera uncertainty and potential translation/parallax remain uncalibrated.','No physical replay clock, ball trajectory, or home-run probability is estimated.']}
(a.output/'rotation_zoom_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
