"""First-frame conditional camera fit and sensitivity checks, not validated calibration."""
import json, numpy as np, cv2
from scipy.optimize import least_squares
from pathlib import Path
import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Conditional camera diagnostic; does not validate a flight camera.')
parser.add_argument('--landmarks',type=Path,default=ROOT/'data/reconstruction/camera_landmarks.json')
parser.add_argument('--output',type=Path,default=ROOT/'data/reconstruction')
parser.add_argument('--fixed-focal',type=float,default=None,help='Optional first-frame focal-length sensitivity scenario, in original pixels')
args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
annotation=json.loads(args.landmarks.read_text())
if (annotation['image_width'],annotation['image_height'],annotation['frame_index']) != (1920,1080,0):
    raise SystemExit('This diagnostic is configured for the annotated 1920x1080 frame 0.')
m=annotation['landmarks']
points=np.array([m[k]['pixel_xy'] for k in ['first_base_center','second_base_center']],float)
line_points=[np.array([m[f'{s}_foul_line_{v}']['pixel_xy'] for v in ['near','far']],float) for s in ['first','third']]
bases=np.array([[88.5/np.sqrt(2),90/np.sqrt(2),1/3],[0,180/np.sqrt(2),1/3]])
axes=np.array([[0,0,0],[90/np.sqrt(2),90/np.sqrt(2),0],[-90/np.sqrt(2),90/np.sqrt(2),0]])
def init(C):
 forward=np.array([0,70,0])-C;forward/=np.linalg.norm(forward)
 right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
 down=np.cross(forward,right);R=np.array([right,down,forward]);return cv2.Rodrigues(R)[0].ravel()
def project(p,xyz,center,fixed_f=None):
 R=cv2.Rodrigues(p[:3])[0];q=(xyz-p[3:6])@R.T;f=np.exp(p[6]) if fixed_f is None else fixed_f
 return q[:,:2]/q[:,2,None]*f+center,q[:,2]
def residual(p,center,fixed_f=None):
 pred,z=project(p,bases,center,fixed_f);a,za=project(p,axes,center,fixed_f)
 r=list((pred-points).ravel())
 for i in range(2):
  line=np.cross(np.r_[a[0],1],np.r_[a[i+1],1]);line/=np.linalg.norm(line[:2]);r.extend(np.c_[line_points[i],np.ones(2)]@line)
 return np.r_[r,np.minimum(np.r_[z,za]-1,0)*100]
def fit(center=(960,540),fixed_f=None,start=None):
 candidates=[]
 for C in [np.array([20.,-120,40]),np.array([-30.,-250,70])]:
  p=np.r_[init(C),C,np.log(1800)] if start is None else start.copy()
  if fixed_f is not None:p=p[:6]
  lower=np.r_[[-np.inf]*3,[-500,-1500,2],np.log(250)]
  upper=np.r_[[np.inf]*3,[500,-1,400],np.log(15000)]
  if fixed_f is not None:lower,upper=lower[:6],upper[:6]
  sol=least_squares(residual,p,args=(np.array(center),fixed_f),bounds=(lower,upper),x_scale='jac',max_nfev=1500,ftol=1e-11,xtol=1e-11,gtol=1e-10)
  candidates.append(sol)
 sol=min(candidates,key=lambda x:np.sum(x.fun*x.fun))
 return sol
if __name__=='__main__':
 fit0=fit(fixed_f=args.fixed_focal);p=fit0.x
 if args.fixed_focal is not None:p=np.r_[p,np.log(args.fixed_focal)]
 print('best',p,'f',np.exp(p[6]),'rms',np.sqrt(np.mean(fit0.fun[:8]**2)),'residual',fit0.fun[:8])
 records=[]
 for f in [700,1000,1500,2000,3000,4000,6000,8000,12000]:
  s=fit(fixed_f=f,start=p);rms=float(np.sqrt(np.mean(s.fun[:8]**2)));C=s.x[3:6];row={'focal_px':f,'rms_scalar_residual_px':rms,'camera_x_ft':C[0],'camera_y_ft':C[1],'camera_z_ft':C[2]};records.append(row);print(row)
 import csv
 with open(args.output/'focal_sensitivity.csv','w',newline='') as out:
  w=csv.DictWriter(out,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 result={'status':'conditional_diagnostic_not_validated_camera','camera_params':p.tolist(),'focal_px':float(np.exp(p[6])),'rms_scalar_residual_px':float(np.sqrt(np.mean(fit0.fun[:8]**2))),'residual_components_px':fit0.fun[:8].tolist(),'parameter_order':['rvec_x','rvec_y','rvec_z','camera_x_ft','camera_y_ft','camera_z_ft','log_focal_px'],'assumptions':['principal point=(960,540)','square pixels, zero skew, zero lens distortion','regulation diamond and 18-inch bags','bag top centers at 4 inches height (assumed)','level ground','equal weighting of point-coordinate and line-distance residuals','camera behind home plate and above ground; broad numerical bounds'],'focal_sensitivity':records}
 result['landmark_video_sha256']=annotation['video_sha256']
 result['fixed_focal_scenario_px']=args.fixed_focal
 if args.fixed_focal is not None:result['assumptions'].append(f'Initial focal length fixed at {args.fixed_focal:g} pixels for sensitivity only')
 result['frame_index']=0
 result['world_coordinate_convention']='feet; origin rear tip of home plate; x toward first-base side, y toward center field, z upward'
 result['field_geometry_source']='https://mktg.mlbstatic.com/mlb/official-information/2026-official-baseball-rules.pdf'
 principal_rows=[]
 for cx in [864,960,1056]:
  for cy in [486,540,594]:
   sol=fit(center=(cx,cy),start=p);v=sol.x
   principal_rows.append({'principal_x_px':cx,'principal_y_px':cy,'focal_px':float(np.exp(v[6])),'camera_height_ft':float(v[5]),'camera_behind_home_ft':float(-v[4]),'rms_scalar_residual_px':float(np.sqrt(np.mean(sol.fun[:8]**2)))})
 result['principal_point_sensitivity']=principal_rows
 result['sensitivity_interpretation']='Chosen diagnostic scenarios, not calibrated uncertainty bounds or a posterior.'
 a=np.cross(np.r_[line_points[0][0],1],np.r_[line_points[0][1],1]);b=np.cross(np.r_[line_points[1][0],1],np.r_[line_points[1][1],1]);home=np.cross(a,b);home/=home[2]
 result['inferred_home_from_line_intersection_px']=home[:2].tolist()
 with open(args.output/'principal_point_sensitivity.csv','w',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=list(principal_rows[0]));w.writeheader();w.writerows(principal_rows)
 (args.output/'conditional_camera.json').write_text(json.dumps(result,indent=2)+'\n')
