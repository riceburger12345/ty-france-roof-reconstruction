from pathlib import Path
import json,csv,hashlib,zipfile,shutil
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import cv2
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--legacy-root',type=Path);args=ap.parse_args();R=args.project_root;P=args.legacy_root or R; O=R/'data/reconstruction/uncertainty_model'; O.mkdir(parents=True,exist_ok=True)
def rows(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest={str(p.relative_to(R)):sha(p) for p in R.rglob('*') if p.is_file() and 'uncertainty_model' not in str(p) and '__pycache__' not in str(p)}
# Original evidence is read only; existing fits and annotations are never replaced.
D=R/'data/reconstruction'; obs=rows(D/'first_view_ball.csv');obs=[r for r in obs if r['status']=='clicked']; f1=np.array([int(r['frame_index']) for r in obs]);xy1=np.array([[float(r['x_px']),float(r['y_px'])] for r in obs]);
fts={int(r['frame_index']):float(r['pts_s']) for r in rows(D/'video_frames.csv')}
models=[('nominal',D/'conditional_camera.json',D/'background_tracking/rotation-zoom/conditional_rotation_zoom.csv',.35),('f2000',D/'flight_camera_sensitivity/focal_2000/camera/conditional_camera.json',D/'flight_camera_sensitivity/focal_2000/motion/conditional_rotation_zoom.csv',.1),('f3000',D/'flight_camera_sensitivity/focal_3000/camera/conditional_camera.json',D/'flight_camera_sensitivity/focal_3000/motion/conditional_rotation_zoom.csv',.15),('joint1',D/'extra_links_refinement/edge_weight_1/conditional_camera.json',D/'extra_links_refinement/edge_weight_1/conditional_rotation_zoom.csv',.15),('joint10',D/'extra_links_refinement/edge_weight_10/conditional_camera.json',D/'extra_links_refinement/edge_weight_10/conditional_rotation_zoom.csv',.05),('radial1',D/'lens_model_sensitivity/principal_radial/edge_weight_1/lens_diagnostic_camera.json',D/'lens_model_sensitivity/principal_radial/edge_weight_1/conditional_rotation_zoom.csv',.15),('principal1',D/'lens_model_sensitivity/principal/edge_weight_1/lens_diagnostic_camera.json',D/'lens_model_sensitivity/principal/edge_weight_1/conditional_rotation_zoom.csv',.05)]
r1=[];c1=[];fp1=[];pp1=[];k1=[]
meta=[]
for name,cp,mp,w in models:
 cam=json.loads(cp.read_text()); p=np.array(cam['camera_params']);mot={int(r['frame_index']):r for r in rows(mp)}
 r1.append([Rotation.from_rotvec([float(mot[f]['relative_rvec_'+a]) for a in 'xyz']).as_matrix()@Rotation.from_rotvec(p[:3]).as_matrix() for f in f1]);c1.append(p[3:6]*.3048);fp1.append([float(mot[f]['focal_px_original']) for f in f1]);pp1.append(np.array(cam.get('principal_point_analysis',[480,270]))*2);k1.append(cam.get('radial_k1',0));meta.append(dict(name=name,weight=w,camera=str(cp.relative_to(R)),motion=str(mp.relative_to(R)),camera_sha256=sha(cp),motion_sha256=sha(mp)))
b2=rows(P/'data/reconstruction/preimpact_candidates.csv'); b2=[r for r in b2 if int(r['frame_index'])>=959];f2=np.array([int(r['frame_index']) for r in b2]);xy2=np.array([[float(r['x_px']),float(r['y_px'])] for r in b2]);t2=np.array([fts[int(f)] for f in f2]);
# Respect saved exposure groups. No re-clicking or averaging of different exposures.
assert len(set(r['candidate_exposure_group'] for r in b2))==len(b2)
# Map historical OpenCV timestamp seeks to the sequential frame table; no mutation of original clicks.
cap=cv2.VideoCapture(str(P/'32193.mp4')); frame_map={}
reg=rows(P/'data/processed/camera_registration.csv');reg=[r for r in reg if r['status']=='clicked'];reg += [r for r in rows(P/'data/processed/camera_collision.csv') if float(r['t0_s'])>=20.7 and float(r['t1_s'])<=20.9]
# Use long registration through20.5, then short intervals for the final pre-impact portion.
reg=[r for r in reg if float(r['t0_s'])<20.5]+[r for r in rows(P/'data/processed/camera_collision.csv') if 20.5<=float(r['t0_s'])<20.9]
for r in reg:
 for k in ['t0_s','t1_s']:
  t=float(r[k]);cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); n=int(cap.get(cv2.CAP_PROP_POS_FRAMES));ok,im=cap.read();assert ok;frame_map[t]={'frame':n,'pts':fts[n]}
cap.release()
node_t=np.array([frame_map[float(reg[0]['t0_s'])]['pts']]+[frame_map[float(r['t1_s'])]['pts'] for r in reg])
pa=np.array([[[float(r['a_x0']),float(r['a_y0'])],[float(r['b_x0']),float(r['b_y0'])]] for r in reg]);pb=np.array([[[float(r['a_x1']),float(r['a_y1'])],[float(r['b_x1']),float(r['b_y1'])]] for r in reg]);
def unit_rays(p,f):
 q=np.c_[(p-[960,540])/f,np.ones(2)];return q/np.linalg.norm(q,axis=1)[:,None]
def step(p,q,f):
 a=unit_rays(p,f);c=float(a[0]@a[1]);a2=q[0]-[960,540];b2=q[1]-[960,540];dot=a2@b2; aa=a2@a2;bb=b2@b2
 coef=[1-c*c,2*dot-c*c*(aa+bb),dot*dot-c*c*aa*bb];roots=np.roots(coef);valid=[float(x.real) for x in roots if abs(x.imag)<1e-6 and x.real>0];
 if not valid:raise ValueError('No physical focal root')
 fs=np.sqrt(max(valid)); b=unit_rays(q,fs)
 rot,err=Rotation.align_vectors(b,a);return rot,fs,err
lf=np.linspace(np.log(1500),np.log(12000),101);rg=[];fg=[];fiterr=[]
for logf in lf:
 rot=[Rotation.identity()];foc=[np.exp(logf)];err=[]
 for p,q in zip(pa,pb):
  rr,ff,ee=step(p,q,foc[-1]);rot.append(rr*rot[-1]);foc.append(ff);err.append(ee)
 interp=Slerp(node_t,Rotation.concatenate(rot));rx=interp(t2);ref=interp(t2[-1]);relative=rx*ref.inv();rg.append(relative.as_matrix());fg.append(np.exp(np.interp(t2,node_t,np.log(foc))));fiterr.append(max(err))
# The absolute second-camera pose remains free at frame1245, with the official JBT position only a broad prior centre.
np.savez_compressed(O/'inputs.npz',frames1=f1,xy1=xy1,pts1=np.array([fts[int(f)] for f in f1]),R1=np.array(r1),C1=np.array(c1),focal1=np.array(fp1),pp1=np.array(pp1),k1=np.array(k1),camera_weights=np.array([m[3] for m in models]),frames2=f2,xy2=xy2,pts2=t2,logf2_grid=lf,R2_rel=np.array(rg),focal2=np.array(fg),reg_a=pa,reg_b=pb,reg_pts=node_t)
source_files=[D/'first_view_ball.csv',D/'timing_marks.json',D/'camera_landmarks.json',D/'audit.json',D/'video_frames.csv',P/'data/reconstruction/preimpact_candidates.csv',P/'data/processed/camera_registration.csv',P/'data/processed/camera_collision.csv',P/'data/processed/statcast_distance_prior.csv']
meta_out={'camera_models':meta,'second_observations':len(b2),'second_excluded_before_frame959':7,'second_exposure_groups':[int(r['candidate_exposure_group']) for r in b2],'historical_registration_seek_map':frame_map,'registration_max_angular_fit_error':max(fiterr),'source_hashes':{str(p):sha(p) for p in source_files},'second_camera_xy_prior_centre_ft':[250.50901818,240.92904958],'note':'2-point rotation+zoom chain is conditional on focal length, principal point, correct feature identities and a fixed centre; it is not an independent absolute calibration. Correlated discrepancy is included in inference.'}
(O/'inputs.json').write_text(json.dumps(meta_out,indent=2)+'\n')
# Copy evidence needed for reproduction into new names, preserving original bytes.
for p in source_files[5:]:shutil.copy2(p,O/p.name)
for p in [P/'data/processed/statcast_comparable_summary.csv',P/'src/reconstruction/physics.py']:
 shutil.copy2(p,O/p.name)
print('prepared',len(f1),'first observations',len(f2),'second candidate exposures;',len(models),'camera hypotheses')
print('second focal range at impact',np.array(fg)[:,-1].min(),np.array(fg)[:,-1].max(),'rotation grid',np.array(rg).shape)

shutil.copy2(P/'src/reconstruction/wall.py',O/'wall_reference.py')
