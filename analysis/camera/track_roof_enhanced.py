"""Contrast-enhanced roof tracking diagnostic; preserves the original tracking script.
Same match/error/hull acceptance gates; feature extraction is more sensitive.
Enhancement adds no geometric or physical timing information.
"""
from pathlib import Path
import argparse,csv,hashlib,json
import cv2,numpy as np


def warp(H,xy):
 return cv2.perspectiveTransform(np.asarray(xy,np.float64).reshape(-1,1,2),H).reshape(-1,2)

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--video',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--foreground-mask-end',type=int,default=60,help='Absolute frame index; foreground masking stops here')
 ap.add_argument('--start',type=int,default=0);ap.add_argument('--end',type=int,default=371);ap.add_argument('--step',type=int,default=4)
 args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 if args.step<=0 or args.start<0 or args.end<=args.start:raise ValueError('Invalid frame interval')
 cv2.setNumThreads(2);cv2.setRNGSeed(2026)
 indices=sorted(set(range(args.start,args.end+1,args.step))|{args.end});wanted=set(indices)
 cap=cv2.VideoCapture(str(args.video));original_width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));features={};sift=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.004);clahe=cv2.createCLAHE(clipLimit=4,tileGridSize=(8,8))
 for n in range(args.end+1):
  ok,f=cap.read()
  if not ok:raise ValueError('Video ended before requested frame')
  if n in wanted:
   g=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(960,540));mask=np.full(g.shape,255,np.uint8)
   mask[:8]=0;mask[-8:]=0;mask[:,:8]=0;mask[:,-8:]=0;mask[:105,760:]=0
   # Mask the foreground players while the initial field view remains stationary.
   if n<args.foreground_mask_end:mask[195:]=0
   g=clahe.apply(g);kp,des=sift.detectAndCompute(g,mask);features[n]=(np.array([x.pt for x in kp],np.float32),des)
 cap.release();print('Extracted',len(features),'feature frames',flush=True)
 bf=cv2.BFMatcher();edges={};rows=[];correspondences={}
 for k,a in enumerate(indices[:-1]):
  for b in indices[k+1:k+3]:
   pa,da=features[a];pb,db=features[b]
   row={'from_frame':a,'to_frame':b,'matches':0,'train_inliers':0,'train_inlier_fraction':0.,'train_median_error_px':None,'holdout_median_error_px':None,'holdout_p90_error_px':None,'inlier_hull_fraction':0.,'accepted':False}
   if da is None or db is None or len(da)<2 or len(db)<2:rows.append(row);continue
   ab=bf.knnMatch(da,db,k=2);ba=bf.knnMatch(db,da,k=2)
   reverse={x[0].queryIdx:x[0].trainIdx for x in ba if len(x)==2 and x[0].distance<.72*x[1].distance}
   matches=[x[0] for x in ab if len(x)==2 and x[0].distance<.72*x[1].distance and reverse.get(x[0].trainIdx)==x[0].queryIdx]
   row['matches']=len(matches)
   if len(matches)<20:rows.append(row);continue
   u=np.array([pa[x.queryIdx] for x in matches]);v=np.array([pb[x.trainIdx] for x in matches])
   order=np.random.default_rng(a*10000+b).permutation(len(u));test=order[::5];train=np.setdiff1d(order,test)
   if len(train)<4:rows.append(row);continue
   H,inliers=cv2.findHomography(u[train],v[train],cv2.RANSAC,2.,maxIters=5000,confidence=.999)
   if H is None or not np.isfinite(H).all():rows.append(row);continue
   inliers=inliers.ravel().astype(bool);nin=int(inliers.sum());error=np.linalg.norm(warp(H,u)-v,axis=1)
   hull=min(cv2.contourArea(cv2.convexHull(u[train][inliers])),cv2.contourArea(cv2.convexHull(v[train][inliers])))/(960*540) if nin>=3 else 0.
   row.update(train_inliers=nin,train_inlier_fraction=nin/len(train),train_median_error_px=float(np.median(error[train][inliers])),holdout_median_error_px=float(np.median(error[test])),holdout_p90_error_px=float(np.quantile(error[test],.9)),inlier_hull_fraction=float(hull))
   row['accepted']=bool(nin>=30 and nin/len(train)>=.65 and np.median(error[test])<=2 and np.quantile(error[test],.9)<=5 and hull>=.03)
   if row['accepted']:
    edges[(a,b)]=H/H[2,2];correspondences[f'{a}_{b}_from']=u;correspondences[f'{a}_{b}_to']=v
   rows.append(row)
 with open(args.output/'tracking_edges.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(args.output/'matched_points.npz',**correspondences)
 # Compose every-step and every-other-step paths separately; a failed edge breaks a path.
 paths={}
 for stride in [1,2]:
  nodes=indices[::stride]
  if nodes[-1]!=indices[-1]:nodes.append(indices[-1])
  Htotal=np.eye(3);accepted_nodes=[nodes[0]];failure=None
  for a,b in zip(nodes,nodes[1:]):
   if (a,b) not in edges:failure=[a,b];break
   Htotal=edges[(a,b)]@Htotal;Htotal/=Htotal[2,2];accepted_nodes.append(b)
  paths[str(stride)]={'frames':accepted_nodes,'first_failed_edge':failure,'complete':failure is None,'H_start_to_last':Htotal.tolist()}
 # Wider edges can bridge a single bad immediate edge, but failures are never filled by interpolation.
 reachable={args.start:np.eye(3)};parents={}
 for n in indices[1:]:
  candidates=[a for a in indices if a<n and a in reachable and (a,n) in edges]
  if candidates:
   a=max(candidates);H=edges[(a,n)]@reachable[a];reachable[n]=H/H[2,2];parents[n]=a
 last=max(reachable);route=[last]
 while route[-1]!=args.start:route.append(parents[route[-1]])
 route=route[::-1]
 cycles=[];grid=np.array([[200,150],[480,150],[760,150],[200,390],[480,390],[760,390]],float)
 for a,b,c in zip(indices,indices[1:],indices[2:]):
  if all(e in edges for e in [(a,b),(b,c),(a,c)]):
   errors=np.linalg.norm(warp(edges[(b,c)]@edges[(a,b)],grid)-warp(edges[(a,c)],grid),axis=1)
   cycles.append({'from_frame':a,'via_frame':b,'to_frame':c,'median_disagreement_px':float(np.median(errors)),'max_disagreement_px':float(errors.max())})
 with open(args.output/'local_cycle_checks.csv','w',newline='') as f:
  if cycles:
   w=csv.DictWriter(f,fieldnames=list(cycles[0]));w.writeheader();w.writerows(cycles)
 result={'status':'image_correspondence_diagnostic_not_camera_calibration','video_sha256':hashlib.sha256(args.video.read_bytes()).hexdigest(),'frame_range':[args.start,args.end],'foreground_mask_end':args.foreground_mask_end,'analysis_image_size':[960,540],'analysis_to_original_pixel_scale':original_width/960,'contrast_enhancement':{'method':'CLAHE','clip_limit':4,'tile_grid':[8,8],'sift_contrast_threshold':.004,'sift_features':5000},'feature_method':'SIFT, mutual ratio<0.72, held-out 20% matches, RANSAC homography','acceptance_thresholds':{'train_inliers_min':30,'train_inlier_fraction_min':.65,'holdout_median_px_max':2,'holdout_p90_px_max':5,'inlier_hull_fraction_min':.03},'tested_edges':len(rows),'accepted_edges':sum(r['accepted'] for r in rows),'complete_route_found':last==args.end,'last_reachable_frame':last,'route_frames':route,'H_start_to_last':reachable[last].tolist(),'fixed_stride_paths':paths,'local_cycle_median_disagreement_px':float(np.median([x['median_disagreement_px'] for x in cycles])) if cycles else None,'local_cycle_worst_disagreement_px':max((x['max_disagreement_px'] for x in cycles),default=None),'limitations':['Local homographies do not establish a fixed camera center, intrinsic calibration, or correct 3-D roof coordinates.','The initial camera fit is conditional; no metric camera has been propagated by this diagnostic.','Chaining can accumulate drift. Local consistency is not independent global validation.','Repeated roof trusses may create coherent but wrong matches.','Masks reduce overlay/foreground influence; stationary-scene membership is not guaranteed.','Physical replay speed is not inferred.']}
 if all(x['complete'] for x in paths.values()):
  # Compare endpoint mappings in the last frame using one mapping as reference.
  Ha=np.array(paths['1']['H_start_to_last']);Hb=np.array(paths['2']['H_start_to_last']);cycle=Hb@np.linalg.inv(Ha);err=np.linalg.norm(warp(cycle,grid)-grid,axis=1);result['endpoint_path_disagreement_px']={'median':float(np.median(err)),'max':float(err.max())}
 (args.output/'tracking_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
 np.savez_compressed(args.output/'accepted_homographies.npz',**{f'{a}_{b}':H for (a,b),H in edges.items()})

if __name__=='__main__':main()
