"""Diagnostic optical flow on static roof pixels; not a metric camera solution."""
from pathlib import Path
import argparse,json,csv,hashlib
import cv2,numpy as np

def warp(H,p):return cv2.perspectiveTransform(p.astype(np.float64).reshape(-1,1,2),H).reshape(-1,2)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--video',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--start',type=int,default=960);ap.add_argument('--end',type=int,default=1245);ap.add_argument('--step',type=int,default=4);ap.add_argument('--preprocess',choices=['clahe','raw'],default='clahe');a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True)
 cv2.setNumThreads(2);cv2.setRNGSeed(2026);ns=sorted(set(range(a.start,a.end+1,a.step))|{a.end});want=set(ns);cap=cv2.VideoCapture(str(a.video));gs={};clahe=cv2.createCLAHE(clipLimit=4,tileGridSize=(8,8))
 for n in range(a.end+1):
  ok,f=cap.read()
  if not ok:raise RuntimeError(n)
  if n in want:
   g=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(960,540));g=clahe.apply(g) if a.preprocess=='clahe' else g;gs[n]=cv2.GaussianBlur(g,(5,5),0)
 cap.release();mask=np.full((540,960),255,np.uint8);mask[:12]=0;mask[-12:]=0;mask[:,:12]=0;mask[:,-12:]=0;mask[:105,760:]=0
 # Conservative full-height corridor covers all pre-impact second-view ball clicks.
 # It is an exclusion mask only; no ball observations enter these homographies.
 mask[:,260:540]=0
 lk=dict(winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01))
 rows=[];edges={};points={}
 for i,n in enumerate(ns[:-1]):
  p=cv2.goodFeaturesToTrack(gs[n],maxCorners=1000,qualityLevel=.01,minDistance=12,mask=mask,blockSize=9)
  for m in ns[i+1:i+3]:
   r={'from_frame':n,'to_frame':m,'initial_points':0 if p is None else len(p),'retained_points':0,'accepted':False};rows.append(r)
   if p is None:continue
   q,s1,e1=cv2.calcOpticalFlowPyrLK(gs[n],gs[m],p,None,**lk);back,s2,e2=cv2.calcOpticalFlowPyrLK(gs[m],gs[n],q,None,**lk)
   u=p.reshape(-1,2);v=q.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-u,axis=1);xy=np.rint(v).astype(int);inside=(xy[:,0]>=0)&(xy[:,0]<960)&(xy[:,1]>=0)&(xy[:,1]<540);valid=np.zeros(len(u),bool);valid[inside]=mask[xy[inside,1],xy[inside,0]]>0
   good=(s1.ravel()>0)&(s2.ravel()>0)&(fb<=1)&valid&(e1.ravel()<=25);u=u[good];v=v[good];r.update(retained_points=len(u),retained_fraction=len(u)/len(p))
   if len(u)<40:continue
   order=np.random.default_rng(n*10000+m).permutation(len(u));test=order[::5];train=np.setdiff1d(order,test);H,ins=cv2.findHomography(u[train],v[train],cv2.RANSAC,2,maxIters=5000,confidence=.999)
   if H is None:continue
   ins=ins.ravel().astype(bool);nin=int(ins.sum());err=np.linalg.norm(warp(H,u)-v,axis=1);hull=min(cv2.contourArea(cv2.convexHull(u[train][ins])),cv2.contourArea(cv2.convexHull(v[train][ins])))/(960*540) if nin>=3 else 0
   r.update(train_inliers=nin,train_fraction=nin/len(train),holdout_median_px=float(np.median(err[test])),holdout_p90_px=float(np.quantile(err[test],.9)),inlier_hull_fraction=hull)
   r['accepted']=bool(nin>=30 and nin/len(train)>=.65 and np.median(err[test])<=2 and np.quantile(err[test],.9)<=5 and hull>=.03 and len(u)/len(p)>=.3)
   if r['accepted']:edges[(n,m)]=H/H[2,2];points[f'{n}_{m}_from']=u;points[f'{n}_{m}_to']=v
 with (a.output/'edges.csv').open('w',newline='') as f:
  fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 components=[]
 for n in ns:
  sets=[c for c in components if any((j,n) in edges for j in c)]
  c={n}.union(*sets)
  for old in sets:components.remove(old)
  components.append(c)
 reachable={a.start:np.eye(3)};parents={}
 for n in ns[1:]:
  prev=[j for j in reachable if (j,n) in edges]
  if prev:j=max(prev);h=edges[(j,n)]@reachable[j];reachable[n]=h/h[2,2];parents[n]=j
 last=max(reachable);route=[last]
 while route[-1]!=a.start:route.append(parents[route[-1]])
 route.reverse();grid=np.array([[150,150],[650,150],[850,150],[150,400],[650,400],[850,400]],float);cycles=[]
 for n,m,k in zip(ns,ns[1:],ns[2:]):
  if all(e in edges for e in [(n,m),(m,k),(n,k)]):
   err=np.linalg.norm(warp(edges[(m,k)]@edges[(n,m)],grid)-warp(edges[(n,k)],grid),axis=1);cycles.append({'frames':[n,m,k],'median_px':float(np.median(err)),'max_px':float(err.max())})
 result={'status':'optical_flow_diagnostic_not_camera_calibration','video_sha256':hashlib.sha256(a.video.read_bytes()).hexdigest(),'frame_range':[a.start,a.end],'analysis_image_size':[960,540],'ball_exclusion_corridor_x':[260,540],'preprocess':a.preprocess,'method':'Optional CLAHE 4/8x8, Gaussian 5x5, Shi-Tomasi corners, LK 31x31 four pyramid levels, forward/backward <=1px, LK error <=25','gates':{'train_inliers_min':30,'train_fraction_min':.65,'holdout_median_px_max':2,'holdout_p90_px_max':5,'hull_fraction_min':.03,'retained_fraction_min':.3},'tested_edges':len(rows),'accepted_edges':sum(r['accepted'] for r in rows),'components':[{'start':min(c),'end':max(c),'frames':sorted(c)} for c in components],'complete_route_found':last==a.end,'last_reachable_frame':last,'route_frames':route,'H_start_to_last':reachable[last].tolist(),'cycles':cycles,'limitations':['No connection across the initial field-to-roof pan is supplied.','A locally consistent image warp is not metric or independently validated.','Local cycle checks can miss shared drift and repeated-structure errors.','Contrast enhancement amplifies compression artifacts.','Optical-flow forward/backward selection is not independent evidence of true feature identity.','Physical timing is unchanged.']}
 (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(a.output/'accepted_homographies.npz',**{f'{n}_{m}':H for (n,m),H in edges.items()});np.savez_compressed(a.output/'matched_points.npz',**points);print(json.dumps({k:v for k,v in result.items() if k not in ['components','cycles','route_frames']},indent=2),flush=True)
if __name__=='__main__':main()
