"""Screen static roof correspondence across candidate camera stations, not triangulation.
No ball observations, camera priors, or physical timing are fitted by this script.
"""
from pathlib import Path
import argparse,json,hashlib
import cv2,numpy as np

def extract(path, wanted):
 cap=cv2.VideoCapture(str(path));result={};sift=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.004);clahe=cv2.createCLAHE(clipLimit=4,tileGridSize=(8,8))
 for n in range(max(wanted)+1):
  ok,im=cap.read()
  if not ok:raise RuntimeError(f'Cannot decode frame {n}')
  if n not in wanted:continue
  im=cv2.resize(im,(960,540));g=clahe.apply(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));mask=np.full(g.shape,255,np.uint8)
  mask[:8]=0;mask[-8:]=0;mask[:,:8]=0;mask[:,-8:]=0;mask[:105,760:]=0
  # First-view lower stadium/scoreboards can move; retain only the roof.
  if n in [180,240,300,368]:mask[330:]=0
  if n in [7440,7680,7800]:mask[300:]=0
  kp,des=sift.detectAndCompute(g,mask);result[n]=(im,np.asarray([p.pt for p in kp],np.float32),des)
 cap.release();return result

def sampson(F,u,v):
 a=np.column_stack((u,np.ones(len(u))));b=np.column_stack((v,np.ones(len(v))));fa=a@F.T;fb=b@F
 return np.abs(np.sum(b*fa,axis=1))/np.sqrt(np.sum(fa[:,:2]**2,axis=1)+np.sum(fb[:,:2]**2,axis=1)+1e-20)

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--video',type=Path,required=True);ap.add_argument('--mlb',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True)
 expected={a.video:'b97ba6912471482807304bfe6aafb5b65becacf49a989345f23d70f3e0ce7715',a.mlb:'866c4d385c37d968894b1874d5a326567fceef98833dc8446bd3bbae1a4f4932'}
 for path,digest in expected.items():
  if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Source hash mismatch: {path}; use the complete audited video.')
 cv2.setNumThreads(2);cv2.setRNGSeed(2026)
 first=[180,240,300,368];second=[980,1020,1060,1100,1140,1180,1220,1245,1280];wide=[7440,7680,7800]
 features=extract(a.video,first+second);wf=extract(a.mlb,wide);sources=[('local',n,features[n]) for n in first]+[('MLB',n,wf[n]) for n in wide];bf=cv2.BFMatcher();rows=[];points={};best=None
 for label,n,(im,u,du) in sources:
  for m in second:
   jm,v,dv=features[m];r={'source':label,'from_frame':n,'to_local_frame':m,'source_features':len(u),'target_features':len(v),'mutual_matches':0,'screen_passed':False}
   rows.append(r)
   if du is None or dv is None or min(len(du),len(dv))<2:continue
   ab=bf.knnMatch(du,dv,k=2);ba=bf.knnMatch(dv,du,k=2);rev={x.queryIdx:x.trainIdx for x,y in ba if x.distance<.72*y.distance}
   matches=[x for x,y in ab if x.distance<.72*y.distance and rev.get(x.trainIdx)==x.queryIdx];r['mutual_matches']=len(matches)
   p=np.asarray([u[x.queryIdx] for x in matches]);q=np.asarray([v[x.trainIdx] for x in matches]);key=f'{label}_{n}_local_{m}'
   if len(p):points[key+'_from']=p;points[key+'_to']=q
   if best is None or len(p)>best[0]:best=(len(p),key,im,jm,p,q)
   if len(p)<20:continue
   order=np.random.default_rng(n*10000+m).permutation(len(p));test=order[::5];train=np.setdiff1d(order,test)
   F,mask=cv2.findFundamentalMat(p[train],q[train],cv2.FM_RANSAC,1.5,.999,10000)
   if F is None or F.shape!=(3,3):continue
   inliers=mask.ravel().astype(bool);nin=int(inliers.sum());err=sampson(F,p,q);hull=min(cv2.contourArea(cv2.convexHull(p[train][inliers])),cv2.contourArea(cv2.convexHull(q[train][inliers])))/(960*540) if nin>=3 else 0
   r.update(train_inliers=nin,train_fraction=nin/len(train),holdout_median_sampson_px=float(np.median(err[test])),holdout_p90_sampson_px=float(np.quantile(err[test],.9)),inlier_hull_fraction=hull)
   r['screen_passed']=bool(nin>=30 and nin/len(train)>=.65 and np.median(err[test])<=1 and np.quantile(err[test],.9)<=2 and hull>=.05)
   if r['screen_passed']:r['fundamental_matrix']=F.tolist()
   # Even a passed screen still requires manual identity checks and non-degeneracy review.
 np.savez_compressed(a.output/'candidate_points.npz',**points)
 if best:
  count,key,im,jm,p,q=best;canvas=np.concatenate([im,jm],axis=1)
  for i,(x,y) in enumerate(zip(p,q)):
   color=tuple(int(t) for t in np.random.default_rng(i).integers(60,255,3));x=tuple(np.rint(x).astype(int));y=tuple(np.rint(y+[960,0]).astype(int));cv2.circle(canvas,x,5,color,1);cv2.circle(canvas,y,5,color,1);cv2.line(canvas,x,y,color,1)
  cv2.putText(canvas,f'{key}: {count} unvalidated mutual matches',(10,525),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,220,255),2);cv2.imwrite(str(a.output/'most_matches_unvalidated.jpg'),canvas)
 result={'status':'cross_view_screen_not_calibration','source_sha256':hashlib.sha256(a.video.read_bytes()).hexdigest(),'mlb_sha256':hashlib.sha256(a.mlb.read_bytes()).hexdigest(),'analysis_image_size':[960,540],'feature_method':'CLAHE(clip 4, grid 8x8), SIFT 5000 contrast .004, mutual ratio .72','pair_count':len(rows),'passed_screen_count':sum(r['screen_passed'] for r in rows),'max_mutual_matches':max(r['mutual_matches'] for r in rows),'pairs':rows,'limits':['Local frame 1280 is post-impact and used for static structure only.','Feature matches are candidates, not accepted static landmark identities.','Few or failed matches do not prove views lack overlap.','Fundamental matrix does not supply a metric camera; repeated structure or a common plane can be degenerate.','No timing or ball trajectory is inferred.']}
 (a.output/'screen.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='pairs'},indent=2))
if __name__=='__main__':main()
