"""Search extra cross-shot background links without altering any camera fit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def extract(path, wanted, later=False):
    cap = cv2.VideoCapture(str(path))
    sift = cv2.SIFT_create(nfeatures=5000,contrastThreshold=.015)
    features = {}
    for n in range(max(wanted)+1):
        ok,im = cap.read()
        if not ok:
            raise ValueError(f'Video ended before requested frame {n}')
        if n not in wanted:
            continue
        gray = cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(960,540))
        mask = np.full(gray.shape,255,np.uint8)
        mask[:105,760:] = 0
        if later:
            mask[390:] = 0
            mask[220:400,765:] = 0
        elif n<60:
            mask[195:] = 0
        kp,des = sift.detectAndCompute(gray,mask)
        features[n] = (np.array([k.pt for k in kp],np.float32),des)
    cap.release()
    return features


def run(root, video, source):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(2026)
    data = root/'data/reconstruction'
    evidence = json.loads((data/'wide_view_landmark/evidence.json').read_text())
    for path,key in [(video,'reference_video_sha256'),(source,'source_video_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=evidence[key]:
            raise ValueError('Video hash mismatch')
    first_frames = list(range(0,353,32))+[368]
    source_frames = [7440,7560,7680,7800]
    first,later = extract(video,set(first_frames)),extract(source,set(source_frames),True)
    scenarios = {}
    for weight in [1,10,60]:
        folder = data/'joint_camera_refinement'/f'edge_weight_{weight}'
        motion = {}
        for filename,kind,scale in [('conditional_rotation_zoom.csv','first',.5),('wide_rotation_zoom.csv','wide',.75)]:
            with (folder/filename).open(newline='') as f:
                for row in csv.DictReader(f):
                    frame = int(row['frame_index' if kind=='first' else 'source_frame_index'])
                    R = cv2.Rodrigues(np.array([float(row['relative_rvec_'+k]) for k in 'xyz']))[0]
                    focal = float(row['focal_px_original' if kind=='first' else 'focal_px_native'])*scale
                    motion[kind,frame] = (R,focal)
        scenarios[weight] = motion
    matcher = cv2.BFMatcher()
    records = []
    for a in first_frames:
        for b in source_frames:
            pa,da = first[a]
            pb,db = later[b]
            ab,ba = matcher.knnMatch(da,db,k=2),matcher.knnMatch(db,da,k=2)
            reverse = {p.queryIdx:p.trainIdx for pair in ba if len(pair)==2 for p,q in [pair] if p.distance<.72*q.distance}
            good = [p for pair in ab if len(pair)==2 for p,q in [pair] if p.distance<.72*q.distance and reverse.get(p.trainIdx)==p.queryIdx]
            u,v = np.array([pa[p.queryIdx] for p in good]),np.array([pb[p.trainIdx] for p in good])
            row = dict(from_local_frame=a,to_source_frame=b,matches=len(good),accepted=False)
            if len(good)>=20:
                order = np.random.default_rng(a*10000+b).permutation(len(u))
                test = order[::5]
                train = np.setdiff1d(order,test)
                H,mask = cv2.findHomography(u[train],v[train],cv2.RANSAC,2,maxIters=5000,confidence=.999)
                if H is not None and np.isfinite(H).all():
                    mask = mask.ravel().astype(bool)
                    nin = int(mask.sum())
                    pred = cv2.perspectiveTransform(u[:,None].astype(float),H)[:,0]
                    errors = np.linalg.norm(pred-v,axis=1)
                    hull = min(cv2.contourArea(cv2.convexHull(u[train][mask])),cv2.contourArea(cv2.convexHull(v[train][mask])))/(960*540)
                    row.update(train_inliers=nin,train_fraction=nin/len(train),heldout_median_analysis_px=float(np.median(errors[test])),heldout_p90_analysis_px=float(np.quantile(errors[test],.9)),hull_fraction=hull)
                    row['accepted'] = bool(nin>=30 and nin/len(train)>=.65 and np.median(errors[test])<=2 and np.quantile(errors[test],.9)<=5 and hull>=.03)
                    row.update(H=H.tolist(),from_points=u.tolist(),to_points=v.tolist(),train_indices=train.tolist(),test_indices=test.tolist())
                    if row['accepted']:
                        checks = {}
                        for weight,motion in scenarios.items():
                            Ra,fa = motion['first',a]
                            Rb,fb = motion['wide',b]
                            rays = np.c_[(u[test]-[480,270])/fa,np.ones(len(test))]
                            q = rays@(Rb@Ra.T).T
                            error = np.linalg.norm(q[:,:2]/q[:,2,None]*fb+[480,270]-v[test],axis=1)/.75
                            checks[str(weight)] = dict(median_native_px=float(np.median(error)),p90_native_px=float(np.quantile(error,.9)))
                        row['existing_camera_prediction'] = checks
                        print(a,b,'accepted',nin,'H heldout median',row['heldout_median_analysis_px'],'camera median',[round(checks[str(w)]['median_native_px'],2) for w in [1,10,60]],flush=True)
            records.append(row)
    result = dict(status='extra_correspondence_check_not_camera_center_validation',
                  first_frames=first_frames,source_frames=source_frames,edges=records,
                  tested_edges=len(records),accepted_edges=sum(e['accepted'] for e in records),
                  video_sha256=evidence['reference_video_sha256'],source_sha256=evidence['source_video_sha256'],
                  method='SIFT 5000 features contrast .015; mutual Lowe .72; train RANSAC 2 px; held-out every fifth shuffled pair; seed=local_frame*10000+source_frame; inherited edge acceptance criteria',
                  limitations=['Distant roof/background matches do not establish a shared optical center.',
                               'Feature overlap with previous matches and edge selection prevent treating this as independent statistical validation.',
                               'Only the listed frame pairs were tested; no claim of exhaustive search.',
                               'No camera, ball trajectory, or timing model was refitted.'])
    output = data/'camera_center_check'
    output.mkdir(parents=True,exist_ok=True)
    (output/'additional_links.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Accepted',result['accepted_edges'],'of',result['tested_edges'],'links',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    args = parser.parse_args()
    run(args.project_root.resolve(),args.video,args.source)
