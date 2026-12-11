"""Predict an unused third-base landmark from matched roof features.

Uses saved image correspondences, so no video download is needed to reproduce
the diagnostic. This assumes a common camera center across the two shots.
The third-base observation is never included in the fitting objective.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def check(root):
    data = root/'data/reconstruction'
    folder = data/'wide_view_landmark'
    evidence = json.loads((folder/'evidence.json').read_text())
    matches = json.loads((folder/'matched_roof_points.json').read_text())['roof']
    u,v,H = [np.array(matches[key],dtype=float) for key in ('from_points','to_points','H')]
    center = np.array([480.,270.])
    third = np.array(evidence['third_base_world_ft'])
    native_scale = evidence['wide_native_to_analysis_scale']
    observed = np.array(evidence['third_base_pixel_xy'])*native_scale
    if len(u)<10 or u.shape!=v.shape:
        raise ValueError('Insufficient or mismatched correspondences')
    scenarios = [('nominal',data/'conditional_camera.json',data/'background_tracking/rotation-zoom/conditional_rotation_zoom.csv')]
    scenarios += [(f'focal_{f}',data/f'flight_camera_sensitivity/focal_{f}/camera/conditional_camera.json',data/f'flight_camera_sensitivity/focal_{f}/motion/conditional_rotation_zoom.csv') for f in (2000,3000)]
    results = []
    for name,camera_path,motion_path in scenarios:
        camera = json.loads(camera_path.read_text())
        p = np.array(camera['camera_params'])
        C,R0 = p[3:6],cv2.Rodrigues(p[:3])[0]
        with motion_path.open(newline='') as stream:
            row = next(r for r in csv.DictReader(stream) if int(r['frame_index'])==evidence['reference_local_frame'])
        f0 = float(row['focal_px_original'])*evidence['reference_native_to_analysis_scale']
        Rroof = cv2.Rodrigues(np.array([float(row['relative_rvec_'+a]) for a in 'xyz']))[0]@R0
        K = np.array([[f0,0,480],[0,f0,270],[0,0,1]])
        B = np.array([[1,0,-480],[0,1,-270],[0,0,1]])@H@K
        f = np.sqrt((B[0]@B[0]+B[1]@B[1])/(2*(B[2]@B[2])))
        rr = np.diag([1/f,1/f,1])@B
        uu,_,vv = np.linalg.svd(rr)
        rr = uu@np.diag([1,1,np.linalg.det(uu@vv)])@vv
        start = np.r_[cv2.Rodrigues(rr)[0].ravel(),np.log(f)]
        rays = np.c_[(u-center)/f0,np.ones(len(u))]

        def residual(z):
            q = rays@cv2.Rodrigues(z[:3])[0].T
            return (q[:,:2]/q[:,2,None]*np.exp(z[3])+center-v).ravel()

        def predict_third(z):
            q = (cv2.Rodrigues(z[:3])[0]@Rroof)@(third-C)
            if q[2]<=0:
                raise ValueError('Third base projects behind camera')
            return (q[:2]/q[2]*np.exp(z[3])+center)/native_scale

        fit = least_squares(residual,start,loss='soft_l1',f_scale=1,x_scale='jac',max_nfev=100)
        prediction = predict_third(fit.x)
        error = float(np.linalg.norm(prediction-observed/native_scale))
        regions = np.where(u[:,0]<300,0,np.where(u[:,0]<600,1,2))
        checks = []
        for region in sorted(set(regions)):
            keep = regions!=region
            if keep.sum()<4:
                continue
            sub = least_squares(lambda z:residual(z).reshape(-1,2)[keep].ravel(),fit.x,loss='soft_l1',f_scale=1,x_scale='jac',max_nfev=100)
            position = predict_third(sub.x)
            checks.append(dict(omitted_image_region=int(region),remaining_matches=int(keep.sum()),success=bool(sub.success),predicted_third_base_xy_1280=position.tolist(),third_base_error_px_1280=float(np.linalg.norm(position-observed/native_scale))))
        if not fit.success or not all(c['success'] for c in checks):
            raise RuntimeError(f'Optimization did not converge for {name}')
        # Assumed annotation perturbation for sensitivity, not measurement uncertainty.
        radius = evidence['illustrative_annotation_perturbation_radius_px']
        results.append(dict(scenario=name,fit_success=bool(fit.success),matched_points=len(u),background_radial_rms_px_1280=float(np.sqrt(np.mean(np.sum(residual(fit.x).reshape(-1,2)**2,axis=1))))/native_scale,predicted_third_base_xy_1280=prediction.tolist(),observed_third_base_xy_1280=(observed/native_scale).tolist(),third_base_error_px_1280=error,wide_focal_px_1280=float(np.exp(fit.x[3])/native_scale),leave_region_out_checks=checks,landmark_error_under_assumed_annotation_perturbation_px=[max(0,error-radius),error+radius],camera_file_sha256=hashlib.sha256(camera_path.read_bytes()).hexdigest(),motion_file_sha256=hashlib.sha256(motion_path.read_bytes()).hexdigest()))
    result = dict(status='conditional_unused_landmark_check_not_validated_camera',third_base_used_in_fit=False,ball_positions_used=False,results=results,limitations=['Common camera center across shots remains an assumption.','Only one additional field landmark; no full error covariance.','The 23 correspondences were selected using an image homography; their fitting residuals are not independent validation.','Landmark observation was estimated visually by the assistant, not supplied or validated by the user.','Leave-region-out checks and the annotation perturbation are sensitivity tests, not confidence bounds.','The physical flight clock and aerodynamic parameters remain unresolved.'])
    (folder/'third_base_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    check(parser.parse_args().project_root.resolve())
