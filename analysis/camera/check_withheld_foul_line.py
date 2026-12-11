"""Check a previously unused field line against saved conditional cameras.

This diagnostic never modifies or fits a camera. The many chalk-ridge pixels
describe ONE correlated line observation, not many independent landmarks.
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
    source = root/'reports/wide-view-source-frame7800.jpg'
    evidence = json.loads((data/'wide_view_landmark/evidence.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=evidence['source_frame_jpeg_sha256']:
        raise ValueError('Source frame hash mismatch')
    im = cv2.imread(str(source))
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(float)
    xs = np.r_[np.arange(710,739),np.arange(790,916)]
    expected_y = 606.4+.255*(xs-761.8)
    traces = []
    for sigma,radius in [(0,6),(.65,6),(.65,10),(1.2,10)]:
        smooth = cv2.GaussianBlur(gray,(5,5),sigma) if sigma else gray
        ys = np.array([np.argmax(smooth[round(y)-radius:round(y)+radius+1,x])+round(y)-radius for x,y in zip(xs,expected_y)])
        fit = least_squares(lambda p:p[0]*xs+p[1]-ys,[.255,412.14],loss='soft_l1',f_scale=1)
        a,b = fit.x
        traces.append(dict(blur_sigma=sigma,search_radius=radius,slope=float(a),intercept=float(b),angle_deg=float(np.degrees(np.arctan(a))),
                           trace_xy=np.c_[xs,ys].tolist(),median_vertical_residual_px=float(np.median(abs(a*xs+b-ys))),
                           p90_vertical_residual_px=float(np.quantile(abs(a*xs+b-ys),.9))))
    primary = traces[1]
    a,b = primary['slope'],primary['intercept']
    observed = np.c_[xs,a*xs+b,np.ones(len(xs))]
    cases = []
    lines = {}
    inputs = [source,data/'wide_view_landmark/evidence.json']
    for family in ['joint_camera_refinement','extra_links_refinement']:
        for weight in [1,10,60]:
            folder = data/family/f'edge_weight_{weight}'
            camera_path,motion_path = folder/'conditional_camera.json',folder/'wide_rotation_zoom.csv'
            p = np.array(json.loads(camera_path.read_text())['camera_params'])
            with motion_path.open(newline='') as stream:
                row = next(r for r in csv.DictReader(stream) if int(r['source_frame_index'])==7800)
            R = cv2.Rodrigues(np.array([float(row['relative_rvec_'+k]) for k in 'xyz']))[0]@cv2.Rodrigues(p[:3])[0]
            world = np.array([[0,0,0],[-90/np.sqrt(2),90/np.sqrt(2),0]])
            q = (world-p[3:6])@R.T
            if np.any(q[:,2]<=0):
                raise ValueError('Foul-line reference behind camera')
            pixels = q[:,:2]/q[:,2,None]*float(row['focal_px_native'])+[640,360]
            line = np.cross(np.r_[pixels[0],1],np.r_[pixels[1],1])
            line /= np.linalg.norm(line[:2])
            slope = -line[0]/line[1]
            angle_error = float(np.degrees(np.arctan(slope))-primary['angle_deg'])
            error = observed@line
            result = dict(family=family,effective_matches=weight,predicted_line_abc=line.tolist(),predicted_slope=float(slope),
                          angle_error_deg=angle_error,median_absolute_distance_px=float(np.median(abs(error))),
                          max_absolute_distance_px=float(np.max(abs(error))),
                          signed_distance_at_x710_px=float(error[0]),signed_distance_at_x915_px=float(error[-1]))
            cases.append(result)
            lines[family,weight] = line
            inputs.extend([camera_path,motion_path])
            print(family,weight,'angle error',round(angle_error,3),'max error',round(result['max_absolute_distance_px'],3),flush=True)
    out = data/'camera_center_check'
    out.mkdir(parents=True,exist_ok=True)
    result = dict(status='conditional_withheld_line_check_not_camera_validation',source_frame=7800,source_size=[1280,720],
                  line_used_in_camera_fit=False,description='Third-base foul line, two visible chalk segments avoiding the bag and people',
                  extraction='Brightness ridge within manually selected narrow bands; robust straight-line fit. Primary: Gaussian sigma .65, radius 6. Coordinates remain native pixels.',
                  selected_x_ranges_inclusive=[[710,738],[790,915]],
                  traces=traces,primary_trace_index=1,scenarios=cases,
                  input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  limitations=['The extraction settings check ridge stability, not absolute ground-line or camera accuracy.',
                               'All traced pixels describe one line; they are correlated and not independent samples.',
                               'The line belongs to the same field geometry as the fitted third-base observation.',
                               'A mismatch cannot distinguish camera-center changes, registration error, lens-model error, and annotation error.',
                               'No formal likelihood, camera covariance, physical clock, or ball-flight result is produced.'])
    (out/'withheld_foul_line.json').write_text(json.dumps(result,indent=2)+'\n')
    # Analytical overlay: green is the observed line; other colors are predictions.
    crop = cv2.resize(im[570:680,650:960],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
    def segment(line,color):
        pts = []
        for x in [650,959]:
            y = -(line[0]*x+line[2])/line[1]
            pts.append((round((x-650)*3),round((y-570)*3)))
        cv2.line(crop,*pts,color,2,cv2.LINE_AA)
    segment(np.array([-a,1.,-b]),(0,180,0))
    colors = {1:(0,0,230),10:(0,160,230),60:(210,0,160)}
    for weight,color in colors.items():
        segment(lines['extra_links_refinement',weight],color)
    figure = np.full((crop.shape[0]+130,crop.shape[1],3),255,np.uint8)
    figure[:crop.shape[0]] = crop
    labels = [('Observed chalk line',(0,150,0)),('Prediction: background weight 1',colors[1]),
              ('Prediction: background weight 10',colors[10]),('Prediction: background weight 60',colors[60])]
    for i,(label,color) in enumerate(labels):
        y = crop.shape[0]+25+i*28
        cv2.line(figure,(15,y-5),(55,y-5),color,3)
        cv2.putText(figure,label,(70,y),cv2.FONT_HERSHEY_SIMPLEX,.6,(25,25,25),1,cv2.LINE_AA)
    cv2.imwrite(str(root/'reports/withheld-foul-line-check.png'),figure)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    check(parser.parse_args().project_root.resolve())
