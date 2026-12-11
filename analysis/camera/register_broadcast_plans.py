"""Register official plan markers; diagnostic distances are NOT lens surveys.

Run from any directory: python src/register_broadcast_plans.py
Requires PyMuPDF, NumPy and SciPy.
Only writes new derived external_geometry outputs, never raw annotations.
"""
from pathlib import Path
import hashlib
import json
import math
import fitz
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/reconstruction/external_geometry'
PDF = OUT / 'sources/broadcast_part1.pdf'
assert hashlib.sha256(PDF.read_bytes()).hexdigest() == '5ccd371507777dcefa78c861f940c7bbaae0e9a578f601857d4388cf93cc34d2'
doc = fitz.open(PDF)

def lines(page):
    result = []
    for drawing in page.get_drawings():
        for item in drawing['items']:
            if item[0] == 'l':
                a, b = item[1] * page.rotation_matrix, item[2] * page.rotation_matrix
                result.append([a.x, a.y, b.x, b.y])
    return np.asarray(result)

def transform(points, p):
    a, b, tx, ty = p
    return np.asarray(points) @ np.array([[a, b], [-b, a]]) + [tx, ty]

field, club = lines(doc[5]), lines(doc[7])
home = np.array([1202.10, 687.90])  # Explicit home-plate work-point leader and dimension endpoint.
# Architectural X is positive to page right; project X is positive to page left.
# Assistant traced leader arrow tips, not OCR text rectangles. Feet from printed callouts.
controls = [
    {'name': 'X=24ft4in Y=419ft1in', 'drawing_xy_ft': [24+4/12, 419+1/12], 'pdf_xy': [1254.18, 1585.56]},
    {'name': 'X=75ft7in Y=414ft10.5in', 'drawing_xy_ft': [75+7/12, 414+10.5/12], 'pdf_xy': [1363.98, 1576.56]},
    {'name': 'X=125ft10.5in Y=406ft5.5in', 'drawing_xy_ft': [125+10.5/12, 406+5.5/12], 'pdf_xy': [1471.74, 1558.50]},
]
w = np.array([c['drawing_xy_ft'] for c in controls])
q = np.array([c['pdf_xy'] for c in controls])
scale = float(np.sum(w*(q-home))/np.sum(w*w))
for c, error in zip(controls, np.linalg.norm(home + scale*w-q, axis=1)):
    c['registration_error_pdf_points'] = float(error)
dimensions = []
for label, ends, feet in [
    ('229ft5.375in along field centerline', [196.44, 687.90], 229+5.375/12),
    ('40ft8.375in centerline dimension', [472.74, 559.92], 40+8.375/12),
]:
    dimensions.append({'label':label, 'pdf_y_endpoints':ends, 'printed_length_ft':feet,
                       'length_from_registration_ft':(ends[1]-ends[0])/scale})

# Independent inter-sheet alignment from shared outfield vectors; home not fitted.
def endpoints(arr):
    length=np.linalg.norm(arr[:,2:]-arr[:,:2],axis=1)
    mid=(arr[:,:2]+arr[:,2:])/2
    arr=arr[(length>5)&(mid[:,1]>1000)&(mid[:,1]<1650)&(mid[:,0]>200)&(mid[:,0]<2300)]
    return np.concatenate([arr[:,:2],arr[:,2:]])
pa,pb=endpoints(field),endpoints(club)
tree=cKDTree(pb); p=np.array([1.,0.,10.,6.])
for k in range(12):
    distance,index=tree.query(transform(pa,p)); keep=distance<max(.3,3*.75**k)
    aa,bb=pa[keep],pb[index[keep]]
    p=least_squares(lambda v:(transform(aa,v)-bb).ravel(),p,loss='soft_l1',f_scale=.05).x
res=np.linalg.norm(transform(aa,p)-bb,axis=1)
# Held-out corresponding batter-box corners; slight sheet drafting differences remain.
first=np.array([[1190.94,682.98],[1190.94,695.82],[1213.20,682.98],[1213.20,695.82]])
second=np.array([[1200.66,688.98],[1200.72,701.82],[1222.98,688.86],[1223.04,701.70]])
heldout=np.linalg.norm(transform(first,p)-second,axis=1)
registration={'field_to_club_a_b_tx_ty':p.tolist(), 'mapping':'club = [[a,-b],[b,a]] @ field + [tx,ty]',
 'fit_region':'outfield long-line endpoints, y1000..1650 only', 'accepted_endpoint_count':len(aa),
 'median_error_pdf_points':float(np.median(res)), 'p95_error_pdf_points':float(np.percentile(res,95)),
 'heldout_batter_box_corner_errors_pdf_points':heldout.tolist(),
 'endpoint_count_warning':'Correlated CAD vertices, not independent survey observations.'}

markers=[]
for name, page, rect in [
 ('Low Home',6,[1207.98,553.74,1215.72,558.42]),
 ('High Home',8,[1207.74,348.60,1215.54,353.28]),
]:
    center=(np.array(rect[:2])+rect[2:])/2
    field_center=center if page==6 else (center-p[2:])@np.linalg.inv(np.array([[p[0],p[1]],[-p[1],p[0]]]))
    xy=(field_center-home)/scale; xy[0]*=-1
    markers.append({'name':name,'page':page,'symbol_rectangle_pdf_points':rect,
      'symbol_center_project_xy_ft':xy.tolist(), 'approx_behind_home_ft':float(-xy[1]),
      'meaning':'Center of drawn JBT symbol only. Neither lens position nor surveyed box coordinates.',
      'camera_xyz_ft':None,'lens_offset_uncertainty_ft':None})

result={'status':'metric_plan_marker_registration_only_camera_not_validated',
 'source_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),
 'coordinate_system':'Displayed/rotated PDF points; home rear tip origin; project x page-left, y page-down, z up',
 'home_work_point_page6_pdf_xy':home.tolist(),'pdf_points_per_foot':scale,
 'controls':controls,'independent_dimension_checks':dimensions,'inter_sheet_registration':registration,
 'markers':markers,
 'limitations':['Assistant interpretation of plan geometry; source drawing is not a current lens survey.',
   'Marker size and label placement are symbolic. No hard camera-position bounds are authorized by these rectangles.',
   'No lens height, platform-to-box offset, camera identity, physical clock, or collision geometry established.',
   'X=0 Y=419ft7in leader appears displaced from structural centerline target; not used.',
   'Ambiguous 35-foot dimension not used. Only independently readable dimension chains retained.',
   'Outfield coordinate points describe structural geometry, not the playing-field wall.']}
(OUT/'plan_registration.json').write_text(json.dumps(result,indent=2)+'\n')

# Conditional comparison ONLY: rounded plan distances; lateral position, height, rotation, f free.
# This is deliberately not an exported replacement camera and does not use ball/outcome data.
rows=[]
base=json.loads((ROOT/'data/reconstruction/conditional_camera.json').read_text())['camera_params']
annotation=json.loads((ROOT/'data/reconstruction/camera_landmarks.json').read_text())
m=annotation['landmarks']
observed=np.array([m[k]['pixel_xy'] for k in ['first_base_center','second_base_center']])
line_points=[np.array([m[f'{s}_foul_line_{v}']['pixel_xy'] for v in ['near','far']]) for s in ['first','third']]
bases=np.array([[88.5/np.sqrt(2),90/np.sqrt(2),1/3],[0,180/np.sqrt(2),1/3]])
axes=np.array([[0,0,0],[90/np.sqrt(2),90/np.sqrt(2),0],[-90/np.sqrt(2),90/np.sqrt(2),0]])
def residual(v):
    q=(np.concatenate([bases,axes])-v[3:6])@Rotation.from_rotvec(v[:3]).as_matrix().T
    uv=q[:,:2]/q[:,2,None]*np.exp(v[6])+[960,540]
    r=list((uv[:2]-observed).ravel())
    for i in range(2):
        line=np.cross(np.r_[uv[2],1],np.r_[uv[3+i],1]);line/=np.linalg.norm(line[:2])
        r.extend(np.c_[line_points[i],np.ones(2)]@line)
    return np.r_[r,np.minimum(q[:,2]-1,0)*100]
assert abs(np.sqrt(np.mean(residual(np.array(base))[:8]**2))-.5839622695014548)<1e-7
for behind in [56.,61.,66.,155.,160.,165.]:
    candidates=[]
    for height in [10.,30.,80.]:
        start=np.array(base); start[4]=-behind;start[5]=height
        ix=[0,1,2,3,5,6]
        def expand(v):
            full=np.zeros(7);full[ix]=v;full[4]=-behind;return full
        def fun(v): return residual(expand(v))
        sol=least_squares(fun,start[ix],bounds=([-np.inf]*3+[-500,2,math.log(250)],
                           [np.inf]*3+[500,400,math.log(15000)]),x_scale='jac',max_nfev=1500,
                           ftol=1e-11,xtol=1e-11,gtol=1e-10)
        candidates.append(sol)
    best=min(candidates,key=lambda s:np.dot(s.fun,s.fun));full=expand(best.x)
    rows.append({'fixed_behind_home_ft':behind,'scalar_landmark_rms_px':float(np.sqrt(np.mean(best.fun[:8]**2))),
     'focal_px':float(np.exp(full[6])),'fitted_x_ft':float(full[3]),'fitted_height_ft':float(full[5]),
     'positive_depth_gate_passed':bool(np.all(best.fun[8:]==0)), 'optimizer_success':bool(best.success)})
comparison={'status':'conditional_candidate_screen_only', 'rows':rows,
 'raw_annotation_status':annotation.get('review_status','Raw annotation status unchanged'),
 'interpretation':'Equal-weight eight scalar field-landmark residuals; six free parameters. Centered principal point, zero distortion, existing field geometry. +/-5 ft cases are arbitrary sensitivity scenarios, not measured platform bounds. Heights are fitted, not official elevations. No candidate probability or final calibration.',
 'raw_landmarks_sha256':hashlib.sha256((ROOT/'data/reconstruction/camera_landmarks.json').read_bytes()).hexdigest()}
(OUT/'plan_candidate_screen.json').write_text(json.dumps(comparison,indent=2)+'\n')
print(json.dumps({'scale':scale,'markers':markers,'checks':dimensions,'screen':rows},indent=2))
