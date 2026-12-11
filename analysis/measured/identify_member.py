"""Compare structural identifications using static pixels only, never ball trajectory."""
import sys,json
import numpy as np
import cv2
from scipy.optimize import least_squares
from record_geometry import ROOT,DATA,PROJECT,OBSERVED,nodes
sys.path.insert(0,str(PROJECT/'src'))
from lens_geometry import line_residual

def run():
    cam=json.loads((DATA/'conditional_camera.json').read_text());p=np.array(cam['camera_params'])
    ann=json.loads((DATA/'camera_landmarks.json').read_text())['landmarks']
    uv=np.array([ann[k]['pixel_xy'] for k in ['first_base_center','second_base_center']])
    lines=[np.array([ann[f'{s}_foul_line_{v}']['pixel_xy'] for v in ['near','far']]) for s in ['first','third']]
    bases=np.array([[88.5/np.sqrt(2),90/np.sqrt(2),1/3],[0,180/np.sqrt(2),1/3]])
    axes=np.array([[0,0,0],[90/np.sqrt(2),90/np.sqrt(2),0],[-90/np.sqrt(2),90/np.sqrt(2),0]])
    import csv
    mot=list(csv.DictReader((DATA/'background_tracking/rotation-zoom/conditional_rotation_zoom.csv').open()))
    m=next(x for x in mot if int(x['frame_index'])==368)
    Rrel=cv2.Rodrigues(np.array([float(m['relative_rvec_'+a]) for a in 'xyz']))[0]
    Rr=Rrel@cv2.Rodrigues(p[:3])[0]
    x0=np.r_[p,cv2.Rodrigues(Rr)[0].ravel(),np.log(float(m['focal_px_original']))]
    candidates=[]
    for pair,idx in [(('3BL','4BL'),[2,1,0]),(('2BL','3BL'),[2,1,0]),(('3BL','4BL'),[3,2,1]),(('2BL','3BL'),[3,2,1])]:
      for mirror in [False,True]:
        xyz=np.vstack([nodes(k)[idx] for k in pair]);xyz[:,0]*=-1 if mirror else 1
        def residual(x,details=False):
            q=(np.vstack([bases,axes])-x[3:6])@cv2.Rodrigues(x[:3])[0].T
            z=q[:,:2]/q[:,2,None];f=np.exp(x[6]);pj=z*f+[960,540]
            e=list((pj[:2]-uv).ravel())
            for k in range(2):e.extend(line_residual(lines[k],np.cross(np.r_[z[2],1],np.r_[z[3+k],1]),f,np.array([960,540]),0))
            qr=(xyz-x[3:6])@cv2.Rodrigues(x[7:10])[0].T
            er=qr[:,:2]/qr[:,2,None]*np.exp(x[10])+[960,540]-OBSERVED
            if details:return np.array(e),er,qr[:,2]
            return np.r_[np.array(e)/2,er.ravel()/5,np.minimum(q[:,2]-1,0)*100,np.minimum(qr[:,2]-1,0)*100]
        lo=np.full(11,-np.inf);hi=-lo;lo[3:7]=[-500,-1500,2,np.log(250)];hi[3:7]=[500,-1,400,np.log(15000)];lo[10]=np.log(250);hi[10]=np.log(30000)
        best=None
        for seed in range(3):
            xx=x0.copy()
            if seed:xx[7:10]+=np.random.default_rng(seed).normal(0,.15,3)
            fit=least_squares(residual,xx,bounds=(lo,hi),max_nfev=1200,x_scale='jac')
            if best is None or fit.cost<best.cost:best=fit
        e,er,depth=residual(best.x,True)
        a={'pair':list(pair),'hanger_indices_from_outfield':(np.array(idx)+1).tolist(),'right_field_mirror':mirror,'success':bool(best.success),'cost':best.cost,'field_scalar_rms_px':float(np.sqrt(np.mean(e*e))),'roof_vector_rms_px':float(np.sqrt(np.mean(np.sum(er*er,axis=1)))),'positive_depths':bool(np.all(depth>0)),'parameters':best.x.tolist(),'roof_residuals_px':er.tolist()}
        candidates.append(a);print(a['pair'],idx,mirror,a['roof_vector_rms_px'],flush=True)
    candidates.sort(key=lambda x:x['cost'])
    (ROOT/'results/member_identity_comparison.json').write_text(json.dumps({'status':'candidate_comparison_not_exhaustive_panel_probability','ball_pixels_used':False,'camera_motion_link_used':False,'candidates':candidates},indent=2)+'\n')

if __name__=='__main__':run()
