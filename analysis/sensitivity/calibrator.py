"""Joint conditional camera/zoom refinement using field and background evidence.

The later third-base observation is now a FITTING input, not held-out validation.
No ball pixels, event distance, roof height, or physical timing enter this fit.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"project/src"))
from record_geometry import anchors, OBSERVED, ROOT
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from lens_geometry import undistort_normalized, distort_project, line_residual


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def refine(root, effective_matches, max_evaluations, extra_links=None, lens_model='centered', output=None, roof_offset=0., roof_xyz_input=None, initial_parameters=None):
    data = root/'data/reconstruction'
    tracking = data/'background_tracking/first-view'
    wide = data/'wide_view_landmark'
    summary = json.loads((tracking/'tracking_summary.json').read_text())
    camera = json.loads((data/'conditional_camera.json').read_text())
    annotation = json.loads((data/'camera_landmarks.json').read_text())
    evidence = json.loads((wide/'evidence.json').read_text())
    graph = json.loads((wide/'chain_matches.json').read_text())
    if not summary['fixed_stride_paths']['1']['complete']:
        raise ValueError('Incomplete first-view tracking route')
    if len({summary['video_sha256'], camera['landmark_video_sha256'],
            annotation['video_sha256'], evidence['reference_video_sha256']}) != 1:
        raise ValueError('Video provenance mismatch')
    if (annotation['image_width'], annotation['image_height'], annotation['frame_index']) != (1920,1080,0):
        raise ValueError('Unexpected initial landmark frame')
    frames = summary['fixed_stride_paths']['1']['frames']
    nodes = [str(f) for f in frames] + graph['nodes'][1:]
    index = {node:i for i,node in enumerate(nodes)}
    wide_index = {'roof':index[str(evidence['reference_local_frame'])]}
    wide_index.update({node:index[node] for node in graph['nodes'][1:]})
    center = np.array([480.,270.])
    training, heldout = [], []
    hs = np.load(tracking/'accepted_homographies.npz')
    matches = np.load(tracking/'matched_points.npz')
    for key in hs.files:
        a,b = map(int,key.split('_'))
        u,v = matches[key+'_from'], matches[key+'_to']
        order = np.random.default_rng(a*10000+b).permutation(len(u))
        test = order[::5]
        train = np.setdiff1d(order,test)
        pred = cv2.perspectiveTransform(u[:,None].astype(float),hs[key])[:,0]
        train = train[np.linalg.norm(pred[train]-v[train],axis=1)<2]
        if len(train)>60:
            train = train[np.linspace(0,len(train)-1,60,dtype=int)]
        training.append((index[str(a)],index[str(b)],u[train],v[train],'first'))
        heldout.append((index[str(a)],index[str(b)],u[test],v[test],'first'))
    accepted = {}
    for edge in graph['edges']:
        if not edge['accepted']:
            continue
        a,b = edge['from_node'],edge['to_node']
        accepted[a,b] = edge
        u,v = np.array(edge['from_points']),np.array(edge['to_points'])
        pred = cv2.perspectiveTransform(u[:,None],np.array(edge['H']))[:,0]
        train = np.array(edge['train_indices'])
        train = train[np.linalg.norm(pred[train]-v[train],axis=1)<2]
        test = np.array(edge['test_indices'])
        training.append((wide_index[a],wide_index[b],u[train],v[train],'wide'))
        heldout.append((wide_index[a],wide_index[b],u[test],v[test],'wide'))

    added_links = []
    if extra_links is not None:
        extra_graph = json.loads(extra_links.read_text())
        if extra_graph['video_sha256'] != summary['video_sha256'] or extra_graph['source_sha256'] != evidence['source_video_sha256']:
            raise ValueError('Additional-link video provenance mismatch')
        existing = {(e[0],e[1]) for e in training}
        for edge in extra_graph['edges']:
            if not edge['accepted']:
                continue
            a,b = index[str(edge['from_local_frame'])],index[str(edge['to_source_frame'])]
            if (a,b) in existing:
                continue
            u,v = np.array(edge['from_points']),np.array(edge['to_points'])
            pred = cv2.perspectiveTransform(u[:,None],np.array(edge['H']))[:,0]
            train = np.array(edge['train_indices'])
            train = train[np.linalg.norm(pred[train]-v[train],axis=1)<2]
            test = np.array(edge['test_indices'])
            training.append((a,b,u[train],v[train],'wide'))
            heldout.append((a,b,u[test],v[test],'wide'))
            existing.add((a,b))
            added_links.append([edge['from_local_frame'],edge['to_source_frame']])

    rows = read_rows(data/'background_tracking/rotation-zoom/conditional_rotation_zoom.csv')
    initial_motion = np.array([[*[float(r['relative_rvec_'+a]) for a in 'xyz'],
                                np.log(float(r['focal_px_original'])/2)] for r in rows])
    if [int(r['frame_index']) for r in rows] != frames:
        raise ValueError('Motion rows do not match tracking frames')
    roof = initial_motion[wide_index['roof']]
    Rroof = cv2.Rodrigues(roof[:3])[0]
    f = np.exp(roof[3])
    K = np.array([[f,0,480],[0,f,270],[0,0,1.]])
    H = np.eye(3)
    extra = []
    for a,b in zip(graph['nodes'],graph['nodes'][1:]):
        H = np.array(accepted[a,b]['H'])@H
        B = np.array([[1,0,-480],[0,1,-270],[0,0,1.]])@H@K
        focal = np.sqrt((B[0]@B[0]+B[1]@B[1])/(2*(B[2]@B[2])))
        M = np.diag([1/focal,1/focal,1.])@B
        if np.linalg.det(M)<0:
            M = -M
        u,_,v = np.linalg.svd(M)
        R = u@np.diag([1,1,np.linalg.det(u@v)])@v
        extra.append(np.r_[cv2.Rodrigues(R@Rroof)[0].ravel(),np.log(focal)])
    # The first seven parameters are world pose, center (feet), and log focal
    # in ORIGINAL pixels. Subsequent node focal lengths use analysis pixels.
    x0 = np.r_[camera['camera_params'],initial_motion[1:].ravel(),np.array(extra).ravel()]
    motion_end = len(x0)
    warm_start = None
    if lens_model != 'centered':
        if not added_links:
            raise ValueError('Lens experiments require the additional cross-shot links')
        warm_start = data/'extra_links_refinement'/f'edge_weight_{effective_matches:g}'/'joint_parameters.npy'
        baseline = np.load(warm_start)
        if len(baseline)!=motion_end:
            raise ValueError('Warm-start parameter dimensions do not match')
        x0 = np.r_[baseline,center,([0.] if lens_model=='principal_radial' else [])]
    if initial_parameters is not None: x0=np.array(initial_parameters,copy=True)
    m = annotation['landmarks']
    observed = np.array([m[k]['pixel_xy'] for k in ['first_base_center','second_base_center']])
    lines = [np.array([m[f'{s}_foul_line_{v}']['pixel_xy'] for v in ['near','far']]) for s in ['first','third']]
    bases = np.array([[88.5/np.sqrt(2),90/np.sqrt(2),1/3],[0,180/np.sqrt(2),1/3]])
    axes = np.array([[0,0,0],[90/np.sqrt(2),90/np.sqrt(2),0],[-90/np.sqrt(2),90/np.sqrt(2),0]])
    third = np.array(evidence['third_base_world_ft'])
    third_observed = np.array(evidence['third_base_pixel_xy'])

    def lens(x):
        return (center,0.) if lens_model=='centered' else (x[motion_end:motion_end+2],x[-1] if lens_model=='principal_radial' else 0.)

    def unpack(x):
        pp = np.vstack([np.r_[np.zeros(3),x[6]-np.log(2)],x[7:motion_end].reshape(-1,4)])
        return [cv2.Rodrigues(p[:3])[0] for p in pp],np.exp(pp[:,3])

    def background(x, edges):
        rotations,focals = unpack(x)
        principal,k1 = lens(x)
        residuals = []
        for a,b,u,v,_ in edges:
            rays = np.c_[undistort_normalized(u,focals[a],principal,k1),np.ones(len(u))]
            q = rays@(rotations[b]@rotations[a].T).T
            residuals.append(distort_project(q[:,:2]/q[:,2,None],focals[b],principal,k1)-v)
        return residuals

    def landmarks(x):
        rotations,focals = unpack(x)
        principal,k1 = lens(x)
        R0,C = cv2.Rodrigues(x[:3])[0],x[3:6]
        q = (np.vstack([bases,axes])-C)@R0.T
        normalized = q[:,:2]/q[:,2,None]
        p = distort_project(normalized,np.exp(x[6]),principal*2,k1)
        residuals = list((p[:2]-observed).ravel())
        for k in range(2):
            line = np.cross(np.r_[normalized[2],1],np.r_[normalized[3+k],1])
            residuals.extend(line_residual(lines[k],line,np.exp(x[6]),principal*2,k1))
        qt = rotations[-1]@R0@(third-C)
        pt = distort_project(qt[:2]/qt[2],focals[-1],principal,k1)/evidence['wide_native_to_analysis_scale']
        return np.array(residuals),pt-third_observed,np.r_[q[:,2],qt[2]]

    # One robust loss per background coordinate, followed by edge normalization.
    # Effective match count is a sensitivity setting, NOT an error covariance.
    weights = [np.sqrt(effective_matches/len(e[2])) for e in training]
    roof_xyz=anchors(roof_offset) if roof_xyz_input is None else np.asarray(roof_xyz_input)
    roof_node=index["368"]
    def roof_residual(x):
        rotations,focals=unpack(x)
        principal,k1=lens(x)
        q=(roof_xyz-x[3:6])@(rotations[roof_node]@cv2.Rodrigues(x[:3])[0]).T
        pix=distort_project(q[:,:2]/q[:,2,None],focals[roof_node]*2,principal*2,k1)
        return pix-OBSERVED,q[:,2]

    def residual(x):
        out = []
        for r,w in zip(background(x,training),weights):
            # Stable signed square root of soft_l1 loss (scale=1 analysis pixel).
            out.append((r*np.sqrt(2/(np.sqrt(1+r*r)+1))*w).ravel())
        first,late,depth = landmarks(x)
        rr,zz=roof_residual(x)
        return np.r_[np.concatenate(out),first/2.,late/3.,np.minimum(depth-1,0)*100,rr.ravel()/5.,np.minimum(zz-1,0)*100]

    nbg = sum(len(e[2])*2 for e in training)
    sparsity = lil_matrix((nbg+34,len(x0)),dtype=int)
    row = 0
    for a,b,u,_,_ in training:
        for k in (a,b):
            if k == 0:
                sparsity[row:row+len(u)*2,6] = 1
            else:
                sparsity[row:row+len(u)*2,7+(k-1)*4:7+k*4] = 1
        row += len(u)*2
    sparsity[nbg:nbg+8,:7] = 1
    sparsity[nbg+8:nbg+10,:6] = 1
    sparsity[nbg+8:nbg+10,motion_end-4:motion_end] = 1
    sparsity[nbg+10:,:6] = 1
    sparsity[-1,motion_end-4:motion_end-1] = 1
    if lens_model!='centered':
        sparsity[:nbg+10,motion_end:] = 1
    sparsity[nbg+16:,:6]=1
    sparsity[nbg+16:,7+(roof_node-1)*4:7+roof_node*4]=1
    if lens_model!="centered":sparsity[nbg+16:,motion_end:]=1
    lower,upper = np.full(len(x0),-np.inf),np.full(len(x0),np.inf)
    lower[3:7] = [-500,-1500,2,np.log(250)]
    upper[3:7] = [500,-1,400,np.log(15000)]
    for k in range(10,motion_end,4):
        lower[k],upper[k] = np.log(100),np.log(30000)
    if lens_model!='centered':
        lower[motion_end:motion_end+2],upper[motion_end:motion_end+2] = [240,135],[720,405]
        # Keep radial inversion monotonic over the whole observed image within
        # the chosen k1 range. These are numerical scenario bounds, not priors.
        lower[6] = np.log(1300)
        lower[10:motion_end:4] = np.log(650)
        if lens_model=='principal_radial':
            lower[-1],upper[-1] = -.15,.15
    print('Joint refinement:',len(nodes),'nodes;',len(training),'edges; effective matches/edge',effective_matches,'lens',lens_model,flush=True)
    fit = least_squares(residual,x0,jac_sparsity=sparsity.tocsr(),bounds=(lower,upper),
                        x_scale='jac',max_nfev=max_evaluations,ftol=1e-8,xtol=1e-8,gtol=1e-7,
                        tr_options={'atol':1e-10,'btol':1e-10,'maxiter':2000})
    first,late,depth = landmarks(fit.x)
    principal,k1 = lens(fit.x)
    metrics = {}
    for kind,scale in [('first',2.),('wide',1/evidence['wide_native_to_analysis_scale'])]:
        errs = np.concatenate([np.linalg.norm(r,axis=1)*scale for r,e in zip(background(fit.x,heldout),heldout) if e[4]==kind])
        metrics[kind] = dict(matches=len(errs),median_native_px=float(np.median(errs)),p90_native_px=float(np.quantile(errs,.9)))
    result = dict(status='conditional_joint_refinement_not_validated_calibration',
                  optimizer_success=bool(fit.success),optimizer_message=str(fit.message),evaluations=int(fit.nfev),
                  optimality=float(fit.optimality),cost=float(fit.cost),effective_background_matches_per_edge=effective_matches,
                  landmark_residual_scales_native_px={'initial':2.,'third_base':3.},
                  focal_px=float(np.exp(fit.x[6])),camera_params=fit.x[:7].tolist(),
                  initial_landmark_rms_scalar_px=float(np.sqrt(np.mean(first**2))),initial_landmark_residuals_px=first.tolist(),
                  third_base_error_native_px=float(np.linalg.norm(late)),third_base_residual_xy_native_px=late.tolist(),
                  positive_landmark_depths=bool(np.all(depth>0)),heldout_background=metrics,
                  third_base_used_in_fit=True,ball_positions_used=False,event_distance_used=False,
                  fitted_nodes=len(nodes),training_edges=len(training),training_matches=nbg//2,
                  additional_cross_shot_links=added_links,
                  lens_model=lens_model,principal_point_analysis=principal.tolist(),radial_k1=float(k1),
                  active_lens_bounds=[int(i-motion_end) for i in range(motion_end,len(fit.x)) if min(abs(fit.x[i]-lower[i]),abs(fit.x[i]-upper[i]))<1e-4],
                  lens_parameter_bounds=({'principal_point_analysis':[[432,528],[243,297]],'radial_k1':[-.15,.15] if lens_model=='principal_radial' else [0,0]} if lens_model!='centered' else None),
                  assumptions=['Shared camera center across both shots',('Centered principal point, square pixels, no distortion' if lens_model=='centered' else 'One common principal point after resizing all images to 960x540; square pixels; one shared normalized radial k1 when enabled'),
                               '90-foot diamond, 18-inch bags, assumed 4-inch bag-top height, level field',
                               'Chosen residual scales and edge weights are sensitivity settings, not calibrated uncertainty'],
                  limitations=['Third base is now fitting evidence and cannot independently validate this result.',
                               'Background held-out pairs participated in prior edge acceptance.',
                               ('Several cross-shot links are included, but shared features and camera translation remain untested.' if added_links else 'First-view and later shots share a single accepted bridge; camera translation is untested.'),
                               'Physical timing and aerodynamic ambiguity remain unresolved.'])
    inputs = [data/'camera_landmarks.json',data/'conditional_camera.json',
              data/'background_tracking/rotation-zoom/conditional_rotation_zoom.csv',
              tracking/'tracking_summary.json',tracking/'accepted_homographies.npz',tracking/'matched_points.npz',
              wide/'evidence.json',wide/'chain_matches.json']
    if extra_links is not None:
        inputs.append(extra_links)
    if warm_start is not None:
        inputs.append(warm_start)
    result['input_sha256'] = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    out = data/('extra_links_refinement' if added_links else 'joint_camera_refinement')/f'edge_weight_{effective_matches:g}'
    if lens_model!='centered':
        out = data/'lens_model_sensitivity'/lens_model/f'edge_weight_{effective_matches:g}'
    if output is None:raise ValueError('Explicit new output directory required')
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    rr,zz=roof_residual(fit.x)
    result.update(roof_vector_rms_px=float(np.sqrt(np.mean(np.sum(rr*rr,axis=1)))),roof_residuals_px=rr.tolist(),roof_positive_depths=bool(np.all(zz>0)),roof_profile_offset_ft=roof_offset,roof_landmark_scale_px=5.,roof_nodes=['3BL_H3','3BL_H2','3BL_H1','4BL_H3','4BL_H2','4BL_H1'],motion_end=motion_end,nodes=nodes)
    result['lens_parameter_bounds']['principal_point_analysis']=[[240,720],[135,405]]
    from scipy.sparse import save_npz
    save_npz(out/'jacobian.npz',fit.jac.tocsr())
    np.save(out/'fit_residuals.npy',fit.fun)
    (out/'refinement_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    # Save all parameters for reproducibility, even if an optimizer hits its limit.
    np.save(out/'joint_parameters.npy',fit.x)
    if fit.success and np.all(depth>0):
        cam = dict(camera)
        cam.update(camera_params=fit.x[:7].tolist(),focal_px=result['focal_px'],
                   status=result['status'],rms_scalar_residual_px=result['initial_landmark_rms_scalar_px'],
                   residual_components_px=first.tolist(),third_base_used_in_fit=True,
                   assumptions=result['assumptions'],limitations=result['limitations'])
        # These original-only profile tables do not describe the joint fit.
        for key in ['focal_sensitivity','principal_point_sensitivity','fixed_focal_scenario_px']:
            cam.pop(key,None)
        cam.update(lens_model=lens_model,principal_point_analysis=principal.tolist(),radial_k1=float(k1))
        if lens_model!='centered':
            cam['requires_distortion_aware_projection'] = True
        (out/('conditional_camera.json' if lens_model=='centered' else 'lens_diagnostic_camera.json')).write_text(json.dumps(cam,indent=2)+'\n')
        pp = np.vstack([np.r_[np.zeros(3),fit.x[6]-np.log(2)],fit.x[7:motion_end].reshape(-1,4)])
        with (out/'conditional_rotation_zoom.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['frame_index','relative_rvec_x','relative_rvec_y','relative_rvec_z','focal_px_original'])
            for frame,p in zip(frames,pp):
                writer.writerow([frame,*p[:3],np.exp(p[3])*2])
        with (out/'wide_rotation_zoom.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['source_frame_index','relative_rvec_x','relative_rvec_y','relative_rvec_z','focal_px_native'])
            for node,p in zip(graph['nodes'][1:],pp[len(frames):]):
                writer.writerow([node,*p[:3],np.exp(p[3])/evidence['wide_native_to_analysis_scale']])
    print(json.dumps({k:result[k] for k in ['optimizer_success','evaluations','focal_px','camera_params','initial_landmark_rms_scalar_px','third_base_error_native_px','heldout_background']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--effective-matches',type=float,default=1.)
    parser.add_argument('--max-evaluations',type=int,default=350)
    parser.add_argument('--roof-offset',type=float,default=0.)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    refine(ROOT/'project',a.effective_matches,a.max_evaluations,ROOT/'project/data/reconstruction/camera_center_check/additional_links.json','principal_radial',a.output,a.roof_offset)
