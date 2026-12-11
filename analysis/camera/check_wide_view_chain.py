"""Check the unused third-base landmark through accepted background links.

Fits rotation/zoom from saved background correspondences only. The third-base
observation is reserved for prediction checking, and no ball data are used.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def check(root):
    data = root/'data/reconstruction'
    folder = data/'wide_view_landmark'
    evidence = json.loads((folder/'evidence.json').read_text())
    graph = json.loads((folder/'chain_matches.json').read_text())
    center = np.array([480.,270.])
    third = np.array(evidence['third_base_world_ft'])
    observed = np.array(evidence['third_base_pixel_xy'])
    scale = evidence['wide_native_to_analysis_scale']
    edges = {(e['from_node'],e['to_node']):e for e in graph['edges'] if e['accepted']}
    scenarios = [('nominal',data/'conditional_camera.json',data/'background_tracking/rotation-zoom/conditional_rotation_zoom.csv')]
    scenarios += [(f'focal_{f}',data/f'flight_camera_sensitivity/focal_{f}/camera/conditional_camera.json',data/f'flight_camera_sensitivity/focal_{f}/motion/conditional_rotation_zoom.csv') for f in (2000,3000)]
    results = []
    for name,camera_path,motion_path in scenarios:
        p = np.array(json.loads(camera_path.read_text())['camera_params'])
        C,R0 = p[3:6],cv2.Rodrigues(p[:3])[0]
        with motion_path.open(newline='') as stream:
            row = next(r for r in csv.DictReader(stream) if int(r['frame_index'])==368)
        f0 = float(row['focal_px_original'])*.5
        Rroof = cv2.Rodrigues(np.array([float(row['relative_rvec_'+a]) for a in 'xyz']))[0]@R0

        def fit_graph(nodes, selected):
            index = {node:i for i,node in enumerate(nodes)}
            base = np.array([0.,0.,0.,np.log(f0)])
            params = [base]
            Htotal = np.eye(3)
            for a,b in zip(nodes,nodes[1:]):
                Htotal = np.array(edges[a,b]['H'])@Htotal
                K = np.array([[f0,0,480],[0,f0,270],[0,0,1]])
                B = np.array([[1,0,-480],[0,1,-270],[0,0,1]])@Htotal@K
                focal = np.sqrt((B[0]@B[0]+B[1]@B[1])/(2*(B[2]@B[2])))
                rr = np.diag([1/focal,1/focal,1])@B
                u,_,v = np.linalg.svd(rr)
                rr = u@np.diag([1,1,np.linalg.det(u@v)])@v
                params.append(np.r_[cv2.Rodrigues(rr)[0].ravel(),np.log(focal)])
            train,test = [],[]
            for key in selected:
                e = edges[key]
                u,v = np.array(e['from_points']),np.array(e['to_points'])
                ids = np.array(e['train_indices'])
                predicted = cv2.perspectiveTransform(u[:,None],np.array(e['H']))[:,0]
                ids = ids[np.linalg.norm(predicted[ids]-v[ids],axis=1)<2]
                train.append((index[key[0]],index[key[1]],u[ids],v[ids]))
                ids = np.array(e['test_indices'])
                test.append((index[key[0]],index[key[1]],u[ids],v[ids]))

            def residual(z, correspondences=train):
                pp = np.vstack([base,z.reshape(-1,4)])
                Rs = [cv2.Rodrigues(p[:3])[0] for p in pp]
                fs = np.exp(pp[:,3])
                out = []
                for a,b,u,v in correspondences:
                    rays = np.c_[(u-center)/fs[a],np.ones(len(u))]
                    q = rays@(Rs[b]@Rs[a].T).T
                    out.append((q[:,:2]/q[:,2,None]*fs[b]+center-v).ravel())
                return np.concatenate(out)

            fit = least_squares(residual,np.array(params)[1:].ravel(),loss='soft_l1',f_scale=1,x_scale='jac',max_nfev=100)
            if not fit.success:
                raise RuntimeError(f'Fit did not converge: {name}, {nodes}')
            final = fit.x.reshape(-1,4)[-1]
            q = (cv2.Rodrigues(final[:3])[0]@Rroof)@(third-C)
            if q[2]<=0:
                raise ValueError('Third base behind camera')
            projected = (q[:2]/q[2]*np.exp(final[3])+center)/scale
            err = np.linalg.norm(residual(fit.x,test).reshape(-1,2),axis=1)/scale
            return dict(nodes=nodes,edges=[list(e) for e in selected],optimizer_success=bool(fit.success),evaluations=int(fit.nfev),training_matches=sum(len(e[2]) for e in train),heldout_matches=len(err),heldout_median_px_1280=float(np.median(err)),heldout_p90_px_1280=float(np.quantile(err,.9)),predicted_third_base_xy_1280=projected.tolist(),third_base_error_px_1280=float(np.linalg.norm(projected-observed)),wide_focal_px_1280=float(np.exp(final[3])/scale))

        joint = fit_graph(graph['nodes'],list(edges))
        paths = [['roof','7440','7800'],['roof','7440','7560','7800'],['roof','7440','7680','7800']]
        alternatives = [fit_graph(nodes,list(zip(nodes,nodes[1:]))) for nodes in paths]
        result = dict(scenario=name,joint=joint,alternative_paths=alternatives)
        results.append(result)
        print(name,'third-base error:',joint['third_base_error_px_1280'],'path errors:',[a['third_base_error_px_1280'] for a in alternatives],flush=True)
    summary = dict(status='conditional_unused_landmark_check_with_accepted_background_links',third_base_used_in_fit=False,ball_positions_used=False,accepted_edges=len(edges),tested_edges=len(graph['edges']),minimum_training_inliers=min(e['train_inliers'] for e in edges.values()),observed_third_base_xy_1280=observed.tolist(),results=results,limitations=['Common camera center across shots, square pixels, centered principal point and no lens distortion remain assumptions.','One assistant-estimated additional field landmark; no full error covariance or statistical camera selection.','Held-out background matches participated in earlier edge acceptance.','All accepted alternative paths share the roof-to-frame7440 link; agreement does not independently validate that link.','Physical flight timing and aerodynamic ambiguity remain unresolved.'])
    (folder/'chain_third_base_check.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    check(parser.parse_args().project_root.resolve())
