"""Reproduce package correspondence and the RF POLE monitor-label check.

Requires ffmpeg/ffprobe on PATH, NumPy, SciPy and Pillow. No optical calibration,
ball annotation or timing file is changed. Input files must match the reviewed
copies. Example: python src/compare_sportsnet_replay.py --mlb full.mp4 --sportsnet sn.mp4
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mlb',type=Path,required=True)
    parser.add_argument('--sportsnet',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data/reconstruction/external_geometry/replay_source_check')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    expected=['866c4d385c37d968894b1874d5a326567fceef98833dc8446bd3bbae1a4f4932','a187270a55fa97ef24675c7a0f384ea3bf636a5519b6848018dfe2ce53e1e04a']
    for p,h in zip([args.mlb,args.sportsnet],expected):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h, f'Unexpected source bytes: {p}'
    def run(cmd):subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as tmp:
        arrays=[]
        for i,src in enumerate([args.mlb,args.sportsnet]):
            path=Path(tmp)/f'{i}.raw'
            vf=('fps=2,' if i else '')+'scale=64:36,format=gray'
            run(['ffmpeg','-v','error','-i',str(src),'-an','-vf',vf,'-fps_mode','passthrough','-f','rawvideo','-y',str(path)])
            arrays.append(np.fromfile(path,np.uint8).reshape(-1,36,64))
        mlb,sn=arrays
        assert len(mlb)==8861
        image_path=args.output/'sportsnet-monitor82.png'
        run(['ffmpeg','-v','error','-ss','82','-i',str(args.sportsnet),'-frames:v','1','-y',str(image_path)])
    mask=np.zeros((36,64),bool);mask[3:33,2:60]=True;mask[25:,45:]=False
    a,b=[v[:,mask].astype(np.float32) for v in arrays]
    for v in [a,b]:
        v-=v.mean(1,keepdims=True);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    corr=b@a.T;best=corr.argmax(1);scores=corr[np.arange(len(sn)),best]
    rows=[{'sportsnet_sample_time_s':i/2,'mlb_source_frame':int(f),'mlb_time_s':float(f*1001/60000),'correlation':float(r)} for i,(f,r) in enumerate(zip(best,scores))]
    result={'comparison':'Sportsnet sampled at 2 fps against every sequential MLB frame; 64x36 grayscale with logo/scoreboard mask.',
      'mlb_sha256':expected[0],'sportsnet_sha256':expected[1],'mlb_decoded_frames':len(mlb),'sportsnet_sample_count':len(sn),
      'median_correlation':float(np.median(scores)),'fraction_above_095':float(np.mean(scores>.95)),
      'decoder_note':'fps_mode passthrough prevents synthetic source frames. Sportsnet sample times are fps-filter output timestamps, approximate for locating shots, not a physical replay clock.',
      'rows':rows}
    (args.output/'sportsnet-correspondence.json').write_text(json.dumps(result,indent=2)+'\n')
    image=np.asarray(Image.open(image_path).convert('L'),float)
    initial=np.array([[919,108],[1057,107],[1043,177],[914,180]],float)
    corners=np.array([[0,0],[63,0],[63,35],[0,35]],float)
    yy,xx=np.mgrid[:36,:64];grid=np.array([xx.ravel(),yy.ravel(),np.ones(xx.size)])
    def warp(p):
        mat=[];v=[]
        for (x,y),(u,w) in zip(corners,p.reshape(4,2)):
            mat.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-w*x,-w*y]]);v.extend([u,w])
        h=np.r_[np.linalg.solve(mat,v),1].reshape(3,3);q=h@grid;q/=q[2]
        return map_coordinates(image,[q[1],q[0]],order=1).reshape(36,64)
    mask=np.zeros((36,64),bool);mask[2:32,2:61]=True;mask[:10,48:]=False
    train=mask&((xx+yy)%2==0);test=mask&~train;ref=mlb[2195].astype(float)
    def norm(v):return (v-v.mean())/v.std()
    fit=least_squares(lambda p:norm(warp(p)[train])-norm(ref[train]),initial.ravel(),
                     bounds=(initial.ravel()-4,initial.ravel()+4),max_nfev=300)
    w=warp(fit.x)
    match={'label':'RF POLE','sportsnet_extract_time_s':82,'mlb_matching_frame':2195,
      'matching_frame_is_post_impact':True,'use':'Static background/feed identity only; ball pixels are not trajectory observations.',
      'initial_content_quad_native_px':initial.tolist(),'fitted_content_quad_native_px':fit.x.reshape(4,2).tolist(),
      'allowed_corner_adjustment_px':4,'active_corner_bounds':np.flatnonzero(np.isclose(np.abs(fit.x-initial.ravel()),4,atol=.001)).tolist(),
      'initial_image_correlation':float(np.corrcoef(warp(initial.ravel())[mask],ref[mask])[0,1]),
      'heldout_checkerboard_correlation':float(np.corrcoef(w[test],ref[test])[0,1]),
      'all_mask_correlation':float(np.corrcoef(w[mask],ref[mask])[0,1]),
      'limitations':['2-D monitor rectification, not 3-D calibration. Several corner bounds are active; no exact homography claimed.',
         'Adjacent pixels are correlated; correlation is not a probability.',
         'Monitor feeds may be independently paused or delayed; no simultaneous exposure correspondence established.',
         'MH abbreviation remains uninterpreted. RF POLE label supports JBT-012 as a candidate, not a measured optical center.']}
    (args.output/'rfpole-monitor-match.json').write_text(json.dumps(match,indent=2)+'\n')
    print(json.dumps({'mlb_frames':len(mlb),'sportsnet_samples':len(sn),'median_similarity':result['median_correlation'],
                      'rfpole_monitor_similarity':match['all_mask_correlation']},indent=2))

if __name__=='__main__':main()
