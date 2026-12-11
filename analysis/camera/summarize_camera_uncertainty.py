"""Summarize saved SMC ensembles and evaluate the same uncertain wall for all."""
from pathlib import Path
import json, hashlib, numpy as np
from numba import njit,prange,set_num_threads
from camera_uncertainty_model import integrate,interp_state,FT,Model,NAMES

@njit(cache=True)
def wall_outcome(x,wall,offset,height,dt=.04):
    y,ground,dist=integrate(x);early=1e10;wz=-1e3;ang=99.
    scale=1+offset/360.
    for j in range(len(wall)-1):
        a=wall[j]*FT*scale;b=wall[j+1]*FT*scale;e=b-a;norm=np.array([-e[1],e[0]])
        if norm@((a+b)*.5)<0:norm=-norm
        s0=(y[0,:2]-a)@norm
        for k in range(1,len(y)):
            s1=(y[k,:2]-a)@norm
            if s0<=0 and s1>0:
                fr=-s0/(s1-s0);tc=(k-1+fr)*dt;st=y[k-1]+fr*(y[k]-y[k-1]);frac=(st[:2]-a)@e/(e@e)
                if 0<=frac<=1 and tc<ground and tc<early:
                    early=tc;wz=st[2]/FT;ang=np.arctan2(st[0],st[1])*180/np.pi
            s0=s1
    landed=interp_state(y,ground);la=np.arctan2(landed[0],landed[1])*180/np.pi
    return np.array([dist,ground,np.max(y[:,2])/FT,wz,(1. if wz>height+.0366/FT and -45<=ang<=45 else 0.),ang,la,(1. if -45<=la<=45 else 0.)])

@njit(cache=True,parallel=True)
def outcomes(xs,wall,offsets,heights):
    out=np.empty((len(xs),8))
    for i in prange(len(xs)):out[i]=wall_outcome(xs[i],wall,offsets[i],heights[i])
    return out

def summarize(root):
    root=Path(root);wallj=json.loads((root/'wall_trace.json').read_text());wall=np.array(wallj['world_xy_ft']);runs=[root/'no_camera_samples.npz']+sorted((root/'runs').glob('*.npz'));result=[];rng=np.random.default_rng(66623)
    for p in runs:
        if p.stem.startswith('pilot'):continue
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(p.stem.encode()).digest()[:4],'little'))
        z=np.load(p);xs=z['samples'].astype(float);offset=rng.uniform(-3,3,len(xs));heights=rng.uniform(7,9,len(xs));o=outcomes(xs,wall,offset,heights)
        assert np.all(np.isfinite(o))
        hi=outcomes(xs,wall,np.full(len(xs),6.),np.full(len(xs),10.));lo=outcomes(xs,wall,np.full(len(xs),-6.),np.full(len(xs),6.))
        r={'name':p.stem,'n':len(xs),'distance_q05_q10_q50_q90_q95_ft':np.quantile(o[:,0],[.05,.1,.5,.9,.95]).tolist(),'fair_wall_clearance_probability':float(np.mean(o[:,4])),'clearance_probability_geometry_sensitivity':[float(np.mean(hi[:,4])),float(np.mean(lo[:,4]))],'fair_landing_fraction':float(np.mean(o[:,7])),'landing_spray_q05_q50_q95':np.quantile(o[:,6],[.05,.5,.95]).tolist(),'flight_time_q05_q50_q95_s':np.quantile(o[:,1],[.05,.5,.95]).tolist(),'parameter_q05_q50_q95':{name:np.quantile(xs[:,i],[.05,.5,.95]).tolist() for i,name in enumerate(NAMES)}}
        if p.parent.name=='runs':
            meta=json.loads(p.with_suffix('.json').read_text());r['settings']=meta['settings'];r['sampler_seconds']=meta['seconds'];r['log_normalizing_estimate']=meta['log_normalizing_estimate_without_common_gaussian_constants'];r['impact_height_q05_q50_q95_ft']=np.quantile(z['values'][:,3],[.05,.5,.95]).tolist();r['impact_horizontal_q05_q50_q95_ft']=np.quantile(z['values'][:,4],[.05,.5,.95]).tolist()
        (root/'outcomes').mkdir(exist_ok=True)
        np.savez_compressed(root/'outcomes'/(p.stem+'.npz'),outcomes=o)
        result.append(r);print(p.stem, np.round(r['distance_q05_q10_q50_q90_q95_ft'],2).tolist(),'wall',round(r['fair_wall_clearance_probability'],4),flush=True)
    (root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'data/reconstruction/uncertainty_model');a=ap.parse_args();set_num_threads(4);summarize(a.root)
