"""Independent segment intersection and deterministic existing wall marginal."""
import json
import numpy as np
from numba import njit,prange,set_num_threads
from record_geometry import ROOT,DATA
from measured_flight_model import old
from summarize_camera_uncertainty import outcomes

@njit(cache=True)
def cross(a,b): return a[0]*b[1]-a[1]*b[0]

@njit(cache=True)
def crossing(path,ground,wall,offset,dt):
    earliest=1e30;z=-1000.;angle=99.;scale=1+offset/360.
    for j in range(len(wall)-1):
        a=wall[j]*old.FT*scale;b=wall[j+1]*old.FT*scale;e=b-a
        outward=np.array([-e[1],e[0]])
        if outward@((a+b)*.5)<0:outward=-outward
        for k in range(len(path)-1):
            if k*dt>=min(earliest,ground):break
            p=path[k,:2];w=path[k+1,:2]-p;det=cross(w,e)
            if abs(det)<1e-15 or w@outward<=0:continue
            t=cross(a-p,e)/det;u=cross(a-p,w)/det
            tc=(k+t)*dt
            if 0<=t<=1 and 0<=u<=1 and tc<ground and tc<earliest:
                pos=path[k,:3]+t*(path[k+1,:3]-path[k,:3]);earliest=tc
                z=pos[2]/old.FT;angle=np.arctan2(pos[0],pos[1])*180/np.pi
    return z,angle

@njit(cache=True)
def crossing_fast(path,ground,wall,offset,dt):
    """Same intersection with a safe bounding-box screen and scalar arithmetic."""
    earliest=1e30;z=-1000.;angle=99.;scale=(1+offset/360.)*old.FT
    xmin=np.min(path[:,0]);xmax=np.max(path[:,0]);ymin=np.min(path[:,1]);ymax=np.max(path[:,1])
    for j in range(len(wall)-1):
        ax=wall[j,0]*scale;ay=wall[j,1]*scale;bx=wall[j+1,0]*scale;by=wall[j+1,1]*scale
        if max(ax,bx)<xmin or min(ax,bx)>xmax or max(ay,by)<ymin or min(ay,by)>ymax:continue
        ex=bx-ax;ey=by-ay;nx=-ey;ny=ex
        if nx*(ax+bx)+ny*(ay+by)<0:nx=-nx;ny=-ny
        for k in range(len(path)-1):
            if k*dt>=min(earliest,ground):break
            px=path[k,0];py=path[k,1];wx=path[k+1,0]-px;wy=path[k+1,1]-py;det=wx*ey-wy*ex
            if abs(det)<1e-15 or wx*nx+wy*ny<=0:continue
            t=((ax-px)*ey-(ay-py)*ex)/det;u=((ax-px)*wy-(ay-py)*wx)/det;tc=(k+t)*dt
            if 0<=t<=1 and 0<=u<=1 and tc<ground and tc<earliest:
                earliest=tc;z=(path[k,2]+t*(path[k+1,2]-path[k,2]))/old.FT;angle=np.arctan2(px+t*wx,py+t*wy)*180/np.pi
    return z,angle

@njit(cache=True,parallel=True)
def marginal_outcomes(xs,wall,offsets,weights,dt=.04):
    out=np.empty((len(xs),5))
    for i in prange(len(xs)):
        y,ground,dist=old.integrate(xs[i],dt);p=0.
        for j in range(len(offsets)):
            z,a=crossing_fast(y,ground,wall,offsets[j],dt)
            if -45<=a<=45:p+=weights[j]*min(1.,max(0.,(z-.0366/old.FT-7.)/2.))
        land=old.interp_state(y,ground,dt);angle=np.arctan2(land[0],land[1])*180/np.pi
        out[i]=np.array([dist,p,angle,ground,1. if -45<=angle<=45 else 0.])
    return out

@njit(cache=True,parallel=True)
def fixed_outcomes(xs,wall,offsets,heights):
    out=np.empty((len(xs),3))
    for i in prange(len(xs)):
        y,ground,dist=old.integrate(xs[i]);z,a=crossing(y,ground,wall,offsets[i],.04)
        out[i]=np.array([z,a,1. if z>heights[i]+.0366/old.FT and -45<=a<=45 else 0.])
    return out

def quadrature(n=41):
    x,w=np.polynomial.legendre.leggauss(n);return x*3,w/2

def main():
    set_num_threads(4);dest=ROOT/'results/sampling_followup';dest.mkdir(exist_ok=True)
    wall=np.array(json.loads((DATA/'uncertainty_model/wall_trace.json').read_text())['world_xy_ft'])
    runs={'primary':ROOT/'results/inference_primary_extended/runs/first_contact_202610179.npz','repeat':ROOT/'results/inference_repeat_extended/runs/first_contact_202610182.npz'}
    report={'wall_prior_unchanged':'radial offset Uniform(-3,3) ft, height Uniform(7,9) ft','runs':{}}
    for name,p in runs.items():
        x=np.load(p)['samples'];rng=np.random.default_rng(66623);off=rng.uniform(-3,3,len(x));h=rng.uniform(7,9,len(x))
        a=outcomes(x,wall,off,h);b=fixed_outcomes(x,wall,off,h)
        c=marginal_outcomes(x,wall,*quadrature(41));d=marginal_outcomes(x,wall,*quadrature(81))
        fine=marginal_outcomes(x,wall,*quadrature(81),dt=.02)
        rec={'n':len(x),'original_probability':float(a[:,4].mean()),'independent_probability':float(b[:,2].mean()),'decision_disagreements':int(np.count_nonzero(a[:,4]!=b[:,2])),'max_height_difference_ft':float(np.max(abs(a[:,3]-b[:,0]))),'max_angle_difference_deg':float(np.max(abs(a[:,5]-b[:,1]))),'marginal_wall_probability_41':float(c[:,1].mean()),'marginal_wall_probability_81':float(d[:,1].mean()),'finer_dt_probability':float(fine[:,1].mean()),'fair_landing_fraction':float(d[:,4].mean()),'landing_angle_q05_q50_q95':np.quantile(d[:,2],[.05,.5,.95]).tolist()}
        report['runs'][name]=rec;np.savez_compressed(dest/(name+'_wall_audit.npz'),marginal_outcomes=d,original_outcomes=a,independent_fixed=b,finer_dt=fine)
        print(name,json.dumps(rec),flush=True)
    (dest/'wall_audit.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
