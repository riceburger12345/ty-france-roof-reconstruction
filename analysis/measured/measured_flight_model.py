"""Conditional measured-record model; preserves the frozen physical likelihood.

Soft contact is an initialization distribution only. Scientific target is the
first entry into the observed top cable, with time determined by the trajectory.
The x[11] auxiliary coordinate has a normalized conditional density and is
removed from saved scientific samples; it is not an extra timing prior.
"""
import sys,math
from pathlib import Path
import numpy as np
from numba import njit,prange
from record_geometry import PROJECT
sys.path.insert(0,str(PROJECT/'src'))
import camera_uncertainty_model as old

LOW=old.LOW.copy();HIGH=old.HIGH.copy();HIGH[21]=np.log(30000.)

@njit(cache=True)
def base_logprior(x):
    for j in range(len(x)):
        if x[j]<LOW[j] or x[j]>HIGH[j]:return -np.inf
    val=0.
    for k in range(len(old.NORMAL_INDEX)):
        val-=.5*((x[old.NORMAL_INDEX[k]]-old.NORMAL_MEAN[k])/old.NORMAL_SD[k])**2
    return val

def draw_prior(rng,n):
    x=old.draw_prior(rng,n);x[:,21]=rng.uniform(LOW[21],HIGH[21],n);return x

@njit(cache=True)
def first_entry(path_ft,dt,strands,radius):
    best=1e30;member=-1
    for j in range(len(strands)):
        a=strands[j,0];b=strands[j,1];v=b-a;L=np.sqrt(v@v);v/=L
        lo=np.minimum(a,b)-radius;hi=np.maximum(a,b)+radius
        for k in range(len(path_ft)-1):
            if k*dt>=best:break
            p0=path_ft[k];p1=path_ft[k+1]
            if np.any(np.minimum(p0,p1)>hi) or np.any(np.maximum(p0,p1)<lo):continue
            p=p0-a;w=p1-p0;q=p-v*(p@v);u=w-v*(w@v)
            aa=u@u;bb=2*(u@q);cc=q@q-radius*radius
            disc=bb*bb-4*aa*cc
            if aa<=1e-20 or disc<0:continue
            f=(-bb-np.sqrt(disc))/(2*aa)
            if 0<=f<=1:
                along=(p+f*w)@v
                if 0<=along<=L:
                    t=(k+f)*dt
                    if t<best:best=t;member=j
    return best,member

@njit(cache=True)
def segment_distance(p,a,b):
    v=b-a;f=max(0.,min(1.,((p-a)@v)/(v@v)));return np.sqrt(np.sum((p-(a+f*v))**2))

@njit(cache=True)
def static_line_loglik(x,xyz,lines,args,sigma=3.):
    lg=args[11];f2=args[13]
    z=(x[21]-lg[0])/(lg[-1]-lg[0])*(len(lg)-1);gi=min(max(int(z),0),len(lg)-2);fr=z-gi
    f=(1-fr)*f2[gi,-1]+fr*f2[gi+1,-1];R=old.look_rotation(x[22],x[23],x[24]);ll=0.
    for j in range(4):
        q=(xyz[j]-x[18:21])@R.T
        if min(q[:,2])<=0:return -np.inf
        p=q[:,:2]/q[:,2,None]*f+np.array([960.,540.])
        if abs(p[1,0]-p[0,0])<1e-8:return -np.inf
        m=(p[1,1]-p[0,1])/(p[1,0]-p[0,0])
        for xx in (100.,1450.):
            pred=p[0,1]+m*(xx-p[0,0]);observed=lines[j,1]+lines[j,0]*(xx-600.)
            ll-=.5*((pred-observed)/sigma)**2
    return ll

@njit(cache=True)
def evaluate_one(x,grid,ratio,xyz,lines,radius,kernel,hard,dt,aux_sigma,args):
    bp=base_logprior(x);bad=np.array([-np.inf,-np.inf,np.nan,np.nan,np.nan,np.nan,np.nan])
    if not np.isfinite(bp):return bad
    xx=x.copy();extra=0.
    if hard:
        y,ground,dist=old.integrate(x,dt);T,j=first_entry(y[:,:3]/old.FT,dt,xyz,radius)
        if j!=0 or T<LOW[11] or T>HIGH[11] or T>=ground:return bad
        xx[11]=T
        norm=.5*(math.erf((HIGH[11]-T)/(aux_sigma*np.sqrt(2)))-math.erf((LOW[11]-T)/(aux_sigma*np.sqrt(2))))
        extra=-.5*((x[11]-T)/aux_sigma)**2-np.log(aux_sigma*np.sqrt(2*np.pi)*norm)
    p1,p2,t1,t2,impact,dist,ground,valid=old.predictions(xx,*args)
    z=impact[2]/old.FT;r=np.sqrt(np.sum(impact[:2]**2))/old.FT
    if not valid or z>330 or r>600:return bad
    if not hard:
        miss=segment_distance(impact[:3]/old.FT,xyz[0,0],xyz[0,1])-radius
        extra=-.5*(miss/kernel)**2
    bp+=np.interp(dist,grid,ratio)
    vals=np.empty(len(args[3]))
    for m in range(len(vals)):vals[m]=-.5*old.quad2(p1[m]-args[1],args[8])+args[7][m]
    ll2=-.5*old.quad2(p2-args[10],args[14])
    ll=old.logadd(vals)+ll2+extra+static_line_loglik(xx,xyz,lines,args)
    return np.array([bp,ll,dist,z,r,ll2,xx[11]])

@njit(cache=True,parallel=True)
def batch(xs,grid,ratio,xyz,lines,radius,kernel,hard,dt,aux_sigma,args):
    out=np.empty((len(xs),7))
    for i in prange(len(xs)):out[i]=evaluate_one(xs[i],grid,ratio,xyz,lines,radius,kernel,hard,dt,aux_sigma,args)
    return out

class MeasuredModel(old.Model):
    def __init__(self,root,hard=False,kernel=.125,dt=.01,aux_sigma=.005):
        super().__init__(root,clearance_low=0.,clearance_high=0.,propagated_motion=True)
        s=np.load(self.root/'structural_inputs.npz');self.xyz=s['strands_ft'];self.lines=s['line_slope_y600'];self.radius=float(s['ball_radius_ft']+s['cable_radius_ft']);self.hard=hard;self.kernel=kernel;self.dt=dt;self.aux_sigma=aux_sigma
        self.settings.update(measured_record_geometry=True,first_contact=hard,soft_kernel_only_for_initialization=kernel,contact_integration_dt=dt,auxiliary_time_sd=aux_sigma,nominal_cable_diameter_inches=4,profile_offset_ft=float(s['profile_offset_ft']),observed_contact_strand=0,scientific_status='conditional_pending_validation')
    def evaluate(self,x):
        return batch(np.atleast_2d(x),self.density['grid'],self.density['log_ratio'],self.xyz,self.lines,self.radius,self.kernel,self.hard,self.dt,self.aux_sigma,self.args)

