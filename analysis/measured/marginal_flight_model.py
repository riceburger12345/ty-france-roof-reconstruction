"""Exact auxiliary-time marginal and unit-Jacobian contact coordinates.

The physical target, observations, priors and geometry are unchanged. The old
normalized auxiliary-time conditional integrates to one. No new timing prior
or contact-surface Jacobian is introduced: collisions still have finite radius.
"""
import numpy as np
from numba import njit, prange
from measured_flight_model import MeasuredModel, base_logprior, first_entry, static_line_loglik, old, LOW, HIGH

@njit(cache=True)
def evaluate_one(x, grid, ratio, xyz, lines, radius, dt, args):
    xx=x.copy(); xx[11]=3.
    bp=base_logprior(xx)
    bad=np.array([-np.inf,-np.inf,np.nan,np.nan,np.nan,np.nan,np.nan])
    if not np.isfinite(bp): return bad
    y,ground,dist=old.integrate(xx,dt)
    T,j=first_entry(y[:,:3]/old.FT,dt,xyz,radius)
    if j!=0 or T<LOW[11] or T>HIGH[11] or T>=ground: return bad
    xx[11]=T
    p1,p2,t1,t2,impact,dist,ground,valid=old.predictions(xx,*args)
    z=impact[2]/old.FT; r=np.sqrt(np.sum(impact[:2]**2))/old.FT
    if not valid or z>330 or r>600: return bad
    bp+=np.interp(dist,grid,ratio)
    vals=np.empty(len(args[3]))
    for m in range(len(vals)): vals[m]=-.5*old.quad2(p1[m]-args[1],args[8])+args[7][m]
    ll2=-.5*old.quad2(p2-args[10],args[14])
    ll=old.logadd(vals)+ll2+static_line_loglik(xx,xyz,lines,args)
    return np.array([bp,ll,dist,z,r,ll2,T])

@njit(cache=True,parallel=True)
def batch(xs,grid,ratio,xyz,lines,radius,dt,args):
    out=np.empty((len(xs),7))
    for i in prange(len(xs)): out[i]=evaluate_one(xs[i],grid,ratio,xyz,lines,radius,dt,args)
    return out

class MarginalModel(MeasuredModel):
    def __init__(self,root,dt=.01):
        super().__init__(root,hard=True,dt=dt)
        self.settings.update(auxiliary_time_analytically_integrated=True, physical_target_unchanged=True)
    def evaluate(self,x):
        return batch(np.atleast_2d(x),self.density['grid'],self.density['log_ratio'],self.xyz,self.lines,self.radius,self.dt,self.args)

@njit(cache=True)
def radial_fraction(p,a,v):
    aa=a[0]*a[0]+a[1]*a[1]; av=a[0]*v[0]+a[1]*v[1]; vv=v[0]*v[0]+v[1]*v[1]
    r2=(p[0]*p[0]+p[1]*p[1])/(old.FT**2)
    disc=av*av-vv*(aa-r2)
    if disc<0: return np.nan
    return (-av-np.sqrt(disc))/vv

@njit(cache=True)
def contact_bearing(z,xyz):
    """A shear reference, not an inferred contact or extra constraint.

    z contains wind in launch coordinates and no launch bearing. The radial
    branch is the one containing this measured segment. Pick the height root
    nearest 3s deterministically. Actual acceptance uses the original cylinders.
    """
    base=z.copy();base[0]=0.;base[11]=3.
    y,ground,dist=old.integrate(base,.04)
    a=xyz[0,0];v=xyz[0,1]-a
    best=1e30; answer=-42.; nearest=1e30
    for k in range(len(y)-1):
        p=y[k,:3];s=radial_fraction(p,a,v)
        if not np.isfinite(s): continue
        f=p[2]/old.FT-(a[2]+s*v[2])
        score=abs(f)+100*max(0.,-s,s-1.)
        if score<nearest and best==1e30:
            nearest=score; ss=max(0.,min(1.,s));q=a+ss*v
            answer=(np.arctan2(q[0],q[1])-np.arctan2(p[0],p[1]))*180/np.pi
        p1=y[k+1,:3];s1=radial_fraction(p1,a,v)
        if not np.isfinite(s1): continue
        f1=p1[2]/old.FT-(a[2]+s1*v[2])
        if f*f1>0: continue
        lo=0.;hi=1.
        for it in range(22):
            mid=.5*(lo+hi);pm=p+mid*(p1-p);sm=radial_fraction(pm,a,v)
            fm=pm[2]/old.FT-(a[2]+sm*v[2])
            if fm*f>0:lo=mid
            else:hi=mid
        fr=.5*(lo+hi);pm=p+fr*(p1-p);sm=radial_fraction(pm,a,v);t=(k+fr)*.04
        if 0<=sm<=1 and abs(t-3.)<best:
            best=abs(t-3.);q=a+sm*v
            answer=(np.arctan2(q[0],q[1])-np.arctan2(pm[0],pm[1]))*180/np.pi
    return answer

@njit(cache=True,parallel=True)
def pack(xs,xyz):
    out=xs.copy();target=np.zeros(3)
    for j in range(len(xyz)):
        target+=xyz[j,0]+xyz[j,1]
    target/=2*len(xyz)
    for i in prange(len(xs)):
        x=xs[i];u=out[i];a=x[0]*np.pi/180;c=np.cos(a);s=np.sin(a)
        u[8]=c*x[8]-s*x[9];u[9]=s*x[8]+c*x[9]
        u[0]=x[0]-contact_bearing(u,xyz);u[11]=3.
        v=target-x[18:21];d=np.sqrt(v@v)
        u[21]-=np.log(d);u[22]-=np.arctan2(v[0],v[1])*180/np.pi
        u[23]-=np.arctan2(v[2],np.sqrt(v[0]**2+v[1]**2))*180/np.pi
    return out

@njit(cache=True,parallel=True)
def unpack(us,xyz):
    out=us.copy();target=np.zeros(3)
    for j in range(len(xyz)):
        target+=xyz[j,0]+xyz[j,1]
    target/=2*len(xyz)
    for i in prange(len(us)):
        u=us[i];x=out[i];bad=False
        for j in (1,2,3,4,5,6,7,10):
            if u[j]<LOW[j] or u[j]>HIGH[j]: bad=True
        if bad:
            x[0]=LOW[0]-1.;continue
        x[0]=u[0]+contact_bearing(u,xyz);a=x[0]*np.pi/180;c=np.cos(a);s=np.sin(a)
        x[8]=c*u[8]+s*u[9];x[9]=-s*u[8]+c*u[9];x[11]=3.
        v=target-x[18:21];d=np.sqrt(v@v)
        x[21]+=np.log(d);x[22]+=np.arctan2(v[0],v[1])*180/np.pi
        x[23]+=np.arctan2(v[2],np.sqrt(v[0]**2+v[1]**2))*180/np.pi
    return out
