"""Map the interior of the finite-radius struck-member tube consistently.

For fixed launch-frame flight parameters, rotate the flight around vertical.
Find the connected bearing interval that intersects the observed finite member.
Map its fractional bearing to the new interval, adding the exact width-ratio
Jacobian. This corrects the support loss of the earlier centerline-only shear.
No target, observations, priors, or finite-radius collision rules are changed.
"""
import numpy as np
from numba import njit,prange
from measured_flight_model import old

@njit(cache=True)
def margin(path,delta,curve,radius):
    c=np.cos(delta*np.pi/180);s=np.sin(delta*np.pi/180)
    minimum=1e30;best_station=-1.;n=len(curve)-1
    zlo=np.min(curve[:,2])-radius;zhi=np.max(curve[:,2])+radius
    ex=curve[-1,0]-curve[0,0];ey=curve[-1,1]-curve[0,1];L2=ex*ex+ey*ey
    for k in range(len(path)-1):
        if min(path[k,2],path[k+1,2])>zhi or max(path[k,2],path[k+1,2])<zlo:continue
        px=c*path[k,0]+s*path[k,1];py=-s*path[k,0]+c*path[k,1];pz=path[k,2]
        wx=c*(path[k+1,0]-path[k,0])+s*(path[k+1,1]-path[k,1]);wy=-s*(path[k+1,0]-path[k,0])+c*(path[k+1,1]-path[k,1]);wz=path[k+1,2]-pz
        f0=((px-curve[0,0])*ex+(py-curve[0,1])*ey)/L2
        f1=((px+wx-curve[0,0])*ex+(py+wy-curve[0,1])*ey)/L2
        i0=max(0,int(np.floor((min(f0,f1)-radius/np.sqrt(L2))*n))-1);i1=min(n,int(np.floor((max(f0,f1)+radius/np.sqrt(L2))*n))+2)
        for j in range(i0,i1):
            vx=curve[j+1,0]-curve[j,0];vy=curve[j+1,1]-curve[j,1];vz=curve[j+1,2]-curve[j,2]
            qx=px-curve[j,0];qy=py-curve[j,1];qz=pz-curve[j,2]
            vv=vx*vx+vy*vy+vz*vz;wv=wx*vx+wy*vy+wz*vz;qv=qx*vx+qy*vy+qz*vz
            aa=wx*wx+wy*wy+wz*wz-wv*wv/vv;dd=wx*qx+wy*qy+wz*qz-wv*qv/vv
            f=max(0.,min(1.,-dd/max(aa,1e-30)));t=(qv+f*wv)/vv
            if t<0 or t>1:continue
            dx=qx+f*wx-t*vx;dy=qy+f*wy-t*vy;dz=qz+f*wz-t*vz;dist=dx*dx+dy*dy+dz*dz
            if dist<minimum:minimum=dist;best_station=(j+t)/n
    return minimum-radius*radius,best_station

@njit(cache=True)
def bounds(path,center,curve,radius):
    m,station=margin(path,center,curve,radius)
    if m>=0:return np.nan,np.nan
    result=np.empty(2)
    for side in range(2):
        sign=-1. if side==0 else 1.;step=.1;inside=center;outside=center+sign*step
        for k in range(10):
            if margin(path,outside,curve,radius)[0]>=0:break
            step*=2;outside=center+sign*step
        if margin(path,outside,curve,radius)[0]<0:return np.nan,np.nan
        for k in range(24):
            mid=(inside+outside)/2
            if margin(path,mid,curve,radius)[0]<0:inside=mid
            else:outside=mid
        result[side]=(inside+outside)/2
    return result[0],result[1]

@njit(cache=True,parallel=True)
def map_tubes(base_x,new_x,base_center,new_center,base_curve,new_curve,radius):
    out=new_x.copy();logjac=np.full(len(out),-np.inf);stats=np.full((len(out),5),np.nan)
    for i in prange(len(out)):
        y,_,_=old.integrate(base_x[i],.01);yn,_,_=old.integrate(new_x[i],.01)
        a,b=bounds(y[:,:3]/old.FT,base_center[i]-base_x[i,0],base_curve,radius)
        c,d=bounds(yn[:,:3]/old.FT,new_center[i]-new_x[i,0],new_curve,radius)
        if not (np.isfinite(a) and np.isfinite(c)) or b<=a or d<=c:continue
        fraction=-a/(b-a)
        if fraction<-.000001 or fraction>1.000001:continue
        delta=c+fraction*(d-c);angle=delta*np.pi/180;co=np.cos(angle);si=np.sin(angle)
        out[i,0]+=delta;out[i,8]=co*new_x[i,8]+si*new_x[i,9];out[i,9]=-si*new_x[i,8]+co*new_x[i,9]
        logjac[i]=np.log((d-c)/(b-a));stats[i]=np.array([b-a,d-c,fraction,delta,logjac[i]])
    return out,logjac,stats

def curve_for(model):
    return model.curves[0] if hasattr(model,'curves') else model.xyz[0]

@njit(cache=True,parallel=True)
def source_bounds(xs,centers,curve,radius):
    bb=np.empty((len(xs),2))
    for i in prange(len(xs)):
        y,_,_=old.integrate(xs[i],.01);bb[i]=bounds(y[:,:3]/old.FT,centers[i]-xs[i,0],curve,radius)
    return bb

@njit(cache=True,parallel=True)
def map_cached(new_x,new_center,base_bounds,new_curve,radius):
    out=new_x.copy();logjac=np.full(len(out),-np.inf);stats=np.full((len(out),5),np.nan)
    for i in prange(len(out)):
        yn,_,_=old.integrate(new_x[i],.01);a,b=base_bounds[i]
        c,d=bounds(yn[:,:3]/old.FT,new_center[i]-new_x[i,0],new_curve,radius)
        if not (np.isfinite(a) and np.isfinite(c)) or b<=a or d<=c:continue
        fraction=-a/(b-a)
        if fraction<-.000001 or fraction>1.000001:continue
        delta=c+fraction*(d-c);angle=delta*np.pi/180;co=np.cos(angle);si=np.sin(angle)
        out[i,0]+=delta;out[i,8]=co*new_x[i,8]+si*new_x[i,9];out[i,9]=-si*new_x[i,8]+co*new_x[i,9]
        logjac[i]=np.log((d-c)/(b-a));stats[i]=np.array([b-a,d-c,fraction,delta,logjac[i]])
    return out,logjac,stats
