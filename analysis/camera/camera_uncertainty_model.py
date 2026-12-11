"""Conditional Bayesian camera-assisted flight model.

All numerical priors are explicit analysis assumptions, not measured error bars.
This adds a new inference branch and never overwrites annotation/calibration files.
Numba accelerates an RK4 implementation independently checked against saved physics.
"""
from pathlib import Path
import json
import numpy as np
from numba import njit, prange

FT=.3048
# Normal priors within broad support, all other coordinates uniform on support.
NAMES=['spray_deg','backspin_rpm','vertical_spin_rpm','drag_scale','ev_mph','launch_deg','density_kg_m3','log_lift_scale','wind_x_m_s','wind_y_m_s','launch_height_m','impact_time_s','clock1_a','clock1_b','clock1_c','clock2_a','clock2_b','clock2_c','camera2_x_ft','camera2_y_ft','camera2_z_ft','log_camera2_focal_at_frame959','camera2_yaw_deg','camera2_elevation_deg','camera2_roll_deg','bat1_bracket_fraction','impact1_bracket_fraction','bat2_bracket_fraction','impact2_bracket_fraction']
LOW=np.array([-60,0,-4000,.55,103,45,1.05,np.log(.6),-5,-5,.5,1.5,-2,-2,-2,-2,-2,-2,200.509,190.929,0,np.log(1500),-180,0,-45,0,0,0,0.])
HIGH=np.array([-15,5500,4000,1.7,108,53,1.3,np.log(1.5),5,5,1.3,6.5,2,2,2,2,2,2,300.509,290.929,120,np.log(12000),0,85,45,1,1,1,1.])
NORMAL_INDEX=np.array([2,4,5,6,7,8,9,12,13,14,15,16,17,24])
NORMAL_MEAN=np.array([0,105.3,49,1.2,0,0,0,0,0,0,0,0,0,0.])
NORMAL_SD=np.array([1500,.5,1,.04,.15,1.5,1.5,.5,.5,.5,.5,.5,.5,10.])
# Orthonormal contrasts: exchangeable zero-sum log replay-rate increments.
HELMERT=np.array([[1/np.sqrt(2),1/np.sqrt(6),1/np.sqrt(12)],[-1/np.sqrt(2),1/np.sqrt(6),1/np.sqrt(12)],[0,-2/np.sqrt(6),1/np.sqrt(12)],[0,0,-3/np.sqrt(12)]])

@njit(cache=True)
def base_logprior(x):
    for j in range(len(x)):
        if x[j]<LOW[j] or x[j]>HIGH[j]:return -np.inf
    val=0.
    for k in range(len(NORMAL_INDEX)):
        val-=.5*((x[NORMAL_INDEX[k]]-NORMAL_MEAN[k])/NORMAL_SD[k])**2
    return val

def draw_prior(rng,n):
    x=rng.uniform(LOW,HIGH,(n,len(LOW)))
    for k,j in enumerate(NORMAL_INDEX):
        xx=rng.normal(NORMAL_MEAN[k],NORMAL_SD[k],n)
        bad=(xx<LOW[j])|(xx>HIGH[j])
        while np.any(bad):
            xx[bad]=rng.normal(NORMAL_MEAN[k],NORMAL_SD[k],np.sum(bad));bad=(xx<LOW[j])|(xx>HIGH[j])
        x[:,j]=xx
    return x

@njit(cache=True)
def acceleration(v,omega,k,cd,lift,wx,wy):
    vx,vy,vz=v[0]-wx,v[1]-wy,v[2];s=np.sqrt(vx*vx+vy*vy+vz*vz)
    cx=omega[1]*vz-omega[2]*vy;cy=omega[2]*vx-omega[0]*vz;cz=omega[0]*vy-omega[1]*vx
    cross=np.sqrt(cx*cx+cy*cy+cz*cz);trans=cross/max(s,1e-10);spin=.0366*trans/max(s,1e-10)
    cl=lift*1.120*spin/(.583+2.333*spin);mag=k*cl*s*s/max(cross,1e-10);drag=k*cd*s
    return np.array([-drag*vx+mag*cx,-drag*vy+mag*cy,-9.80665-drag*vz+mag*cz])

@njit(cache=True)
def integrate(x,dt=.04):
    a=x[0]*np.pi/180;e=x[5]*np.pi/180;speed=x[4]*.44704
    omega=np.array([x[1]*np.cos(a),-x[1]*np.sin(a),x[2]])*(2*np.pi/60)
    k=.5*x[6]*np.pi*.0366**2/.1425;cd=(.297+.0292*np.sqrt(x[1]**2+x[2]**2)/1000)*x[3];lift=np.exp(x[7])
    nmax=int(13/dt)+2;y=np.zeros((nmax,6));y[0,2]=x[10];y[0,3]=speed*np.cos(e)*np.sin(a);y[0,4]=speed*np.cos(e)*np.cos(a);y[0,5]=speed*np.sin(e)
    for i in range(1,nmax):
        prev=y[i-1];v=prev[3:];a1=acceleration(v,omega,k,cd,lift,x[8],x[9]);v2=v+.5*dt*a1;a2=acceleration(v2,omega,k,cd,lift,x[8],x[9]);v3=v+.5*dt*a2;a3=acceleration(v3,omega,k,cd,lift,x[8],x[9]);v4=v+dt*a3;a4=acceleration(v4,omega,k,cd,lift,x[8],x[9]);
        y[i,:3]=prev[:3]+dt*(v+2*v2+2*v3+v4)/6;y[i,3:]=v+dt*(a1+2*a2+2*a3+a4)/6
        if y[i,2]<=0:
            fr=prev[2]/(prev[2]-y[i,2]);last=prev+fr*(y[i]-prev);ground=(i-1+fr)*dt;dist=np.sqrt(last[0]**2+last[1]**2)/FT
            return y[:i+1],ground,dist
    return y,13.,np.nan

@njit(cache=True)
def interp_state(y,t,dt=.04):
    q=t/dt;i=int(q);f=q-i
    if i>=len(y)-1:return y[-1].copy()
    return (1-f)*y[i]+f*y[i+1]

@njit(cache=True)
def warp(u,coeff):
    logs=HELMERT@coeff;delta=np.exp(logs);delta/=np.sum(delta)
    if u<=0:return 0.
    if u>=1:return 1.
    j=int(u*4);ans=0.
    for k in range(j):ans+=delta[k]
    return ans+(u*4-j)*delta[j]

@njit(cache=True)
def look_rotation(yaw,elev,roll):
    a=yaw*np.pi/180;e=elev*np.pi/180;r=roll*np.pi/180
    right=np.array([np.cos(a),-np.sin(a),0.]);forward=np.array([np.cos(e)*np.sin(a),np.cos(e)*np.cos(a),np.sin(e)]);up=np.array([-np.sin(e)*np.sin(a),-np.sin(e)*np.cos(a),np.cos(e)])
    R=np.empty((3,3));R[0]=np.cos(r)*right+np.sin(r)*up;R[1]=np.sin(r)*right-np.cos(r)*up;R[2]=forward;return R

@njit(cache=True)
def quad2(errors,precision):
    if precision.shape[0]==errors.size:
        z=errors.ravel();return z@(precision@z)
    return np.sum(errors*(precision@errors))

@njit(cache=True)
def logadd(vals):
    m=np.max(vals)
    if not np.isfinite(m):return -np.inf
    return m+np.log(np.sum(np.exp(vals-m)))

class Model:
    def __init__(self,root,first_ind=5.,first_sys=8.,second_ind=12.,second_sys=40.,clearance_low=165.,clearance_high=185.,use_second=True,propagated_motion=False,motion_scale=1.):
        self.root=Path(root);d=np.load(self.root/'inputs.npz');self.data={k:d[k] for k in d.files};self.settings=dict(first_ind=first_ind,first_sys=first_sys,second_ind=second_ind,second_sys=second_sys,clearance_low=clearance_low,clearance_high=clearance_high,use_second=use_second,propagated_motion=propagated_motion,motion_scale=motion_scale)
        p1=d['pts1'];p2=d['pts2'];u1=(p1-p1[0])/(p1[-1]-p1[0]);u2=(p2-p2[0])/(p2[-1]-p2[0])
        self.cov1=first_ind**2*np.eye(len(p1))+first_sys**2*np.exp(-.5*((u1[:,None]-u1[None,:])/.25)**2)
        # Correlated manual registration / projective model discrepancy, not37 independent calibrations.
        self.cov2=second_ind**2*np.eye(len(p2))+second_sys**2*np.exp(-.5*((u2[:,None]-u2[None,:])/.20)**2)
        if propagated_motion:
            propagated=np.load(self.root/'manual_motion_covariance.npz')['covariance']
            self.cov2=np.kron(self.cov2,np.eye(2))+motion_scale**2*propagated
        self.prec1=np.linalg.inv(self.cov1);self.prec2=np.linalg.inv(self.cov2)
        self.const1=-np.linalg.slogdet(self.cov1)[1]-len(p1)*np.log(2*np.pi);self.const2=-np.linalg.slogdet(self.cov2)[1]-len(p2)*np.log(2*np.pi)
        self.density=np.load(self.root/'distance_density.npz') if (self.root/'distance_density.npz').exists() else None
        self.args=(d['pts1'],d['xy1'],d['R1'],d['C1'],d['focal1'],d['pp1'],d['k1'],np.log(d['camera_weights']),self.prec1,d['pts2'],d['xy2'],d['logf2_grid'],d['R2_rel'],d['focal2'],self.prec2,clearance_low,clearance_high,float(use_second))
    def evaluate(self,x):
        dens=self.density
        return batch_evaluate(np.atleast_2d(x),dens['grid'],dens['log_ratio'],*self.args)
    def predict(self,x):return predictions(np.array(x),*self.args)

@njit(cache=True)
def predictions(x,pts1,xy1,R1,C1,f1,pp1,k1,logcw,P1,pts2,xy2,lg,R2,f2,P2,clo,chi,use2):
    y,ground,dist=integrate(x);T=x[11]
    # Bracket coordinates stay exactly within the user's saved event intervals.
    b1=.725056+x[25]*(.742411-.725056);e1=6.2284+x[26]*(6.243711-6.2284)
    b2=14.300589+x[27]*(14.317467-14.300589);e2=20.798544+x[28]*(20.815367-20.798544)
    t1=np.empty(len(pts1));t2=np.empty(len(pts2));xyz1=np.empty((len(t1),3));xyz2=np.empty((len(t2),3))
    for i in range(len(t1)):
        t1[i]=T*warp((pts1[i]-b1)/(e1-b1),x[12:15]);xyz1[i]=interp_state(y,t1[i])[:3]
    for i in range(len(t2)):
        t2[i]=T*warp((pts2[i]-b2)/(e2-b2),x[15:18]);xyz2[i]=interp_state(y,t2[i])[:3]
    pixel1=np.empty((len(C1),len(t1),2));pixel2=np.empty((len(t2),2));valid=T<ground
    for m in range(len(C1)):
        for i in range(len(t1)):
            q=R1[m,i]@(xyz1[i]-C1[m]);depth=q[2]
            if depth<=0:valid=False;depth=1e-9
            p=q[:2]/depth;p=p*(1+k1[m]*np.sum(p*p))*f1[m,i]+pp1[m];pixel1[m,i]=p
    z=(x[21]-lg[0])/(lg[-1]-lg[0])*(len(lg)-1);gi=min(max(int(z),0),len(lg)-2);fr=z-gi;Rref=look_rotation(x[22],x[23],x[24]);C=x[18:21]*FT
    for i in range(len(t2)):
        Rrel=(1-fr)*R2[gi,i]+fr*R2[gi+1,i];f=(1-fr)*f2[gi,i]+fr*f2[gi+1,i];q=Rrel@Rref@(xyz2[i]-C);depth=q[2]
        if depth<=0:
            if use2>0:valid=False
            depth=1e-9
        pixel2[i]=q[:2]/depth*f+np.array([960.,540.])
    impact=interp_state(y,T)
    return pixel1,pixel2,t1,t2,impact,dist,ground,valid

@njit(cache=True)
def evaluate_one(x,grid,ratio,pts1,xy1,R1,C1,f1,pp1,k1,logcw,P1,pts2,xy2,lg,R2,f2,P2,clo,chi,use2):
    bp=base_logprior(x)
    if not np.isfinite(bp):return np.array([-np.inf,-np.inf,np.nan,np.nan,np.nan,np.nan])
    pix1,pix2,t1,t2,impact,dist,ground,valid=predictions(x,pts1,xy1,R1,C1,f1,pp1,k1,logcw,P1,pts2,xy2,lg,R2,f2,P2,clo,chi,use2)
    bp+=np.interp(dist,grid,ratio)
    height=impact[2]/FT;rad=np.sqrt(impact[0]**2+impact[1]**2)/FT
    # Independent clearance bound on candidate roof members, never impact_z=175.
    roof=(1. if height>=clo else 0.) if chi<=clo else min(1.,max(0.,(height-clo)/(chi-clo)))
    if not valid or height>330 or rad>600 or roof<=0:
        return np.array([bp,-np.inf,dist,height,rad,np.nan])
    ll1=np.empty(len(C1))
    for m in range(len(C1)):
        ll1[m]=-.5*quad2(pix1[m]-xy1,P1)+logcw[m]
    ll=logadd(ll1)+np.log(roof)
    ll2=-.5*quad2(pix2-xy2,P2)
    if use2>0:ll+=ll2
    return np.array([bp,ll,dist,height,rad,ll2])

@njit(cache=True,parallel=True)
def batch_evaluate(xs,grid,ratio,pts1,xy1,R1,C1,f1,pp1,k1,logcw,P1,pts2,xy2,lg,R2,f2,P2,clo,chi,use2):
    out=np.empty((len(xs),6))
    for i in prange(len(xs)):
        out[i]=evaluate_one(xs[i],grid,ratio,pts1,xy1,R1,C1,f1,pp1,k1,logcw,P1,pts2,xy2,lg,R2,f2,P2,clo,chi,use2)
    return out

@njit(cache=True,parallel=True)
def distances(xs):
    out=np.empty(len(xs))
    for i in prange(len(xs)):
        y,t,d=integrate(xs[i]);out[i]=d
    return out
