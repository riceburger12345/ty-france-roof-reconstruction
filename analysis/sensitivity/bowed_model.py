"""Hypothetical inter-hanger bow; no claim of measured/physical sag.

All four 3BL strands receive z(s) -= a*4*s*(1-s), with their H2/H3 endpoints
fixed. Existing six saddle controls and first-view camera stay unchanged.
The four preserved line summaries are compared to least-squares summaries of
the projected curves over the original accepted trace x coordinates. No new
clicks or pixel observations are added. Camera nuisance parameters remain free.
"""
import json
import numpy as np
from numba import njit,prange
from bootstrap import MEASURED
from marginal_flight_model import MarginalModel
from measured_flight_model import base_logprior,old,LOW,HIGH

@njit(cache=True)
def contact(path,dt,curves,radius):
    n=curves.shape[1]-1;axis=curves[0,-1]-curves[0,0];axis[2]=0
    L=np.sqrt(axis@axis);axis/=L;best=1e30;member=-1
    lo=np.empty(3);hi=np.empty(3)
    for d in range(3):lo[d]=np.min(curves[:,:,d])-radius;hi[d]=np.max(curves[:,:,d])+radius
    for k in range(len(path)-1):
        if k*dt>=best:break
        p0=path[k];p1=path[k+1]
        if np.any(np.minimum(p0,p1)>hi) or np.any(np.maximum(p0,p1)<lo):continue
        for j in range(4):
            ss0=((p0-curves[j,0])@axis)/L;ss1=((p1-curves[j,0])@axis)/L
            i0=max(0,int(np.floor((min(ss0,ss1)-radius/L)*n))-1)
            i1=min(n,int(np.floor((max(ss0,ss1)+radius/L)*n))+2)
            for i in range(i0,i1):
                a=curves[j,i];b=curves[j,i+1];v=b-a;length=np.sqrt(v@v);v/=length
                p=p0-a;w=p1-p0;q=p-v*(p@v);u=w-v*(w@v)
                aa=u@u;bb=2*(u@q);cc=q@q-radius*radius;disc=bb*bb-4*aa*cc
                if aa<=1e-20 or disc<0:continue
                f=(-bb-np.sqrt(disc))/(2*aa)
                if 0<=f<=1 and 0<=(p+f*w)@v<=length:
                    t=(k+f)*dt
                    if t<best:best=t;member=j
    return best,member

@njit(cache=True)
def predicted_lines(x,ends,amp,trace_x,args):
    lg=args[11];f2=args[13];z=(x[21]-lg[0])/(lg[-1]-lg[0])*(len(lg)-1)
    gi=min(max(int(z),0),len(lg)-2);fr=z-gi;f=(1-fr)*f2[gi,-1]+fr*f2[gi+1,-1]
    R=old.look_rotation(x[22],x[23],x[24]);out=np.empty((4,2));curvature=np.zeros(4)
    for j in range(4):
        a=R@(ends[j,0]-x[18:21]);b=R@(ends[j,1]-ends[j,0]-np.array([0.,0.,4*amp]));c=R@np.array([0.,0.,4*amp])
        xs=trace_x[j];count=0;sumx=0.;sumy=0.;sumxx=0.;sumxy=0.;ys=np.empty(len(xs))
        for k in range(len(xs)):
            X=xs[k]
            if not np.isfinite(X):ys[k]=np.nan;continue
            t=(X-960)/f;A=c[0]-t*c[2];B=b[0]-t*b[2];C=a[0]-t*a[2]
            if abs(A)<1e-12:s=-C/B
            else:
                disc=B*B-4*A*C
                if disc<0:return np.full((4,2),np.nan),np.full(4,np.nan)
                # Choose root nearest straight-chord projection; the other
                # parabola branch is outside the measured finite span.
                s1=(-B+np.sqrt(disc))/(2*A);s2=(-B-np.sqrt(disc))/(2*A)
                lin=-C/B;s=s1 if abs(s1-lin)<abs(s2-lin) else s2
            q=a+s*b+s*s*c
            if s<0 or s>1 or q[2]<=0:return np.full((4,2),np.nan),np.full(4,np.nan)
            y=540+f*q[1]/q[2];ys[k]=y;X-=600;count+=1;sumx+=X;sumy+=y;sumxx+=X*X;sumxy+=X*y
        slope=(sumxy-sumx*sumy/count)/(sumxx-sumx*sumx/count);intercept=(sumy-slope*sumx)/count
        out[j,0]=slope;out[j,1]=intercept
        err=0.
        for k in range(len(xs)):
            if np.isfinite(xs[k]):err+=(ys[k]-(intercept+slope*(xs[k]-600)))**2
        curvature[j]=np.sqrt(err/count)
    return out,curvature

@njit(cache=True)
def evaluate_one(x,grid,ratio,curves,ends,amp,trace_x,lines,radius,dt,args):
    xx=x.copy();xx[11]=3.;bp=base_logprior(xx);bad=np.array([-np.inf,-np.inf,np.nan,np.nan,np.nan,np.nan,np.nan])
    if not np.isfinite(bp):return bad
    y,ground,dist=old.integrate(xx,dt);T,j=contact(y[:,:3]/old.FT,dt,curves,radius)
    if j!=0 or T<LOW[11] or T>HIGH[11] or T>=ground:return bad
    xx[11]=T;p1,p2,t1,t2,impact,dist,ground,valid=old.predictions(xx,*args)
    z=impact[2]/old.FT;r=np.sqrt(np.sum(impact[:2]**2))/old.FT
    if not valid or z>330 or r>600:return bad
    bp+=np.interp(dist,grid,ratio);vals=np.empty(len(args[3]))
    for m in range(len(vals)):vals[m]=-.5*old.quad2(p1[m]-args[1],args[8])+args[7][m]
    ll2=-.5*old.quad2(p2-args[10],args[14]);pred,curve=predicted_lines(xx,ends,amp,trace_x,args);lls=0.
    if not np.isfinite(pred).all():return bad
    for j in range(4):
        for X in (100.,1450.):lls-=.5*((pred[j,1]-lines[j,1]+(pred[j,0]-lines[j,0])*(X-600))/3.)**2
    return np.array([bp,old.logadd(vals)+ll2+lls,dist,z,r,ll2,T])

@njit(cache=True,parallel=True)
def batch(xs,grid,ratio,curves,ends,amp,trace_x,lines,radius,dt,args):
    out=np.empty((len(xs),7))
    for i in prange(len(xs)):out[i]=evaluate_one(xs[i],grid,ratio,curves,ends,amp,trace_x,lines,radius,dt,args)
    return out

class BowedModel(MarginalModel):
    def __init__(self,root,dt=.01,subdivisions=64):
        super().__init__(root,dt);z=np.load(self.root/'bow_geometry.npz');self.ends=z['endpoints_ft'];self.amp=float(z['amplitude_ft'])
        s=np.linspace(0,1,subdivisions+1);self.curves=self.ends[:,0,None,:]+s[None,:,None]*(self.ends[:,1]-self.ends[:,0])[:,None,:]
        self.curves[:,:,2]-=self.amp*4*s*(1-s)
        # Tangent at fixed reference s only conditions the invertible proposal
        # coordinates. Actual contact/projection use the complete bowed member.
        ref=.6273062039862006;value=-self.amp*4*ref*(1-ref);slope=-self.amp*4*(1-2*ref)
        self.xyz=self.ends.copy();self.xyz[:,:,2]+=value+slope*(np.array([0.,1.])-ref)
        traces=json.loads((MEASURED/'results/replay_cable_traces.json').read_text())['traces']
        n=max(len(t['x']) for t in traces);self.trace_x=np.full((4,n),np.nan)
        for j,t in enumerate(traces):
            xx=np.array(t['x'])[np.array(t['used'])];self.trace_x[j,:len(xx)]=xx
    def evaluate(self,x):
        return batch(np.atleast_2d(x),self.density['grid'],self.density['log_ratio'],self.curves,self.ends,self.amp,self.trace_x,self.lines,self.radius,self.dt,self.args)

def load_model(root):
    from pathlib import Path
    return BowedModel(root) if (Path(root)/'bow_geometry.npz').exists() else MarginalModel(root)
