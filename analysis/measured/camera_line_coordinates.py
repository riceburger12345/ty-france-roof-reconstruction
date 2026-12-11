"""Unit-Jacobian orientation shear around an analytically aligned cable line."""
import numpy as np
from numba import njit,prange
from marginal_flight_model import pack as contact_pack,unpack as contact_unpack,old

@njit(cache=True)
def reference(x,xyz,lines,lg,f2):
    C=x[18:21];a=xyz[0,0]-C;b=xyz[0,1]-C;n=np.cross(a,b);n/=np.sqrt(n@n)
    target=.5*(a+b);yaw=x[22]*np.pi/180;approx=np.arctan2(target[2],np.sqrt(target[0]**2+target[1]**2))
    R=old.look_rotation(x[22],approx*180/np.pi,0.)
    if R[1]@n<0:n=-n
    z=(x[21]-lg[0])/(lg[-1]-lg[0])*(len(lg)-1);gi=min(max(int(z),0),len(lg)-2);fr=z-gi;f=(1-fr)*f2[gi,-1]+fr*f2[gi+1,-1]
    slope=lines[0,0];nc=np.array([-slope*f,f,540.-slope*360.-lines[0,1]]);nc/=np.sqrt(nc@nc)
    h=n[0]*np.sin(yaw)+n[1]*np.cos(yaw);q=np.sqrt(h*h+n[2]*n[2]);phi=np.arctan2(n[2],h)
    ang=np.arccos(min(1.,max(-1.,nc[2]/max(q,1e-15))));e1=phi+ang;e2=phi-ang
    e1=(e1+np.pi)%(2*np.pi)-np.pi;e2=(e2+np.pi)%(2*np.pi)-np.pi;e=e1 if abs(e1-approx)<abs(e2-approx) else e2
    right=np.array([np.cos(yaw),-np.sin(yaw),0.]);up=np.array([-np.sin(e)*np.sin(yaw),-np.sin(e)*np.cos(yaw),np.cos(e)])
    nr=right@n;nu=up@n;roll=np.arctan2(nc[0]*nu+nc[1]*nr,nc[0]*nr-nc[1]*nu)
    return e*180/np.pi,roll*180/np.pi

@njit(cache=True,parallel=True)
def replace_pack(u,xs,xyz,lines,lg,f2):
    for i in prange(len(xs)):
        e,r=reference(xs[i],xyz,lines,lg,f2);u[i,23]=xs[i,23]-e;u[i,24]=xs[i,24]-r
    return u

@njit(cache=True,parallel=True)
def replace_unpack(xs,u,xyz,lines,lg,f2):
    for i in prange(len(xs)):
        e,r=reference(xs[i],xyz,lines,lg,f2);xs[i,23]=u[i,23]+e;xs[i,24]=u[i,24]+r
    return xs

def pack(xs,model):return replace_pack(contact_pack(xs,model.xyz),xs,model.xyz,model.lines,model.args[11],model.args[13])
def unpack(u,model):return replace_unpack(contact_unpack(u,model.xyz),u,model.xyz,model.lines,model.args[11],model.args[13])
