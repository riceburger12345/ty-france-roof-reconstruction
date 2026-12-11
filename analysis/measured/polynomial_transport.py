"""Fixed triangular quadratic shears, each with exactly unit Jacobian.

Regression predicts proposal coordinates only, never observations. Subtracting
a function of earlier original coordinates is bijective with determinant one.
"""
import numpy as np
from numba import njit,prange
ORDER=np.r_[25:29,1:11,0,18:25,12:18]

@njit(cache=True)
def predict(prefix,n,coef):
    val=coef[0];k=1
    for i in range(n):val+=coef[k]*prefix[i];k+=1
    for i in range(n):
        for j in range(i,n):val+=coef[k]*prefix[i]*prefix[j];k+=1
    return val

@njit(cache=True,parallel=True)
def forward(u,center,scale,coefs):
    out=u.copy()
    for k in prange(len(u)):
        z=(u[k,ORDER]-center)/scale
        for j in range(len(ORDER)):
            out[k,ORDER[j]]=u[k,ORDER[j]]-scale[j]*predict(z,j,coefs[j])
    return out

@njit(cache=True,parallel=True)
def inverse(v,center,scale,coefs):
    out=v.copy()
    for k in prange(len(v)):
        z=np.zeros(len(ORDER))
        for j in range(len(ORDER)):
            out[k,ORDER[j]]=v[k,ORDER[j]]+scale[j]*predict(z,j,coefs[j]);z[j]=(out[k,ORDER[j]]-center[j])/scale[j]
    return out

class Transport:
    def __init__(self,path):
        d=np.load(path);self.center=d['center'];self.scale=d['scale'];self.coefs=d['coefs']
    def forward(self,u):return forward(u,self.center,self.scale,self.coefs)
    def inverse(self,v):return inverse(v,self.center,self.scale,self.coefs)

def fit_transport(u,path):
    center=u[:,ORDER].mean(axis=0);scale=u[:,ORDER].std(axis=0);z=(u[:,ORDER]-center)/scale;n=len(z);coefs=np.zeros((28,407));scores=[]
    for j in range(28):
        if j<4:continue
        features=[np.ones(n)]+[z[:,i] for i in range(j)]+[z[:,i]*z[:,k] for i in range(j) for k in range(i,j)]
        X=np.array(features).T
        ridge=np.ones(X.shape[1])*.005*n;ridge[0]=1e-6;ridge[1:1+j]=.001*n
        beta=np.linalg.solve(X.T@X+np.diag(ridge),X.T@z[:,j]);coefs[j,:len(beta)]=beta
        scores.append([int(ORDER[j]),float(np.std(z[:,j]-X@beta))])
    np.savez_compressed(path,center=center,scale=scale,coefs=coefs,order=ORDER,training_states=n,residual_sd=np.array(scores))
    t=Transport(path);back=t.inverse(t.forward(u[:100]));assert np.max(abs(back-u[:100]))<1e-8
    return t
