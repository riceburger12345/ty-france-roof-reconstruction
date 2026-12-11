"""Fixed multivariate-t mixture proposal; exact MH correction keeps the target.

This density approximates only a proposal, never replaces the likelihood or
posterior. A broad full-support component protects against narrow local fits.
"""
import argparse,json,math
import numpy as np
from scipy.special import gammaln,logsumexp
from scipy.stats import multivariate_t
from numba import njit,prange,set_num_threads
from record_geometry import ROOT
from marginal_flight_model import MarginalModel,pack,unpack

ACTIVE=np.r_[0:11,12:29]

@njit(cache=True,parallel=True)
def log_density(z,means,precision,constant,nu):
    out=np.empty(len(z));d=z.shape[1]
    for i in prange(len(z)):
        vals=np.empty(len(means))
        for j in range(len(means)):
            diff=z[i]-means[j];q=diff@precision[j]@diff
            vals[j]=constant[j]-.5*(nu[j]+d)*np.log1p(q/nu[j])
        top=np.max(vals);out[i]=top+np.log(np.sum(np.exp(vals-top)))
    return out

class Proposal:
    def __init__(self,path):
        z=np.load(path)
        for key in z.files:setattr(self,key,z[key])
    def logq(self,u):return log_density((u[:,ACTIVE]-self.center)/self.scale,self.means,self.precision,self.constant,self.nu)
    def draw(self,rng,n):
        c=rng.choice(len(self.weights),n,p=self.weights);normal=rng.normal(size=(n,len(ACTIVE)));chi=rng.chisquare(self.nu[c]);z=np.empty_like(normal)
        for j in range(len(c)):z[j]=self.means[c[j]]+(self.chol[c[j]]@normal[j])/np.sqrt(chi[j]/self.nu[c[j]])
        u=np.zeros((n,29));u[:,11]=3.;u[:,ACTIVE]=self.center+self.scale*z;return u

def fit(u,k,seed,path):
    rng=np.random.default_rng(seed);center=u[:,ACTIVE].mean(axis=0);scale=u[:,ACTIVE].std(axis=0);z=(u[:,ACTIVE]-center)/scale
    # Partition on the physical coordinates; all 28 coordinates receive a joint
    # covariance within each component. No partition defines a physical model.
    f=z[:,:11];cc=np.cov(f,rowvar=False);L=np.linalg.cholesky(cc+np.eye(11)*1e-6);f=np.linalg.solve(L,f.T).T
    centers=[f[rng.integers(len(f))]];dist=np.full(len(f),np.inf)
    for j in range(1,k):
        dist=np.minimum(dist,np.sum((f-centers[-1])**2,axis=1));centers.append(f[rng.choice(len(f),p=dist/dist.sum())])
    centers=np.array(centers)
    for it in range(40):
        dd=np.sum((f[:,None,:]-centers[None,:,:])**2,axis=2);labels=dd.argmin(axis=1);new=np.array([f[labels==j].mean(axis=0) if np.any(labels==j) else f[rng.integers(len(f))] for j in range(k)])
        if np.max(abs(new-centers))<1e-5:break
        centers=new
    global_cov=np.cov(z,rowvar=False);means=[z.mean(axis=0)];covs=[global_cov*1.5];weights=[.1];nus=[5.]
    for j in range(k):
        zz=z[labels==j]
        if len(zz)<60:continue
        means.append(zz.mean(axis=0));c=np.cov(zz,rowvar=False);covs.append((.98*c+.02*global_cov)*10/12);weights.append(.9*len(zz)/len(z));nus.append(12.)
    means=np.array(means);weights=np.array(weights);weights/=weights.sum();nu=np.array(nus);d=z.shape[1];chol=[];precision=[];constant=[]
    for j,c in enumerate(covs):
        c=c+np.eye(d)*1e-7;L=np.linalg.cholesky(c);chol.append(L);precision.append(np.linalg.inv(c))
        constant.append(np.log(weights[j])+gammaln((nu[j]+d)/2)-gammaln(nu[j]/2)-d/2*np.log(nu[j]*np.pi)-np.log(np.diag(L)).sum())
    np.savez_compressed(path,center=center,scale=scale,means=means,chol=np.array(chol),precision=np.array(precision),constant=np.array(constant),weights=weights,nu=nu,training_states=len(z),clusters=k)
    q=Proposal(path);test=z[:10];manual=logsumexp(np.array([np.log(weights[j])+multivariate_t.logpdf(test,loc=means[j],shape=np.array(chol)[j]@np.array(chol)[j].T,df=nu[j]) for j in range(len(weights))]),axis=0)
    ours=log_density(test,q.means,q.precision,q.constant,q.nu);assert np.max(abs(manual-ours))<1e-7
    return q

def main(a):
    set_num_threads(4);dest=ROOT/'results/sampling_followup';source=dest/'runs/marginal_202610190.npz';z=np.load(source);m=MarginalModel(ROOT/'results/inference_primary_extended');rng=np.random.default_rng(202610191)
    samples=z['trace_samples'].reshape((-1,29));samples=samples[rng.choice(len(samples),min(14000,len(samples)),replace=False)];u=pack(samples,m.xyz)
    current=z['coordinates'];v=m.evaluate(unpack(current,m.xyz));records=[]
    for k in (8,16,32):
        path=dest/f'proposal_{k}.npz';q=fit(u,k,202610191+k,path);p=q.draw(rng,2048);vv=m.evaluate(unpack(p,m.xyz));ix=rng.integers(len(current),size=len(p));delta=vv[:,0]+vv[:,1]-(v[ix,0]+v[ix,1])+q.logq(current[ix])-q.logq(p);accept=np.exp(np.minimum(0.,delta));rec={'components':len(q.weights),'clusters':k,'source_moves':int(z['moves_done']),'finite_target_fraction':float(np.mean(np.isfinite(vv[:,1]))),'mean_acceptance_estimate':float(accept.mean()),'proposal':str(path.relative_to(ROOT))};records.append(rec);print(json.dumps(rec),flush=True)
    (dest/'proposal_pilot.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();main(p.parse_args())
