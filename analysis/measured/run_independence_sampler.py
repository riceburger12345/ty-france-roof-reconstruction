"""Fixed mixture of corrected independence proposals and random-walk steps."""
import argparse,json,os,time,hashlib
from pathlib import Path
import numpy as np
from numba import set_num_threads
from record_geometry import ROOT,DATA
from marginal_flight_model import MarginalModel,LOW,HIGH
from camera_line_coordinates import pack,unpack
from independence_proposal import Proposal,ACTIVE
from wall_marginal_audit import marginal_outcomes,quadrature

def run(a):
    set_num_threads(a.threads);rng=np.random.default_rng(a.seed);dest=ROOT/'results/sampling_followup';path=dest/'runs'/f'{a.label}_{a.seed}.npz';model=MarginalModel(ROOT/'results/inference_primary_extended');qp=dest/a.proposal;q=Proposal(qp)
    if a.transport:
        from polynomial_transport import Transport
        transport=Transport(dest/a.transport)
        pack_coordinates=lambda x:transport.forward(pack(x,model))
        unpack_coordinates=lambda u:unpack(transport.inverse(u),model)
    else:
        pack_coordinates=lambda x:pack(x,model)
        unpack_coordinates=lambda u:unpack(u,model)
    wall=np.array(json.loads((DATA/'uncertainty_model/wall_trace.json').read_text())['world_xy_ft']);offsets,weights=quadrature(21);start=time.time();tr=[];outs=[];lps=[];steps=[]
    if a.resume and path.exists():
        z=np.load(path);x=z['samples'];u=z['coordinates'];v=z['values'];cov=z['proposal_covariance'];labels=z['initial_group'];done=int(z['moves_done']);tr=list(z['trace_samples']);outs=list(z['trace_outcomes']);lps=list(z['trace_logp']);steps=z['trace_steps'].tolist();meta=json.loads(path.with_suffix('.json').read_text());history=meta['history'];rng.bit_generator.state=meta['rng_state']
    else:
        source=np.load(dest/'runs'/a.source);x=source['samples'].copy();labels=source['initial_group']
        if a.chains:
            ix=np.concatenate([rng.choice(np.where(labels==j)[0],a.chains//4,replace=False) for j in range(4)]);x=x[ix];labels=labels[ix]
        u=pack_coordinates(x);v=model.evaluate(x);history=[];done=0
        train=source['trace_samples'][-150::3].reshape((-1,29));cu=pack_coordinates(train);cov=np.cov(cu,rowvar=False)+np.diag(((HIGH-LOW)*.000001)**2);cov[11,11]=1e-12
    groups=[ACTIVE,np.r_[12:18,25:29],np.arange(18,25)];scale=[.22,.7,.5];ch=[np.linalg.cholesky(cov[np.ix_(g,g)])*2.38/np.sqrt(len(g))*s for g,s in zip(groups,scale)];n=len(u);lq=q.logq(u)
    def save(complete=False):
        generation=str(time.time_ns());scientific=x.copy();scientific[:,11]=v[:,6]
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,samples=scientific,coordinates=u,values=v,proposal_covariance=cov,moves_done=done,initial_group=labels,trace_samples=np.array(tr),trace_outcomes=np.array(outs),trace_logp=np.array(lps),trace_steps=np.array(steps),checkpoint_generation=generation);os.replace(tmp,path)
        meta={'checkpoint_generation':generation,'complete':complete,'seed':a.seed,'warmup':a.warmup,'production':a.production,'thin':a.thin,'chains':n,'proposal_file':str(qp.relative_to(ROOT)),'proposal_sha256':hashlib.sha256(qp.read_bytes()).hexdigest(),'transport':a.transport,'transport_sha256':hashlib.sha256((dest/a.transport).read_bytes()).hexdigest() if a.transport else None,'physical_target_unchanged':True,'production_kernel_fixed':True,'independence_proposal_exact_metropolis_correction':True,'proposal_is_not_a_prior':True,'unit_jacobian_transforms':True,'history':history,'rng_state':rng.bit_generator.state}
        tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(meta,indent=2)+'\n');os.replace(tmp,path.with_suffix('.json'))
    while done<a.warmup+a.production:
        accepted=np.zeros(4);tried=np.zeros(4);end=min(done+500,a.warmup+a.production)
        while done<end:
            slot=done%10;gi=0 if slot<7 else slot-6
            if gi==0:up=q.draw(rng,n)
            else:
                up=u.copy();g=groups[gi-1];up[:,g]+=rng.normal(size=(n,len(g)))@ch[gi-1].T
            xp=unpack_coordinates(up);vp=model.evaluate(xp);pq=q.logq(up)
            delta=vp[:,0]+vp[:,1]-v[:,0]-v[:,1]
            if gi==0:delta+=lq-pq
            accept=(np.log(rng.random(n))<delta)&np.isfinite(vp[:,1]);u[accept]=up[accept];x[accept]=xp[accept];v[accept]=vp[accept];lq[accept]=pq[accept];accepted[gi]+=accept.sum();tried[gi]+=n;done+=1
            if done>a.warmup and (done-a.warmup)%a.thin==0:
                scientific=x.copy();scientific[:,11]=v[:,6];tr.append(scientific);outs.append(marginal_outcomes(x,wall,offsets,weights));lps.append(v[:,0]+v[:,1]);steps.append(done)
        rec={'moves':done,'acceptance':(accepted/np.maximum(1,tried)).tolist(),'seconds':round(time.time()-start,1),'distance_group_medians':[float(np.median(v[labels==i,2])) for i in range(4)]};history.append(rec);save();print(json.dumps(rec),flush=True)
    save(True);print('FINISHED',path,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=202610193);p.add_argument('--warmup',type=int,default=2000);p.add_argument('--production',type=int,default=24000);p.add_argument('--thin',type=int,default=40);p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true');p.add_argument('--label',default='independence');p.add_argument('--proposal',default='line_proposal_8.npz');p.add_argument('--transport');p.add_argument('--source',default='marginal_202610190.npz');p.add_argument('--chains',type=int,default=0);run(p.parse_args())
