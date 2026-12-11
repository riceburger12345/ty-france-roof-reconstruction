"""Check pixel fit under the retained correlated error model, without refitting."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from measured_flight_model import MeasuredModel,old,LOW,HIGH
from record_geometry import ROOT

def run(path):
    p=Path(path);meta=json.loads(p.with_suffix('.json').read_text())
    if not meta['complete'] or not meta['settings']['hard']:raise ValueError('Completed physical-contact run required')
    z=np.load(p);xs=z['samples'];model=MeasuredModel(p.parent.parent,hard=True)
    rng=np.random.default_rng(202610183);ix=np.linspace(0,len(xs)-1,min(512,len(xs)),dtype=int)
    qq1=[];qq2=[];pp1=[];pp2=[];pv1=[]
    for x in xs[ix]:
        pred=model.predict(x);e1=pred[0]-model.data['xy1'];q1=np.array([old.quad2(e,model.prec1) for e in e1]);w=np.exp(-.5*q1+np.log(model.data['camera_weights'])-logsumexp(-.5*q1+np.log(model.data['camera_weights'])))
        k=rng.choice(len(w),p=w);qq1.append(q1[k]);pv1.append(w@chi2.sf(q1,model.data['xy1'].size));pp1.append(pred[0][k]);pp2.append(pred[1]);qq2.append(old.quad2(pred[1]-model.data['xy2'],model.prec2))
    pp1=np.array(pp1);pp2=np.array(pp2);qq1=np.array(qq1);qq2=np.array(qq2)
    pr={}
    for j,name in enumerate(old.NAMES):
        width=HIGH[j]-LOW[j];pr[name]={'q05_q50_q95':np.quantile(xs[:,j],[.05,.5,.95]).tolist(),'within_lower_1pct_support_fraction':float(np.mean(xs[:,j]<LOW[j]+.01*width)),'within_upper_1pct_support_fraction':float(np.mean(xs[:,j]>HIGH[j]-.01*width))}
    ans={'first_mahalanobis_squared_q05_q50_q95':np.quantile(qq1,[.05,.5,.95]).tolist(),'first_data_dimension':int(model.data['xy1'].size),'first_posterior_predictive_discrepancy_tail_area':float(np.mean(pv1)),
         'second_mahalanobis_squared_q05_q50_q95':np.quantile(qq2,[.05,.5,.95]).tolist(),'second_data_dimension':int(model.data['xy2'].size),'second_posterior_predictive_discrepancy_tail_area':float(np.mean(chi2.sf(qq2,model.data['xy2'].size))),
         'interpretation':'Posterior predictive discrepancy check under the chosen Gaussian pixel covariance, not an independent validation or frequentist goodness-of-fit p value; small values flag tension.','parameter_support_checks':pr}
    p.with_name(p.stem+'_pixel_fit.json').write_text(json.dumps(ans,indent=2)+'\n')
    fig,axs=plt.subplots(2,2,figsize=(11,7));colors=['#067b86','#816344']
    for row,(pp,xy,frames,label) in enumerate([(pp1,model.data['xy1'],model.data['frames1'],'First view'),(pp2,model.data['xy2'],model.data['frames2'],'Second view')]):
        for col,coord in enumerate(['x','y']):
            ax=axs[row,col];q=np.quantile(pp[:,:,col]-xy[:,col],[.05,.5,.95],axis=0);ax.fill_between(frames,q[0],q[2],alpha=.2,color=colors[row]);ax.plot(frames,q[1],color=colors[row],label='Median predicted − observed');ax.axhline(0,color='#5a6771',lw=1);ax.set(title=f'{label}: {coord} pixel residual',xlabel='Preserved frame number',ylabel='Native pixels');ax.grid(alpha=.15)
    fig.suptitle('Conditional pixel fit — latent prediction median and central 90% interval\nError-model uncertainty is not added to these bands',fontsize=13)
    fig.tight_layout();fig.savefig(ROOT/'inspection/posterior-pixel-checks.png',dpi=150);plt.close(fig)
    print(json.dumps({k:v for k,v in ans.items() if k!='parameter_support_checks'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');run(p.parse_args().run)
