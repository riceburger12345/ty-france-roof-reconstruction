"""Independent foul-line check and evidence figure; original marks untouched."""
import sys,json
import numpy as np
import cv2
from scipy.optimize import minimize_scalar
from pathlib import Path
from record_geometry import ROOT,PROJECT,DATA,OBSERVED,anchors,nodes
sys.path.insert(0,str(PROJECT/'src'))
from lens_geometry import undistort_normalized,distort_project

def check():
    saved=json.loads((DATA/'camera_center_check/withheld_foul_line.json').read_text())
    trace=next(t for t in saved['traces'] if t['blur_sigma']==.65 and t['search_radius']==6)
    pix=np.array(trace['trace_xy']);ans={}
    for name in ['camera_primary','camera_lower','camera_upper','camera_weight10']:
        r=ROOT/'results'/name;s=json.loads((r/'refinement_summary.json').read_text());x=np.load(r/'joint_parameters.npy');me=s['motion_end'];i=s['nodes'].index(str(saved['source_frame']));m=x[7:me].reshape(-1,4)[i-1];R=cv2.Rodrigues(m[:3])[0]@cv2.Rodrigues(x[:3])[0];f=np.exp(m[3])/.75;pp=x[-3:-1]/.75;k=x[-1]
        q=(np.array([[0.,0,0],[-90/np.sqrt(2),90/np.sqrt(2),0]])-x[3:6])@R.T
        line=np.cross(q[0],q[1]);line/=np.linalg.norm(line[:2]);base=-line[2]*line[:2];direction=np.array([-line[1],line[0]])
        u=undistort_normalized(pix,f,pp,k);errs=[]
        for p,un in zip(pix,u):
            t=(un-base)@direction
            fun=lambda a:np.sum((distort_project(base+a*direction,f,pp,k)-p)**2)
            opt=minimize_scalar(fun,bounds=(t-.02,t+.02),method='bounded',options={'xatol':1e-12});errs.append(np.sqrt(opt.fun))
        ans[name]={'median_native_px':float(np.median(errs)),'maximum_native_px':float(np.max(errs)),'pixels':len(pix),'independent_features':1,'used_in_fit':False}
    (ROOT/'results/withheld_foul_line_check.json').write_text(json.dumps(ans,indent=2)+'\n');print(json.dumps(ans),flush=True)

def plot():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=ROOT/'results/camera_primary';s=json.loads((r/'refinement_summary.json').read_text());x=np.load(r/'joint_parameters.npy');me=s['motion_end'];i=s['nodes'].index('368');m=x[7:me].reshape(-1,4)[i-1];R=cv2.Rodrigues(m[:3])[0]@cv2.Rodrigues(x[:3])[0];q=(anchors()-x[3:6])@R.T;pred=distort_project(q[:,:2]/q[:,2,None],np.exp(m[3])*2,x[-3:-1]*2,x[-1])
    im=cv2.cvtColor(cv2.imread(str(ROOT/'inspection/frame-368.png')),cv2.COLOR_BGR2RGB)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1.5,1]});ax.imshow(im);colors=['#31b4ff']*3+['#ffae42']*3
    for i,(p,v,c) in enumerate(zip(OBSERVED,pred,colors)):
        ax.scatter(*p,s=80,facecolors='none',edgecolors=c,linewidths=1.8);ax.scatter(*v,c='white',marker='+',s=60);ax.text(p[0]+18,p[1],['3BL H3','3BL H2','3BL H1','4BL H3','4BL H2','4BL H1'][i],color=c,fontsize=9)
    ax.scatter(1029,215,c='#ff5b5b',s=25);ax.annotate('Preserved ball mark\nnot used in static fit',(1029,215),(1250,240),color='#ffaaaa',fontsize=8,arrowprops={'arrowstyle':'-','color':'#ffaaaa'});ax.set_xlim(0,1920);ax.set_ylim(1080,0);ax.set_title('Frame 368: circles = structural observations; + = projection');ax.axis('off')
    for k,c in [('2BL','#aaa'),('3BL','#1383bb'),('4BL','#c67615')]:
        pp=nodes(k,True);bx.plot(pp[:,0],pp[:,1],'.-',color=c,label=k)
        for j,p in enumerate(pp[1:4],1):bx.text(p[0]+3,p[1]+3,'H'+str(j),fontsize=8,color=c)
    pp=nodes('3BL')[[1,2]];bx.plot(pp[:,0],pp[:,1],color='red',linewidth=4,label='Candidate impact span')
    dia=np.array([[0,0],[63.64,63.64],[0,127.28],[-63.64,63.64],[0,0]]);bx.plot(*dia.T,color='#222');bx.scatter(x[3],x[4],marker='^',color='black',label='First camera');bx.set_aspect('equal');bx.set_xlabel('x: right field (ft)');bx.set_ylabel('y: center field (ft)');bx.grid(alpha=.2);bx.legend(fontsize=8);bx.set_title('Record plan registered to home plate')
    fig.tight_layout();fig.savefig(ROOT/'inspection/record-registration-evidence.png',dpi=180);plt.close(fig)

if __name__=='__main__':check();plot()
