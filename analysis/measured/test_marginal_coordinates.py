"""Check density equivalence, rotational symmetry and bijective coordinates."""
import json,math,time
import numpy as np
from scipy.special import ndtr
from numba import set_num_threads
from record_geometry import ROOT
from measured_flight_model import MeasuredModel,old,LOW,HIGH
from marginal_flight_model import MarginalModel,pack,unpack
from wall_marginal_audit import crossing

def main():
    set_num_threads(4);root=ROOT/'results/inference_primary_extended';m=MarginalModel(root);aug=MeasuredModel(root,hard=True)
    xs=np.load(root/'runs/first_contact_202610179.npz')['samples'][::16].copy();start=time.time()
    v=m.evaluate(xs);u=pack(xs,m.xyz);back=unpack(u,m.xyz);back[:,11]=xs[:,11]
    err=np.max(abs(back-xs),axis=0);assert np.max(err)<1e-8,err
    equivalence=[]
    for offset in (-.007,0.,.009):
        xa=xs.copy();xa[:,11]=v[:,6]+offset;av=aug.evaluate(xa)
        norm=ndtr((HIGH[11]-v[:,6])/.005)-ndtr((LOW[11]-v[:,6])/.005)
        logcond=-.5*(offset/.005)**2-np.log(.005*np.sqrt(2*np.pi)*norm)
        e=float(np.max(abs(av[:,1]-logcond-v[:,1])));assert e<1e-8;equi=equivalence.append(e)
    rotation_error=0.
    for x in xs[:12]:
        b=x.copy();a=np.deg2rad(x[0]);c=np.cos(a);s=np.sin(a);b[0]=0;b[8]=c*x[8]-s*x[9];b[9]=s*x[8]+c*x[9]
        y,g,d=old.integrate(x);yb,gb,db=old.integrate(b)
        rotated=yb.copy()
        for j in (0,3):
            rotated[:,j]=c*yb[:,j]+s*yb[:,j+1];rotated[:,j+1]=-s*yb[:,j]+c*yb[:,j+1]
        rotation_error=max(rotation_error,float(np.max(abs(y-rotated))));assert rotation_error<1e-9
    # Analytic finite-wall crossing; ground truncation and an off-end path.
    wall=np.array([[-10.,10.],[10.,10.]])
    path=np.array([[0.,0.,20.],[0.,20.,10.]])*old.FT
    z,a=crossing(path,1.,wall,0.,1.);assert abs(z-15.)<1e-10 and abs(a)<1e-10
    z,a=crossing(path,.4,wall,0.,1.);assert z==-1000.
    path[:,0]=11*old.FT;z,a=crossing(path,1.,wall,0.,1.);assert z==-1000.
    rec={'tested_states':len(xs),'max_roundtrip_error_by_coordinate':err.tolist(),'max_log_density_equivalence_errors':equivalence,'max_rotation_error_m':rotation_error,'contact_bearing_residual_q01_q50_q99_deg':np.quantile(u[:,0],[.01,.5,.99]).tolist(),'analytic_wall_tests':3,'seconds':time.time()-start}
    dest=ROOT/'results/sampling_followup';dest.mkdir(exist_ok=True);(dest/'coordinate_validation.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec),flush=True)

if __name__=='__main__':main()
