"""Check unchanged model evaluation against a fixed subset of saved states."""
import argparse, platform, unittest
import numpy as np
from common import ROOT,read,write_json,output_dir,scientific_imports

def main(out):
    scientific_imports()
    import numba,scipy
    from numba import set_num_threads
    set_num_threads(2)
    from marginal_flight_model import MarginalModel
    from wall_marginal_audit import marginal_outcomes,quadrature
    from camera_line_coordinates import pack,unpack
    import test_first_contact
    model=MarginalModel(ROOT/'data/model_inputs')
    with np.load(ROOT/'data/derived/principal_trace.npz',allow_pickle=False) as z:
        # Fixed indices chosen before model evaluation; no selection by agreement.
        index=np.linspace(0,76800-1,16,dtype=int)
        x=z['trace_samples'].reshape(-1,29)[index]
        expected_lp=z['trace_logp'].reshape(-1)[index]
    with np.load(ROOT/'data/derived/principal_validation.npz',allow_pickle=False) as z:
        expected_o=z['outcomes'].reshape(-1,5)[index]
    values=model.evaluate(x)
    wall=np.asarray(read('data/geometry/wall_trace.json')['world_xy_ft'])
    offsets,weights=quadrature(81);outcomes=marginal_outcomes(x,wall,offsets,weights)
    reference_coordinates=x.copy()
    # This auxiliary coordinate is analytically integrated out. The scientific
    # trace stores derived contact time; the computational transform uses 3.0.
    reference_coordinates[:,11]=3.
    errors={
        'log_target':float(np.max(abs(values[:,0]+values[:,1]-expected_lp))),
        'outcomes':float(np.max(abs(outcomes-expected_o))),
        'contact_time_s':float(np.max(abs(values[:,6]-x[:,11]))),
        'coordinate_roundtrip':float(np.max(abs(unpack(pack(x,model),model)-reference_coordinates))) }
    # Explicit compatibility tolerances, not changes to scientific likelihoods.
    for key,value in errors.items():
        if not np.isfinite(value) or value>1e-6:raise AssertionError((key,value,1e-6))
    result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromModule(test_first_contact))
    if not result.wasSuccessful():raise AssertionError('Original first-contact unit tests failed')
    report=dict(status='passed',saved_state_count=16,fixed_flat_indices=index.tolist(),max_absolute_errors=errors,tolerance=1e-6,original_contact_tests_run=result.testsRun,new_posterior_run=False,camera_recalibration_performed=False,runtime=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__))
    write_json(output_dir(out)/'model_compatibility.json',report)
    print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='build/model-check');a=p.parse_args();main(a.output)
