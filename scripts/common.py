"""Portable entry points around the preserved scientific implementations."""
from pathlib import Path
import csv, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))

def output_dir(path='build'):
    dest = Path(path).resolve()
    # Public commands write only under build; they cannot replace saved evidence.
    dest.relative_to((ROOT/'build').resolve())
    dest.mkdir(parents=True, exist_ok=True)
    return dest

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def ordinary(outcomes):
    o=outcomes.reshape(-1,outcomes.shape[-1])
    return np.r_[np.quantile(o[:,0],[.05,.5,.95]),o[:,1].mean()]

def weighted(outcomes, log_weights):
    keep=np.isfinite(log_weights)
    x=outcomes[keep]; lw=log_weights[keep]
    if not np.isfinite(x).all(): raise ValueError('Nonfinite supported outcome')
    w=np.exp(lw-lw.max()); w/=w.sum()
    order=np.argsort(x[:,0])
    q=np.interp([.05,.5,.95], np.cumsum(w[order])-.5*w[order], x[order,0])
    return np.r_[q,w@x[:,1]]

def scenario(case):
    with np.load(ROOT/'data/sensitivity'/f'{case}.npz',allow_pickle=False) as z:
        return weighted(z['outcomes'],z['log_weights']) if 'log_weights' in z else ordinary(z['outcomes'])

def scientific_imports():
    # Only import resolution is adapted. The model files are byte-identical.
    for group in ['camera','measured']:
        sys.path.insert(0,str(ROOT/'analysis'/group))

def summaries():
    with np.load(ROOT/'data/derived/principal_validation.npz',allow_pickle=False) as z:
        principal=ordinary(z['outcomes'])
    no=read('results/authoritative/no_camera_comparison.json')
    nq=np.asarray(no['distance_q05_q10_q50_q90_q95_ft'])[[0,2,4]]
    rows=[]
    for name,vals in [('No camera',np.r_[nq,no['fair_wall_probability_81point']]),('Nominal geometry + cameras',principal)]:
        rows.append(dict(reconstruction=name,q05_ft=float(vals[0]),median_ft=float(vals[1]),q95_ft=float(vals[2]),joint_fair_wall_probability=float(vals[3]),installed_geometry_uncertainty_included=False))
    sens=read('results/sensitivity/summary.json'); endpoints=[]; slopes=[]; corners=[]
    for pair in sens['selected_pairs']:
        vals=[]
        for sign in ['minus','plus']:
            item=pair[sign]; v=scenario(item['case']); vals.append(v)
            endpoints.append(dict(mode=pair['mode'],label=pair['label'],case=item['case'],amplitude_ft=pair['amplitude_ft']*(-1 if sign=='minus' else 1),q05_ft=float(v[0]),median_ft=float(v[1]),q95_ft=float(v[2]),joint_fair_wall_probability=float(v[3]),numerical_screen_pass=item['adequate'],hypothetical_only=True))
        sl=(vals[1]-vals[0])/(2*pair['amplitude_ft'])
        slopes.append(dict(mode=pair['mode'],label=pair['label'],amplitude_ft=pair['amplitude_ft'],q05_ft_per_ft=float(sl[0]),median_ft_per_ft=float(sl[1]),q95_ft_per_ft=float(sl[2]),clearance_pp_per_ft=float(sl[3]*100),median_slope_mcse=float(pair['slope_mcse'][1]),clearance_slope_mcse_pp=float(pair['slope_mcse'][3]*100),screen_pass=pair['all_overlap_flags_pass'],hypothetical_only=True))
    for c in sens['combined_corners']:
        inch=c['each_basis_coefficient_halfwidth_inches']; amp='0d0833333' if inch==1 else '0d166667'
        for sign in ['m','p']:
            case=f'joint_budget_{sign}{amp}';v=scenario(case)
            corners.append(dict(case=case,halfwidth_per_coefficient_in=inch,sign=sign,q05_ft=float(v[0]),median_ft=float(v[1]),q95_ft=float(v[2]),joint_fair_wall_probability=float(v[3]),pair_numerical_screen_pass=c['overlap_flags_pass'],hypothetical_only=True))
    return rows,endpoints,slopes,corners
