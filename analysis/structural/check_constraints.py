"""Reproducible additive diagnostics; no event reconstruction imports or writes.

Run: python pinto_2005/analysis/check_constraints.py
Requires numpy and scipy. All invented numerical examples are explicitly
kinematic illustrations, never installed-roof solutions or probability bounds.
"""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
geom_path = ROOT / "inputs/record_geometry_candidate.json"
prior_path = ROOT / "inputs/prior_structural_calculations.json"
geom = json.loads(geom_path.read_text())
prior = json.loads(prior_path.read_text())


def catenary(L, dz, H, w):
    """Prescribed endpoints; H in lb; w in lb per ft of arc; feet otherwise."""
    a = H / w
    x0 = L / 2 - a * np.arcsinh(dz / (2 * a * np.sinh(L / (2 * a))))

    def z(x):
        # Stable evaluation of a*(cosh((x-x0)/a)-cosh(-x0/a)).
        return 2*a*np.sinh((np.asarray(x)-2*x0)/(2*a))*np.sinh(np.asarray(x)/(2*a))

    xmax = x0 + a*np.arcsinh(dz/L)
    sag = dz*xmax/L - float(z(xmax))
    arc = a*(np.sinh((L-x0)/a)+np.sinh(x0/a))
    ends = np.array([H*np.cosh(x0/a), H*np.cosh((L-x0)/a)])
    qnum = quad(lambda x: np.cosh((x-x0)/a), 0, L, epsabs=1e-10)[0]
    assert abs(float(z(L))-dz) < 1e-8
    assert abs(qnum-arc) < 1e-8
    return dict(sag_in=float(sag*12), horizontal_force_lb=float(H),
                end_forces_lb=ends.tolist(), arc_ft=float(arc),
                endpoint_residual_ft=float(z(L)-dz),
                quadrature_residual_ft=float(qnum-arc))


def motion_row(point, direction):
    # direction dot (translation + rotation cross point)
    return np.r_[direction, np.cross(point, direction)]


# Illustration of the normal movable-panel support topology, not an FE model.
# Nominal 140/600 proportions only normalize a non-collinear triangle; no
# published figure is digitized and no actual support coordinates are asserted.
w = 140/600
pivot = np.zeros(3)
A = np.array([1, -w/2, 0])
B = np.array([1, w/2, 0])
ez = np.array([0, 0, 1])
tangent_B = np.array([-w/2, 1, 0])
tangent_B /= np.linalg.norm(tangent_B)
M = np.vstack([*[motion_row(pivot, v) for v in np.eye(3)],
               motion_row(A, ez), motion_row(B, ez),
               motion_row(B, tangent_B)])
rank_locked = int(np.linalg.matrix_rank(M))
rank_unlocked = int(np.linalg.matrix_rank(M[:-1]))
assert rank_locked == 6 and rank_unlocked == 5

out = {
    "status": "no_new_installed_coordinate_or_source_supported_displacement_bound",
    "event_posterior_run": False,
    "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [geom_path, prior_path]},
    "unit_checks": {
        "pivot_lift_in": 8,
        "nominal_span_ft": 600,
        "rigid_chord_angle_deg": math.degrees(math.atan(8/(600*12))),
        "paper_rounded_angle_deg": 0.06,
        "meaning": "Checks the temporary pivot-lift/bogie-spindle angle only; no interior cable response follows.",
        "metric_implied_alpha_per_K": 25/(183000*11),
        "imperial_implied_alpha_per_F": 1/(7200*19),
        "imperial_implied_alpha_per_K": 1/(7200*19)*1.8,
        "thermal_meaning": "Rounded approximately 1-in longitudinal change over a daily temperature statistic; neither an event temperature nor vertical bound.",
        "temporary_bearing_capacity_in": 2,
        "temporary_bearing_capacity_deg": 1,
        "capacity_is_observed_motion_or_uncertainty": False,
    },
    "support_topology": {
        "matrix_dimensionless": M.tolist(),
        "normal_locked_rigid_body_rank": rank_locked,
        "without_track_lock_rigid_body_rank": rank_unlocked,
        "scope": "Idealized normal movable-panel support topology. Panel 4 excluded. Does not constrain elastic interior deformations or define actual bearing stiffness/friction.",
    },
    "local_catenary_checks": [],
    "nominal_reference_nodes_above_FIELD_601_ft": {},
    "identifiability": {},
}

for panel in ["3BL", "4BL"]:
    g = geom["profiles"][panel]
    p = prior["panels"][panel]
    L = g["lengths"][2]  # H2--H3
    dz = g["rises"][2]-g["rises"][1]
    T = p["tension_kip"]*1000
    weight = p["catalogue_weight_lb_ft"]
    as_H = catenary(L, dz, T, weight)
    # Alternative conditional definition: reported T is the maximum endpoint
    # resultant. This is NOT a finding about Hunt's unspecified force definition.
    H = brentq(lambda h: max(catenary(L, dz, h, weight)["end_forces_lb"])-T,
               .8*T, T, xtol=1e-6)
    as_max_T = catenary(L, dz, H, weight)
    assert abs(max(as_max_T["end_forces_lb"])-T) < 1e-5
    old = next(r for r in prior["sag_scenarios"]
               if r["panel"]==panel and r["segment"]=="H2-H3"
               and r["weight_model"]=="generic_catalogue" and r["force_multiplier"]==1)
    assert abs(as_H["sag_in"]-old["sag_in"]) < 1e-7
    out["local_catenary_checks"].append({
        "panel": panel, "span_ft": L, "reference_endpoint_dz_ft": dz,
        "assumed_weight_lb_ft": weight, "reported_undefined_tension_kip": T/1000,
        "force_assumed_horizontal": as_H,
        "force_assumed_maximum_endpoint_resultant": as_max_T,
        "sag_change_in": as_max_T["sag_in"]-as_H["sag_in"],
        "relative_sag_change_percent": 100*(as_max_T["sag_in"]/as_H["sag_in"]-1),
        "conditional_axial_extension_at_min_bundle_EA_in": 12*4*p["tension_kip"]*p["length_ft"]/p["min_EA_kip"],
        "scope": "Generic catalogue weight, undefined Hunt service force, prescribed nominal endpoints, self-weight only. No finite displacement bound follows.",
    })
    out["nominal_reference_nodes_above_FIELD_601_ft"][panel] = {
        f"H{i+1}": g["baseline"]-601+g["rises"][i] for i in range(3)
    }

# Even a hypothetical exact total cable path length is only one geometric
# observation of six interior heights at fixed horizontal stations. S680 span
# contraction alone observes none of these vertical coordinates.
g = geom["profiles"]["3BL"]
x = np.r_[0, np.cumsum(g["lengths"]), prior["panels"]["3BL"]["span_ft"]]
z = np.r_[0, g["rises"], 0]
dx, dz = np.diff(x), np.diff(z)
seg = np.hypot(dx, dz)
grad = dz[:-1]/seg[:-1] - dz[1:]/seg[1:]
analytic_rank = int(np.linalg.matrix_rank(grad.reshape(1, -1)))

def length(zvals):
    return np.hypot(np.diff(x), np.diff(zvals)).sum()

fd = []
for i in range(1,7):
    zp=z.copy(); zm=z.copy(); zp[i]+=1e-4; zm[i]-=1e-4
    fd.append((length(zp)-length(zm))/2e-4)
assert max(abs(grad-np.array(fd))) < 1e-8

# A finite illustration, not a mechanically admissible loaded-state proposal:
# change H2 by an explicitly arbitrary 0.25 ft and solve H5 for identical
# polyline length. This is deliberately NOT assigned an event probability.
trial = z.copy()
trial[2] += .25
def residual(h5):
    zz = trial.copy(); zz[5] += h5
    return float(length(zz)-length(z))
comp = brentq(residual, -.5, .5, xtol=1e-11)
trial[5] += comp
assert abs(length(trial)-length(z)) < 1e-9
out["identifiability"] = {
    "S680_end_span_vertical_Jacobian": [0.0]*6,
    "hypothetical_exact_polyline_length_Jacobian": grad.tolist(),
    "polyline_length_rank": analytic_rank,
    "interior_vertical_nullity_with_length_alone": 6-analytic_rank,
    "finite_kinematic_counterexample": {
        "H2_change_ft_arbitrary": .25, "H5_compensation_ft": float(comp),
        "polyline_length_residual_ft": float(length(trial)-length(z)),
        "endpoint_coordinates_unchanged": True,
        "is_structural_equilibrium_solution": False,
        "is_source_supported_uncertainty_bound": False,
    },
    "caution": "No mapping of S680 S to the prior polyline span is assumed. Hunt's listed cable length is not equated with this longer reference polyline. This demonstrates insufficiency of scalar geometry, not a possible magnitude of roof motion.",
    "needed": "Reference-state convention, actual member lengths/prestrain, loads, 3D stiffness/coupling, supports, and validated final node coordinates or displacement outputs.",
}
out["validation"] = {
    "support_rank": "passed",
    "prior_local_catenary_reproduction": "passed",
    "endpoint_and_arc_quadrature": "passed",
    "end_tension_root": "passed",
    "length_gradient_finite_difference": "passed",
    "finite_equal_length_example": "passed",
    "scope": "Numerical/kinematic validation only; no physical validation of installed roof geometry.",
}
dest = ROOT/"results/constraint_checks.json"
dest.write_text(json.dumps(out, indent=2)+"\n")
print(json.dumps({"output": str(dest), "unit_checks": out["unit_checks"],
                  "local_catenaries": out["local_catenary_checks"],
                  "identifiability": out["identifiability"],
                  "validation": out["validation"]}, indent=2))
