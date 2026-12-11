# Preserved scientific implementation

These modules are copied byte-for-byte from the completed study. Source hashes and private-package relative paths are in `../docs/asset_origins.json`. This preserves behavior and makes historical code distinguishable from the new portable wrappers under `../scripts/`.

| Directory / module | Scientific role |
|---|---|
| `camera/camera_uncertainty_model.py` | RK4 ball dynamics, priors, projections, replay clocks, pixel likelihood |
| `camera/run_camera_uncertainty.py` | Original empirical distance-prior construction and earlier inference; target-exclusion assertion |
| `camera/lens_geometry.py`, tracking/refinement modules | Lens functions, background matching, camera rotation/zoom and landmark calibration |
| `measured/record_geometry.py` | Dimension transcription, datum, nodes and nominal strands |
| `measured/measured_flight_model.py` | Finite first-contact logic and measured-branch target |
| `measured/marginal_flight_model.py` | Authoritative auxiliary-time-marginal target |
| `measured/camera_line_coordinates.py` | Unit-Jacobian computational reparameterization |
| `measured/run_independence_sampler.py` | Fixed corrected Metropolis proposal mixture and continuation state |
| `measured/wall_marginal_audit.py` | Independent wall intersection and wall uncertainty integration |
| `measured/sampling_diagnostics.py` | Rank/folded split R-hat and ESS |
| `sensitivity/calibrator.py`, `prepare_case.py` | Consistent geometry-dependent camera calibration and prepared inputs |
| `sensitivity/contact_transport.py`, `evaluate_sensitivity.py` | Finite-contact support transport, Jacobians, importance diagnostics |
| `sensitivity/bowed_model.py`, `scenarios.py` | Defined hypothetical span/shape perturbations |
| `structural/check_constraints.py` | Exploratory catenary/support checks; does not provide an installed bound |

**Supported public commands are under `scripts/`.** The research modules retain their historical working-directory conventions. Their original command-line entry points are not turnkey public workflows: some need omitted background matches, source files, proposals and staged directory trees. Do not run a legacy main routine against authoritative result directories. `scripts/check_model.py` supplies portable imports and a read-only prepared-input path without editing the physics or likelihood.

Report builders, source-download/restoration helpers, checkpoint packers and media-containing output generators were not copied merely to increase code volume. Their exclusion does not change any scientific implementation used by the public model check.
