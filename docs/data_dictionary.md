# Public data dictionary

All NPZ/NPY files contain numeric arrays (plus a checkpoint generation string in the principal trace), not pickle objects, images or video. Load with `allow_pickle=False`. Values were retained losslessly; selected sensitivity files omit unused columns, not observations or weights.

| Public path | Contents / units |
|---|---|
| `data/derived/principal_trace.npz` | Complete saved 2,400 × 32 × 29 principal state trace, chronological iteration then chain then parameter; proposal/checkpoint state and 21-node outcomes retained |
| `data/derived/principal_validation.npz` | `outcomes`: 2,400 × 32 × 5, with 81-node wall marginal; saved contact/finer-step stress subset arrays |
| `data/derived/finer_target.npz` | Saved finer-contact target validation, not a replacement posterior |
| `data/derived/no_camera_samples.npz` | 12,000 physical-prior sample states, saved distance values and weights; no row-level Statcast records |
| `data/sensitivity/*.npz` | Two outcome columns: distance ft, joint fair-wall probability. Shared reference MCMC: 4,200 × 32 × 2. Other cases: 76,800 × 2 plus `log_weights`; nonfinite log weights mark unsupported states |
| `data/model_inputs/inputs.npz` | 11 first-view and 37 replay pixel/time observations; 48 first-camera draws; 181-point replay focal/rotation grid; relative registration anchors |
| `data/model_inputs/manual_motion_covariance.npz` | Saved correlated motion covariance; image-coordinate units as in model |
| `data/model_inputs/distance_density.npz` | Original estimated density-ratio grid and log ratio used by the target; derived empirical prior, not raw comparable-play data |
| `data/model_inputs/structural_inputs.npz` | Four finite strand endpoints in local ft, projected cable-line coefficients, radius and nominal profile offset |
| `data/observations/` | Original numeric clicks, timing brackets, decoded-frame table and early audit. Historical status strings are preserved and are not current acceptance flags |
| `data/geometry/` | Dimension transcription, nominal node coordinates, cable pixel traces, candidate-registration results, wall trace and withheld-line result |
| `data/calibration/` | Saved conditional joint camera parameters, Jacobian, residuals and rotation/zoom tables; not the omitted raw background-match network |

Five-column outcomes use: **(0)** no-roof ground radius ft, **(1)** wall-marginal joint fair-clearance probability, **(2)** landing bearing degrees, **(3)** ground time seconds, **(4)** fair-landing indicator. Fair landing is distinct from column 1. `principal_trace.trace_outcomes` uses 21 wall-offset nodes; headline reporting uses the 81-node validation outcomes.

Parameter order is `analysis/camera/camera_uncertainty_model.py:NAMES`: launch spray, backspin, vertical spin, drag multiplier, exit velocity, launch elevation, air density, log lift multiplier, two winds, launch height, derived impact time, six replay-clock contrasts, second-camera xyz, log focal, yaw/elevation/roll and four bracket fractions. Consult that source for units and supports. First-camera positions inside prepared inputs are SI where consumed by projection; nominal structural endpoints are ft.

The principal trace is retained because it allows conditional model checks and chronological convergence inspection. Selected sensitivity transport states, unselected diagnostics and private checkpoint ZIPs are excluded to avoid redundant large files. The largest public file is below GitHub’s 100-MiB Git limit; see the content inventory for exact sizes.

Source-derived coordinates and annotations are limited factual/analytical derivatives. They do not grant rights to the underlying drawings or recordings. `docs/asset_origins.json` records source-relative paths, hashes and transformations; `PUBLIC_MANIFEST.json` hashes the delivered public payload.
