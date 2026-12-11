# Method, estimands and uncertainty

The public technical report is the complete scientific account. This page is an implementation map, not a replacement model specification.

## Coordinate and outcome conventions

- Origin: back tip of home plate. World x points toward right field, y toward center field, z upward. Drawing coordinates are in feet; integration is in SI.
- Local z = drawing elevation − FIELD EL 601 ft. This is a local architectural reference, not a claimed geodetic datum or event survey.
- No-roof distance: horizontal radius at the first modeled z = 0 ground crossing. It is neither path length nor the observed post-impact distance.
- Central 90% interval: 5th–95th percentiles conditional on the adopted model and nominal geometry.
- Joint fair-wall clearance: first outward wall crossing before ground, bearing in [−45°, +45°], ball bottom above the wall. Not P(clear | fair) and not fairness at landing.
- Wall: saved BC1.01 polyline; coordinate scale `1 + o/360`, `o ~ Uniform(-3,3)` ft, common height `Uniform(7,9)` ft. The offset is a scale referenced to 360 ft, not a uniform normal displacement of every segment. Reporting uses 81-point Gauss–Legendre quadrature.

## Active target

`MarginalModel` in `analysis/measured/marginal_flight_model.py` combines the inherited physical prior, the empirical distance-density ratio, first-view calibration integration, replay pixel likelihood, projected cable lines and finite first-contact indicator. Its auxiliary impact time is analytically marginalized; contact time is derived from the trajectory. The initialization-only soft kernel is not the final target.

`camera_uncertainty_model.py` implements gravity, drag, Magnus lift, constant spin, replay-time warps and image projections. The measured branch overrides the older roof-height constraint and expands the replay focal support to 1500–30000 native pixels. Do not instantiate the older `Model` with its defaults and describe it as the principal reconstruction. `docs/preserved_active_model_map.json` retains the original map; its paths describe the private package and are crosswalked in `docs/asset_origins.json`.

The first camera integrates 48 joint conditional Laplace draws. The second view has a pose/center/focal nuisance model, a relative motion chain and correlated discrepancy. Its broad pixel covariance is not precise independent registration: the report discloses large raw replay residuals. Static calibration excludes ball pixels and target distance.

## Included and excluded uncertainty

Included conditionally: supported launch, spin, drag/lift, density, wind, launch height, time-map and camera nuisance parameters, specified pixel/model discrepancy, and inherited wall scale/height assumptions. Numerical error is diagnosed separately.

Excluded: a probability distribution or physical bound for the normally loaded 3BL/4BL geometry; arbitrary cable sag and saddle twist; member-assignment probabilities; unmodeled aerodynamic effects such as spin decay; unrestricted camera/model alternatives; event-specific wall surveys and all rules issues. The 175-ft description is not forced into an impact equality or universal lower-bound likelihood.

The nominal four-strand geometry retains the original ±1.5-ft vertical/transverse convention and 4-in cable diameter. Hunt’s differing nominal diameters are disclosed in the report rather than silently substituted. S6.80 longitudinal span changes are not vertical corrections.

## Sensitivity interpretation

Definitions are in `analysis/sensitivity/scenarios.py` and report section 16. Shared and differential heights are distinct. Rise, local H2 bend, horizontal translations and inter-hanger bow are tested with consistent first-camera recalibration and second-camera nuisance treatment. The selected arrays store final weighted outcomes, not an artificial distribution over geometry.

Report numerical screens alongside each scenario. The +6-in 3BL-only shift and the positive ±2-in combined corner fail the conservative overlap screen. The +1-ft relative-height MCMC check is diagnostic and not fully converged. Neither is promoted into authoritative event inference.

The eleven-component one-inch planning budget is a local engineering-accuracy guide, not a globally validated deformation region. Hypothetical scenarios are never averaged into a final posterior.
