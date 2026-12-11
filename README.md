# Ty France roof reconstruction

**How far would Ty France’s fly ball have traveled without the roof cable?**

Independent research by **Evan Su**, a **UC Santa Barbara student**. This is a personal research project; UC Santa Barbara has not sponsored, reviewed, or endorsed it.

> **Principal result — conditional on nominal drawing geometry:** **351.3 ft** median no-roof ground range, **333.6–367.6 ft** central 90% interval, and **25.2% joint fair-wall-clearance probability**. **Uncertainty in the actual installed/loaded positions of the struck 3BL cable and the 3BL/4BL camera anchors is excluded.** The available records do not establish a physical bound or probability distribution for that uncertainty. These are conditional model results, not a definitive home-run ruling.

![Conditional distance and fair-wall comparison; installed-geometry uncertainty is excluded](figures/principal_comparison.png)

## The play and the question

The play is from **San Diego Padres at Milwaukee Brewers, October 3, 2026, NLDS Game 1, at American Family Field**. MLB’s dated [replay listing](https://www.mlb.com/video/ty-france-flies-out-after-ball-hits-roof) identifies the matchup and date; its [Game 1 account](https://www.mlb.com/brewers/news/brewers-win-nlds-game-1-2026?t=nlds-a-coverage) identifies the game and park. France’s ninth-inning fly ball struck the roof structure and was caught by Jackson Chourio; see the [official play coverage](https://www.mlb.com/amp/news/ty-france-s-fly-ball-hits-roof-cable-in-milwaukee-in-9th-inning.html). Some coverage is dated October 4, the article date rather than the game date.

The study asks a counterfactual: keep the inferred launch and flight conditions, remove the roof collision, and follow the ball to the ground and past the modeled fair wall. The target play’s recorded outcome distance and post-impact ball positions are excluded from the fit. Project identifiers and verification limits are recorded in [event provenance](docs/event_provenance.md).

## What the analysis found

| Reconstruction | Median ground range | Central 90% interval | Joint fair-wall clearance |
|---|---:|---:|---:|
| Preserved no-camera comparison | 313.1 ft | 278.3–343.8 ft | 0.40% |
| Cameras + nominal record-drawing geometry | 351.3 ft | 333.6–367.6 ft | 25.24% |

The camera/drawing evidence moves the conditional median by **38.2 ft** and reduces the interval width by **48.1%**. The video and candidate registrations support **Panel 3L, truss 3BL, the lower four-cable tie between H2 and H3, on the upper visible strand**. The exact physical strand assignment retains the documented bundle-orientation qualification.

Numerical convergence of the principal conditional calculation is satisfactory: maximum monitored R-hat 1.0082, minimum bulk/tail effective sample sizes 4,417/2,187, and clearance Monte Carlo standard error 0.267 percentage points. Those checks establish computation of the stated target; they do not verify the real roof coordinates.

Completed geometry diagnostics show why that distinction matters. A hypothetical common vertical shift of ±18 inches spans 1.90 ft in median range and 1.34 percentage points in clearance. A hypothetical relative-panel shift of ±6 inches spans 0.69 ft and 2.81 points. A hypothetical inter-hanger bow of ±3 inches spans 1.74 ft and 3.35 points. These are separate recalibrated scenarios, **not measured deformations, physical uncertainty bounds, or cases averaged into a final posterior**. See the [full sensitivity tables](results/tables/selected_sensitivity.csv) and [report](reports/technical_report_public.pdf).

## Approach

1. Audit the replay and preserve manual ball, landmark, and timing observations, including the frame-1245–1246 impact bracket.
2. Identify the roof member from video relationships and candidate registrations; map nominal dimensions into a local stadium coordinate frame.
3. Fit camera rotation, zoom, lens and pose parameters using field/background/roof features. Treat replay timing and camera uncertainties jointly with the trajectory.
4. Integrate a drag/Magnus ball-flight model, using the target’s launch information and a target-excluding empirical comparison prior. Enforce first contact with a finite cable cylinder.
5. Continue each accepted trajectory without the roof and evaluate ground range and fair-wall clearance. Validate numerical integration, contact, wall crossing and sampling; then test geometric sensitivity with consistent camera recalibration.

**Distance** means horizontal distance from home plate to the first modeled ground-plane crossing. **Fair-wall clearance** means the joint probability of a fair outward wall crossing before ground contact with the ball’s bottom above the modeled wall. It is not conditional on landing fair and does not cover every baseball rules issue. The [methods and definitions](docs/methods.md) and report spell out included and excluded uncertainty.

## Navigate the repository

| Path | Contents |
|---|---|
| [`reports/technical_report_public.pdf`](reports/technical_report_public.pdf) | Complete public edition; scientific findings retained, restricted illustrations omitted |
| [`analysis/`](analysis/README.md) | Substantive preserved flight, camera, inference, sensitivity and structural-check implementations |
| [`scripts/`](scripts/) | Portable public verification, table/figure generation and model-compatibility commands |
| [`data/`](docs/data_dictionary.md) | Prepared numerical inputs, derived observations, posterior states, outcomes and selected sensitivity weights |
| [`results/authoritative/`](results/authoritative/) | Completed conditional result and saved numerical validation |
| [`results/sensitivity/`](results/sensitivity/) | Hypothetical geometry diagnostics; never pooled with the principal result |
| [`results/historical/`](results/historical/) | Rounded summaries of superseded diagnostics, clearly separated |
| [`figures/`](figures/) | Original plots, with no broadcast frames or drawing scans |
| [`docs/`](docs/) | Source availability, reproduction scope, editorial changes, publication review and upload instructions |

## Reproduce the public results

Use **Python 3.12**. From the extracted repository root on Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\verify_public.py
.venv\Scripts\python.exe scripts\reproduce.py
```

Activation is optional: these commands call the environment’s Python directly. On macOS/Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in the remaining commands.

The first script checks hashes and recomputes the principal outcomes, selected sensitivity endpoints, slopes and joint-corner spreads. The second writes four CSV tables and three plots under `build/reproduced/`. All outputs go under ignored `build/`; saved evidence is not overwritten. **This public audit is distinct from the original 71-check private-package audit.**

Optional model compatibility and public-report rebuild:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-model.txt -r requirements-report.txt
.venv\Scripts\python.exe scripts\check_model.py
.venv\Scripts\python.exe scripts\build_public_report.py
```

The model check reevaluates 16 fixed saved states with the unchanged likelihood/contact/wall implementation and runs five original first-contact tests. It does not launch a posterior sampler. See [tested environment and exact scope](docs/reproduction.md).

### What is not publicly reproducible end to end

The included prepared inputs support numerical reevaluation, but recreating annotations, image registrations, camera fits and the empirical prior from original sources requires separately obtained footage, record drawings, background matches and Statcast inputs. Exact historical sampler continuation also needs omitted fitted proposal/transport files and checkpoint state. Installing optional packages does not supply those inputs. See [full reconstruction requirements](docs/full_reconstruction.md).

Raw broadcasts/DVDs, archival drawing scans, the full ASCE paper, the Hunt source document, private correspondence, and row-level Statcast downloads are **not redistributed**. [Source availability](docs/source_availability.md) gives identifiers and acquisition routes. The original private report and research checkpoints are preserved separately, unchanged.

## Author, citation and version

Author: **Evan Su**. Public edition: **Version 1.0.0**. Repository: [riceburger12345/ty-france-roof-reconstruction](https://github.com/riceburger12345/ty-france-roof-reconstruction). Please use [`CITATION.cff`](CITATION.cff) when citing the work. A release date and any DOI will be added only when established.

Copyright (c) 2026 Evan Su. Original code is licensed under the [MIT License](LICENSES/MIT.txt). Original report prose, documentation and figures are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). CC BY 4.0 also covers original derived-data contributions **only to the extent Evan Su holds applicable rights**; no ownership of bare facts or license to third-party source material is claimed. Third-party notices and exclusions remain in force. See the [license scope](LICENSE_SCOPE.md), [file-by-file map](LICENSE_MAP.json), [content review](docs/public_content_review.md), and [Windows/GitHub instructions](docs/windows_github.md). The dated repository-preparation record is in [`validation/repository_address_update.json`](validation/repository_address_update.json).
