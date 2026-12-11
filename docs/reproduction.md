# Tested reproduction scope

The public package has its own **63-check saved-result audit**. It is not the private package’s original 71-check audit, and that original audit is not claimed to pass on this subset.

## Commands from the repository root

Install `requirements.txt` in a Python 3.12 virtual environment, then run:

```text
python scripts/verify_public.py
python scripts/reproduce.py
```

These commands need only public files and documented Python dependencies. No download, archive access, private-path restoration or inference is performed. `verify_public.py` fails on an altered listed file or a numeric mismatch. `reproduce.py` writes:

- `build/reproduced/tables/principal_results.csv`
- `build/reproduced/tables/selected_sensitivity.csv`
- `build/reproduced/tables/local_slopes.csv`
- `build/reproduced/tables/joint_corners.csv`
- `build/reproduced/figures/principal_comparison.png`
- `build/reproduced/figures/local_sensitivities.png`
- `build/reproduced/figures/cumulative_clearance.png`

For a conditional model check, install `requirements-model.txt` and run:

```text
python scripts/check_model.py
```

This reevaluates the unchanged model on 16 evenly spaced saved states, compares stored log target, contact time and 81-node wall outcomes, checks the computational coordinate round trip and runs five original finite-contact tests. No optimization or posterior sampling occurs. Numba’s first compilation can take several minutes; caches stay ignored. The marginalized auxiliary time has a computational placeholder, tested separately from derived physical impact time.

To rebuild the public report, install `requirements-report.txt` and run:

```text
python scripts/build_public_report.py
```

It writes `build/report/technical_report_public.pdf` from the included public content and original analytical figures. PDF creation metadata can differ between builds; scientific text, page structure and figures are the intended invariant, not byte-identical PDF timestamps.

## Environment and results

Clean-directory validation uses a fresh Python virtual environment without system site packages, dependencies installed through the included `requirements-full.txt`, and a fresh extracted copy containing only the proposed public payload. Core tested versions: Python **3.12.14**, NumPy **2.3.5**, SciPy **1.17.0**, Numba **0.65.1**, llvmlite **0.47.0**, Matplotlib **3.10.8**, ReportLab **4.4.9**, Pillow **13.0.0**. The host is Linux x86-64. Full resolved package versions and per-command outcomes are in `validation/`.

The original research provenance records a different numerical stack (including NumPy 2.5.3 and Numba 0.68.0). It is retained as historical provenance. The public compatibility check assesses the current pinned environment against saved values; it does not relabel the original computation or establish exact full-chain replication across software versions.

Windows command equivalents appear in the README and `windows_github.md`. Windows execution has not been tested. Optional raw-source implementations additionally use OpenCV, pandas and PyMuPDF, listed in `requirements-full.txt`; installing them does not make omitted sources available.

## What each check establishes

| Check | Established | Not established |
|---|---|---|
| Manifest hashes | Included payload matches reviewed delivery | Authenticity/validity of source geometry, or arbitrary future added files |
| Principal and selected sensitivity arithmetic | Quantiles, weighted summaries, slopes and corner spreads match saved outputs | A new independent posterior fit or physical geometry bound |
| No-camera comparison | Distance quantiles recomputed within 0.0001 ft; saved wall summary reconciled | Independent reevaluation of all no-camera 81-node wall outcomes |
| R-hat/ESS in saved-result audit | Saved summary extrema agree with saved decision | Diagnostics rerun by that audit, or unconditional uncertainty coverage |
| 16-state model check | Selected-state target/contact/wall compatibility in tested stack | Every possible state, full calibration, or a completed new MCMC run |
| Table/figure rebuild | Included saved derivatives regenerate reported summaries | Independent validation of raw footage or drawings |
| Public PDF rebuild | Complete public edition from included text/plots | Availability of omitted broadcast figures or licensed originals |

Ordinary posterior quantiles use NumPy linear interpolation. Importance-weighted quantiles use the preserved midpoint cumulative-weight convention. Tiny convention differences are not force-matched. Hypothetical scenario weights normalize within each scenario only; no code assigns a distribution across scenarios.

The read-only original model modules retain their historical paths. Use portable `scripts/` commands for the supported public workflow. Full raw-source reconstruction and exact historical continuation are described separately in `full_reconstruction.md`.
