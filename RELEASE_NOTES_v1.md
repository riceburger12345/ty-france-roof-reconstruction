# Version 1.0.0 — draft release notes

**Draft notes for Version 1.0.0.** Repository: [https://github.com/riceburger12345/ty-france-roof-reconstruction](https://github.com/riceburger12345/ty-france-roof-reconstruction). No dated/tagged release is recorded in this preparation. Licenses were applied with the author's approval on 15 November 2026; this is a licensing-update date, not a release date.

This release packages Evan Su’s completed independent Ty France roof-reconstruction study. Its principal finding remains **351.3 ft median**, **333.6–367.6 ft central 90%**, and **25.2% joint fair-wall clearance**, **conditional on nominal drawing geometry and excluding unresolved installed/loaded 3BL/4BL geometry uncertainty**.

Included: a public technical-report edition; preserved scientific model/calibration/inference/sensitivity source; prepared numeric inputs and principal posterior state; outcome/weight data for the selected geometry diagnostics; original plots; portable verification/reproduction scripts; source-availability and methods documentation.

Scientific changes: **none**. No new posterior, replacement clicks, geometry prior or inferred deformation bound was created. The hypothetical diagnostics are not pooled. Historical camera and incomplete-sampling results are labeled separately.

Editorial/publication changes: author and independent-student attribution; event-source identification; two broadcast-containing report figures omitted; private-package paths and instructions replaced by public equivalents; restricted sources and private storage metadata excluded. See `docs/public_edition_changes.md`.

Validation: see `docs/reproduction.md` and `validation/clean_run.json` for the completed clean-directory run, exact dependencies and scope. The public audit is not the original private 71-check audit. Full source-to-posterior reconstruction requires separately obtained inputs and continuation artifacts.

Known limitations: normally loaded roof geometry remains unbounded; model-form and camera/wall assumptions remain as reported; exact historical-to-event geometry is not independently surveyed; Windows commands are provided but Windows execution was not tested. Future evidence belongs in a separately documented scientific revision.

## Approved licensing update (15 November 2026)

Added the complete MIT and CC BY 4.0 texts, a human-readable scope statement and an explicit file-by-file license map. MIT covers original code; CC BY 4.0 covers original report prose, documentation and figures, and original derived-data contributions only to the extent the author holds applicable rights. No ownership of bare facts or grant over third-party source material is asserted. All third-party notices/exclusions are retained.

Updated README, citation metadata, public-report source/PDF, review records and upload instructions to reflect the applied licenses. Refreshed manifests and repeated public-only clean-extraction checks. Scientific implementations, input/observation arrays, numerical result files and figures are byte-identical to the previously prepared package. No private archive was edited.

At the time of the 15 November licensing update, the package was unreleased and the repository URL and actual release date were unassigned. No remote repository, push or publication occurred as part of that update. Its historical preservation and test records remain in validation/licensing_preservation.json and validation/clean_run.json.

## Repository-address preparation (10 December 2026)

The author created and cloned [https://github.com/riceburger12345/ty-france-roof-reconstruction](https://github.com/riceburger12345/ty-france-roof-reconstruction). Repository references, citation metadata, report cover and initial-upload instructions were updated before the first commit and push. No release date or DOI was assigned. Scientific content and protected files are unchanged. The current preservation and verification record is `validation/repository_address_update.json`; the earlier licensing records are retained as historical evidence.
