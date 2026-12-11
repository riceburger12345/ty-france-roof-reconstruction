# Windows setup and eventual GitHub upload

The author has created and cloned [https://github.com/riceburger12345/ty-france-roof-reconstruction](https://github.com/riceburger12345/ty-france-roof-reconstruction). These instructions use that existing local clone. The 10 December 2026 preparation record precedes the first commit and push; no actual release date has been assigned.

## 1. Extract and verify locally

Extract the ZIP into a new folder separate from `ty-france-roof-project-new` and the private research archives. Do not merge the public folder into the private Git history. Open `ty-france-roof-reconstruction` in VS Code and open **Command Prompt** as the terminal profile.

With Python 3.12 installed:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\verify_public.py
.venv\Scripts\python.exe scripts\reproduce.py
```

Creating `.venv` does not activate it, and activation is unnecessary for these commands. If the `py` launcher is unavailable, use an installed Python 3.12 executable to create the environment. Open the PDF in `reports` and the generated plots/tables in `build\reproduced`.

For the optional model and PDF rebuild checks:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-model.txt -r requirements-report.txt
.venv\Scripts\python.exe scripts\check_model.py
.venv\Scripts\python.exe scripts\build_public_report.py
```

The supplied commands were tested on Linux with Python 3.12.14, not on Windows. They use portable paths and explicit environment Python; Windows/Numba installation is still a platform verification limitation.

## 2. Review the publication decisions

Read `docs\public_content_review.md`, `LICENSE_SCOPE.md` and `LICENSE_MAP.json`. The approved MIT and CC BY 4.0 license texts are already included and apply only within their stated scopes. The selected repository is `https://github.com/riceburger12345/ty-france-roof-reconstruction`. Its real URL is included in the package. No actual release date or DOI has been invented.

The ZIP intentionally contains **no `.git` directory or inherited Git history**. Do not copy old repository metadata, checkpoint archives, new source PDFs, raw footage or correspondence into it. `.gitignore` helps prevent accidental additions but does not replace a content review.

## 3. Copy into the existing clone and make the initial commit

In GitHub Desktop, select `ty-france-roof-reconstruction` and use **Repository > Show in Explorer**. Copy the contents of the extracted public folder into this local clone. `README.md`, `LICENSE`, `analysis/`, `data/` and `reports/` should be directly inside the clone, not inside another nested repository folder. If applying the small repository-address update ZIP, extract it separately, copy its contents into the same clone and replace the matching files; the update needs no deletions.

Return to GitHub Desktop and inspect **Changes**. A fresh complete snapshot contains 187 reviewed files. Keep the prepared `.gitattributes` and `.gitignore`; generated `build/`, environments and caches are excluded. The public ZIP contains no Git history. Use the existing clone's Git metadata and the selected author identity.

Enter **Add public Ty France reconstruction study** as the commit summary, then choose **Commit to main**. This records the snapshot locally.

## 4. Push to the existing GitHub repository

In GitHub Desktop, use **Publish branch** or **Push origin**, whichever is shown for the initial branch. The remote must be `https://github.com/riceburger12345/ty-france-roof-reconstruction`. This action uploads the committed files to the public repository; it was not performed by the package preparer. Refresh the GitHub page afterward and confirm the README and report are present at the top-level paths shown in the package.

If using Git commands in this already-cloned repository instead, after reviewing the staged files:

```bat
git add .
git status --short
git diff --cached --stat
git commit -m "Add public Ty France reconstruction study"
git push -u origin main
```

The repository URL is already recorded in `CITATION.cff`. When a dated Version 1.0.0 release is actually created, add its verified date to the citation metadata and final release notes, then refresh affected content-review/manifest records. Do not use the licensing or repository-preparation dates as a release date. The dated earlier preparation records remain historical snapshots.

An intentional edit of a manifest-listed file causes the delivered hash check to report a mismatch. Preserve the original snapshot as evidence and refresh the manifest only after reviewing the edit.

Official instructions: [cloning with GitHub Desktop](https://docs.github.com/en/desktop/adding-and-cloning-repositories/cloning-and-forking-repositories-from-github-desktop), [committing and reviewing changes](https://docs.github.com/en/desktop/making-changes-in-a-branch/committing-and-reviewing-changes-to-your-project-in-github-desktop), [syncing a branch](https://docs.github.com/en/desktop/making-changes-in-a-branch/syncing-your-branch-in-github-desktop).
