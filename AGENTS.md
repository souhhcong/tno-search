# Search for distant solar-system objects

Docs: [README](README.md) · [Status](docs/status.md) · [Live scripts](scripts/README.md) · [Rubin](docs/rubin.md) · [Experiments](docs/experiments.md) · [Image cache](docs/data.md)

Use `.venv/bin/python -B` (quick tests: `.venv/bin/python -B scripts/check.py`). You have broad autonomy across both DECam and Rubin work to choose methods, tools, and workflows; older frozen protocols (such as `docs/experiments.md` or `scripts/rubin/plans/survey_3.md`) are optional references, not mandatory gates.

- **Verify any claimed detection (DECam and Rubin):** treat every detection or linked tracklet as an unverified lead until independently confirmed — crossmatch against known objects (MPC/Horizons/SkyBoT/Fink), check for false positives (cutouts/residuals/artifacts for DECam; bound-orbit fit, astrometric/photometric consistency, and chance-link or static-source checks for Rubin alerts), and confirm on independent images or epochs (e.g., archival DECam/PS1 pixels or independent Rubin nights), reporting negative or inconclusive checks honestly.
- **Hard boundaries:** E2 is sealed (never download, open, or search it); keep `candidate_a`, cutouts, unpublished Rubin leads (`data/rubin/`), `scripts/outreach/`, and `.env`/Fink credentials local; ask before pushing, uploading, or contacting anyone.
- **Leave the code easy for the next agent to understand.** How is your call; these usually help here:
  - One live version of each thing, edited in place and named for what it does, not by version number. Git keeps the old ones.
  - Choices passed in where they are used (such as `ControlBatch(masked, THREE)`), so the code you read is the code that runs. Replacing functions at run time is handy for tests and quick trials, but hard to follow in live code.
  - Finished experiments folded into the live code or removed, with the result noted in [status](docs/status.md).
  - Code that explains itself through clear names, small functions and simple structure. If it needs a comment to be understood, try rewriting it first. Keep comments for what code can't show, such as a measured result or a hardware quirk.
  - Tests that pin behaviour, so others can change the code with confidence.
  - Start from the [map of the live search](scripts/README.md#how-the-live-search-fits-together), and update it when the structure changes.
- **Look for images in this order: this Mac, then Google Drive, then the archive.** Do this before sizing or proposing any download, and count only what the first two lack. Match exposure and CCD against local files (also other fields' and tests' folders under `data/`) and `data/common/drive_manifest/`, then restore with [`image_cache.py need`](docs/data.md).
- Use [`cross_archive.fetch`](scripts/README.md#download-decam-images) for NOIRLab CCDs. Above 1 GB total, use the project’s optimized `scripts/common/modal_ccds.py` worker, including for smaller batches. Pass the full transfer estimate as `total_bytes`. If the worker is missing or fails, stop and report it. Do not substitute a custom worker or direct downloads. Keep object lists, coordinates and cutouts local. Send only worker code and public file identifiers, checksums and CCD selections to Modal. Ask once for the download scope and budget including retries, and get approval for worker uploads. Reuse approval within scope.
