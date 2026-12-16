# Distant solar-system objects in DECam images

This project searches public DECam images for faint objects 180–2000 AU from the Sun, such as undiscovered dwarf planets. It adds up many nights of images along possible orbits. Nothing has been confirmed so far.

## Start here

```sh
python3 scripts/status.py
```

It shows running jobs, free disk, the newest validation and evaluation results, and search progress. It only reads files.

| Read this | For |
|---|---|
| [AGENTS.md](AGENTS.md) | the current best version, the rules, and links to every topic in `docs/` |
| [scripts/README.md](scripts/README.md) | which scripts are live and which are history |
| [PROGRESS.md](PROGRESS.md) | what each earlier version did |
| [docs/archive/](docs/archive/) | the old README and handoffs (results up to 12 December 2026), the 13 December overnight run, the V10 speed-up notes and the old pooled benchmark reports |

Python runs from `.venv`. The detector needs a Mac with Metal. Images and results are in `data/`, which is not in git.
