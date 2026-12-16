# Distant solar-system objects in DECam images

We combine nights of public images along possible orbits to look for objects 180–2000 AU from the Sun. **No object is confirmed.**

## Choose a task

| Task | Start here |
|---|---|
| Local work or permission questions | [Project rules](AGENTS.md) and [live scripts](scripts/README.md) |
| Check jobs, disk, frozen results and search progress | `python3 scripts/status.py` or add `--all` |
| Explore a detector idea or optimize speed | [Experiment protocol](docs/experiments.md), [tuning](docs/tuning.md), [speed](docs/speed.md) |
| Design a test or quote depth | [Fakes](docs/fakes.md), [validation](docs/validation.md), [evaluation](docs/evaluation.md) |
| Select tiles or manage images | [Seasons](docs/seasons.md), [image cache](docs/data.md) |
| Follow up a detection | [Night searches](docs/night-search.md) |
| Explore other data | [Survey comparisons](docs/surveys.md), [Rubin feasibility](docs/rubin.md), [HSC work stopped](docs/hsc-deep-plan.md) |
| Reconstruct earlier work | [History](PROGRESS.md), [archives](docs/archive/), [rules audit](docs/rules-audit.md) |

## Search status · 16 December 2026

- **Best evaluated detector** — `v17_tier1_v2` (preset `v17_tier1_v2_d12`). It passed Validation 4 and [Evaluation 3](docs/evaluation.md) on eight tiles, recovering 2,832 of 4,800 against 2,556 for `v10_baseline`. Production still needs approval. Earlier failures remain recorded in the test logs.
- **Next evaluation** — `v18` passed [Validation 5](docs/validation.md) on five-season E1. Against v17 it recovered 456 vs 442 of 600 near objects and 446 vs 443 farther out. Three-season performance remains untested.
- **Follow-up** — E1 `t-05+02` and X3 `t-05+03` remain open. See [night searches](docs/night-search.md) for rejected leads and the independent tests.

Use the uv-managed `.venv` for project scripts. The detector uses Metal on macOS. Local images and results under `data/` are outside Git.
