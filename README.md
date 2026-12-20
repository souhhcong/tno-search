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
| Explore other data | [Survey comparisons](docs/surveys.md), [Rubin feasibility](docs/rubin.md), [HSC work stopped](docs/hsc-deep-plan.md), [next DECam fields for Planet X2](docs/hsc-deep-plan.md#next-decam-fields-to-search-for-planet-x2-16-december-2026) |
| Reconstruct earlier work | [History](PROGRESS.md), [archives](docs/archive/), [rules audit](docs/rules-audit.md) |

## Search status · 16 December 2026

- **Best evaluated detector** — `v17_tier1_v2` (preset `v17_tier1_v2_d12`). It passed Validation 4 and [Evaluation 3](docs/evaluation.md) on eight tiles, recovering 2,832 of 4,800 against 2,556 for `v10_baseline`. Production still needs approval. Earlier failures remain recorded in the test logs.
- **Production 3-season field builder** — `v33_field` (`v22` blocked-strip streaming + `v27_three`) passed `validate_v33_field` (2 tiles: E1, X3) and `evaluate_v33_field` (3 E1 tiles; pooled 2,084 → 2,079 main and 1,981 → 1,972 near of 3,000 fakes, clean sky 0 → 1 on one tile and 0 → 0 on four). Promoted to production on 20 December 2026 via `multiseason_search_v27.py` (default `--mode auto` uses `v33_field` for multi-tile 3-season field runs, and per-tile `v20_builder` otherwise). Five-season fields remain untested on `v33_field`.
- **Faster runner** — `v17_fast` runs the same detector. It matched `v17_tier1_v2` exactly in [Validation 6](docs/validation.md) on fresh E1 `t-02+04`, and in 8 rounds on used tiles in [speed.md](docs/speed.md). It is not evaluated, and X1 and X2 are untested.
- **Next evaluation** — `v18` passed [Validation 5](docs/validation.md) on five-season E1. Against v17 it recovered 456 vs 442 of 600 near objects and 446 vs 443 farther out. Three-season performance remains untested.
- **Planet X2 short stacks** — `x2_shortstack` passed its frozen [validation](docs/validation.md#x2_shortstack-validation-1-f21701-t-04-02-and-t03-01-17-december-2026--passed) on fresh f217−01 sky (2014 VR, two tiles). It recovered 85% of fakes brighter than r 24–24.5, and 50% at about r 25.1. It then [failed evaluation 1](docs/validation.md#x2_shortstack-evaluation-1-f19902-and-f18301-17-december-2026--failed) on fresh fields: f199−02 recovered 73% and 70% against 80% needed. f183−01 stopped on a band with a single exposure. A diagnosis found that the search recovered every fake the data allowed. The shortfall came from thin night coverage and frames about 0.6 mag shallower than the archive records implied. It is not eligible for production. [v2](docs/tuning.md#x2_shortstack-v2-on-retired-tiles-17-december-2026--exploratory) builds each night's template from the other nights only. On retired tiles it handled f183−01 and found 1–2% more fakes, and it is not yet validated.
- **Follow-up** — E1 `t-05+02` and X3 `t-05+03` remain open. See [night searches](docs/night-search.md) for rejected leads and the independent tests.

Use the uv-managed `.venv` for project scripts. The detector uses Metal on macOS. Local images and results under `data/` are outside Git.
