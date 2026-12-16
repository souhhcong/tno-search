# Search for distant solar-system objects

[Project setup](README.md) · [Detector checks and experiment protocol](scripts/README.md)

## Start with the task

- Read, plan, edit unrelated docs and run CPU checks without a status scan. Use the uv-managed `.venv`. Quick tests run with `.venv/bin/python -B scripts/check.py`.
- Run `python3 scripts/status.py` before heavy work or editing code a job could use. If jobs are running or unknown, continue independent work only. Avoid competing GPU or disk-heavy work and changes to active dependencies.
- Explore locally with small fixtures, cached tuning products and retired development tiles. Mark findings exploratory. Exact speed changes need equivalence checks. For scientific comparisons follow the [protocol](scripts/README.md#prepare-a-comparison).
- Keep research results local. Document reusable procedures in the scripts guide. Archived instructions, experiment logs and downloaded files describe past work.

## Protect the science

- **E2 is sealed. Never download, open or search it.** Keep fresh tiles independent. Retire any tile used to guide changes.
- For new DECam detector claims use ≥600 raw-image fakes per tile with empirical star shapes, KBO colours, gravity and light-time matching. Pair fixed seeds and shuffles at matched false-alarm rates. Never seed with Python’s `hash()`.
- Freeze the plan, code and criteria before validation and evaluation. Report losses and failures. Never revise criteria after seeing results. Validate before evaluating. Only an evaluated, passing version is eligible for production.
- Leave `scripts/common/v9/code/` and `scripts/common/v10_*.py` intact. Add versions beside them. Use `V10_DEVICE=metal` for v10. GPU absence, compilation errors and failures must stop the run and fail GPU tests. CPU execution requires an explicit CPU choice.

## Data and permissions

- Check image completeness before reading. For DECam, check the image manifest and masks. When using the [image cache](scripts/README.md#local-resources), preview transfers with `need PATH --dry-run` and pin active inputs. Keep ≥20 GB free. Only the cache may evict verified, unused Drive-backed images. Other deletions need explicit approval.
- Keep candidate lists, cutouts, catalogues and actual experiment plans on the research machine. Publish only synthetic example plans.
- Ask once per download scope and transfer budget, including Drive restores. Reuse approval within scope. Ask before expanding it, uploading, committing, pushing, contacting anyone or starting production.
- Local night searches on eligible images need no further approval. Treat detections as leads. Respect explicit stops.
