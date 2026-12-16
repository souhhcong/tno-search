# Attic: scripts from earlier searches

Moved here on 16 December 2026 so that `scripts/` holds mostly live code. Nothing live imports or runs these files; the check covered every Python import, every `name.py` mention in code, the docs and the plans.

Do not start new work from these files. They are kept so that old results can be reproduced and old docs still make sense.

| Prefix | Earlier work |
|---|---|
| `a_*` | candidate A follow-up (`data/decam_single_season/candidate_a`, which stays on this Mac) |
| `plane_*`, `plane_blind.sh` | Milky Way single-image search (stopped) |
| `p9_*`, `fetch_exposures.py`, `vet.py`, `deep.py`, `probe.py` | NSC DR2 search of the Planet Nine region |
| `ztf_*`, `show_motion.py`, `one_night_orbits.py`, `orbit_track_frames.py`, `recovery_plan.py`, `ztf_shift_stack.c` | ZTF pilot and one-night candidates |
| `decam_diff.py`, `decam_search.py`, `decam_inventory.py` | DECam bulge pilot |
| `validation_gaia/horizons/sky/stamps.py`, `known_astrometry/compare/download.py`, `s2_compare.py`, `s1_blind_*.py` | checks from up to 12 December, described in [docs/archive/README_2026-12-12.md](../../docs/archive/README_2026-12-12.md) |
| `v9_accuracy/link_test/replay/seasons/summary.py` | V9 checks, described in [scripts/common/v9/README.md](../common/v9/README.md) |
| `e1_*`, `diagnose_recall.py`, `modal_compare.py`, `modal_patch.py` | one-off E1 and Modal checks |

## Running one

Paths inside these files still say `scripts/NAME.py`, and many find their imports next to themselves. Move the file back first, run it from the project root, then move it here again:

```sh
git mv scripts/attic/NAME.py scripts/ && .venv/bin/python -B scripts/NAME.py ...
```
