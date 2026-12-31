# Which scripts are live

Paths are relative to `scripts/`. Run everything from the project root with `.venv/bin/python -B`.

## Layout

Code and data are grouped by the work they belong to. `data/` has the same groups.

| Folder | What is in it |
|---|---|
| `common/` | used by several kinds of work: image cache and Drive, downloads, map building (`v10_*`, `v16_*`, `v9/code/`), fakes (`orbits.py`, `psf_stamps.py`), known-object lookups, the refactor tool |
| `decam_multi_season/` | the multi-season DECam search, one folder per stage ([below](#how-the-live-search-fits-together)) |
| `rubin/` | Rubin alerts: linking, orbits, and checks in DECam ([docs/rubin.md](../docs/rubin.md)) |
| `hsc/` | Search of a Subaru deep field from its source lists ([plan](../docs/hsc-deep2-3-search-plan.md)) |
| `south/` | Search for dwarf planets in the NOIRLab catalogue of the far south ([plan and results](../docs/south-dwarf-plan.md)). **Sky:** `catalogue.py` downloads patches, `west.py` the western area, `east.py` the sparse non-DES eastern tiles (`east_tiles.csv`), `plane.py` the tiles around the Milky Way (`plane_tiles.csv`), `sparse_south.py` the sparse fields still to be searched (`sparse_south_tiles.csv`, not joined yet); `area.py` joins the others; `shape.py` backfills NSC DR2 morphology columns (`class_star`, `asemi`, `bsemi`, `kron_radius`) as row-aligned sidecars (`shape.parquet`, `stars_shape.parquet`). **Rule:** `detections.py` cleans, `coverage.py` knows which exposures cover a place, `search.py` links (`triples.c`/`triples_gpu.*` finds 200-day and long-arc starts on Metal with CPU fallback, `doublets.py`/`doublets.c`/`doublets_gpu.*` pairs short within-season doublets across seasons on Metal with CPU fallback, `rubin/season_gpu.py` extends them), `visibility.py` asks if a link should have been seen more often. [`recovery.py`](south/recovery.py) runs the [multi-pass search](#southern-catalogue-linking) on each watched plane. **Tests:** `simulation.py` makes dwarf planets, `night_test.py` tested the rule on patches, `kept_asteroids.py` counts the known asteroids that the catalogue lost. **Masked bodies:** `mark_jobs.py` lists an area's exposures, `marks_modal.py` runs on Modal and measures what their masks mark as seen once with `marks.py`; `mark_results.py` scores them against known asteroids ([pilot](../docs/south-dwarf-plan.md#pilot-measuring-the-masked-marks)); `mark_links.py` turns them into rows of `marks.parquet`, which an area with `marks=True` links too, and compares that with the catalogue alone. **Search:** `run.py AREA clean`, `bodies`, `chance`, `link`; then `leads.py` compares the links with known objects (a Skydex object with a similar orbit is settled by its posted positions, and only "same object" makes a lead known) and `pictures.py` looks at them in images (`followup AREA` plans 5+-night checks and names every lead it skips as known) |
| `binaries/` | the orbit of Makemake's moon and its crossings in public photometry: `moon_orbit.py` fits the orbit, `moon_events.py` lists the crossings, `moon_all.py` tests all telescopes together ([results](../docs/makemake-moon.md)) |
| `planet_x2/` | HSC-SSP and survey coverage of Planet X2's band ([docs/hsc-deep-plan.md](../docs/hsc-deep-plan.md)) |
| `precovery/` | looks for an object seen at two old positions, by stacking DECam images along every orbit through them: `track_images.py`, `reference_stars.py`, `track_maps.py`, then `track_stack.py` ([docs/precovery-iras-akari-plan.md](../docs/precovery-iras-akari-plan.md)). For a body seen once: `track_images.py --target`, `wide_maps.py`, then `one_point_stack.py` ([docs/precovery-akari-bound-orbits-plan.md](../docs/precovery-akari-bound-orbits-plan.md)) |
| `kbmod_compare/` | the KBMOD comparison |
| `outreach/` | summaries for other teams (not in git: it holds unpublished candidates) |
| `attic/` | scripts nothing live uses ([attic/README.md](attic/README.md)) |

Every script that calls `codepaths.add()` runs under [memory_guard.py](common/memory_guard.py): it stops itself above 16 GB, and when all
project processes together pass 24 GB the largest one stops, with exit code 86. Raise a limit for one job with `MEMORY_PROCESS_GB` or `MEMORY_TOTAL_GB`.

The top level holds `status.py`, `results.py`, `progress.py` with its page, `check.py`, `codepaths.py` and their tests. In `data/`, `data/common/` holds the images (`field_runs`, `s2_raw`), the image cache and the Drive manifests, and `data/surveys/` holds other teams' lists.

**Imports.** A script finds modules in any group through `codepaths.py`. Start a new script with:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
```

Module names are unique across the groups, so `import linker` or `from detector import THREE` works from anywhere. Tests sit next to their code and `check.py` finds them in every group.

**Moving or renaming.** Use `common/refactor.py`, not `git mv`. It rewrites imports, paths and `sys.path` lines and then checks that every import still loads the same file. For `data/` folders it also retargets links and the paths stored in data files (see its docstring).

## Routine checks

| Task | Script |
|---|---|
| See what is running, free disk and what passed | `status.py` |
| Compare the fakes found, false alarms and run time of every main method | `results.py`, from [docs/results.csv](../docs/results.csv) |
| Follow runs live in a browser, with speed and time left | `cd scripts && python3 progress.py`, then http://127.0.0.1:8765. Give a run a `progress.json` as its docstring shows |
| Run the quick tests (CPU, about 10 s) | `check.py`; `--gpu` and `--all` only when no job runs |
| Restore or free images | `common/image_cache.py`, `common/drive_bundles.py` ([docs/data.md](../docs/data.md)) |

## Download DECam images
Use [`cross_archive.fetch`](common/cross_archive.py) for approved NOIRLab CCD downloads. Supply the full estimated NOIRLab payload in bytes as `fetch(plan, total_bytes=estimate)` for every batch and resume. The image cache passes its combined archive estimate across folders. Drive restores have their own cache path.

Above 1,000,000,000 bytes, the dispatcher uses the [optimized Modal worker](common/modal_ccds.py). It screens workers for latency, distributes files from a shared queue, and verifies each bundle on this Mac. Smaller requests can use the direct path. A missing worker, a failed run or missing output stops the large transfer. Resolve the failure and resume with the original total. Existing CCDs are skipped. Standalone download scripts are for their original workflows.

For a header-first search, use the same worker with `[key, "hdr", image_md5, null, []]` jobs. Check the returned exposure numbers and select CCDs locally before submitting the image and mask jobs. The worker module documents the job format and CLI.

For known-object cutouts, a tested focal-plane model can skip a separate header request. Calibrate CCD centres from archived pointing metadata and complete headers. Hold out entire exposures, including every object in each exposure, and compare both the CCD name and the FITS extension number against the full WCS. An absent chip can shift all later extension numbers. Use the header path for unfamiliar processing versions, changes in layout, large gaps in calibration coverage, or positions near a chip boundary. If any object is ambiguous, fetch the header for the entire exposure.

The predicted CCD is only a download choice. Check the delivered exposure ID, filter, CCD names, data checksums and matching mask. Use the returned image WCS to compute the actual pixel location for every cutout. If the prediction fails, fetch the full header and account for new requests against the original transfer limit.

Follow the [approval and data rules](../AGENTS.md) before transferring. A routing estimate does not enforce a spending or byte limit. Include retries and whole-file requests in the budget. Keep object matching and cutout extraction local.

## Inventory known objects across DES seasons
With a local copy of the DES Y6 orbit table, flux index and per-object HDF5 files, run

```sh
.venv/bin/python -B scripts/decam_multi_season/verify/kbo_inventory.py data/decam_single_season/validation_s1 data/kbo_inventory/catalogue.json
```

The offline command checks the release and file hashes, excludes positions within 1.3° of the sealed field centre and writes a new local file. It retains all dynamical classes and counts each exposure once per object. A season starts at MJD 56800 plus an integer multiple of 365.25 days. Nights change at 15:00 UTC. Compare `seasons` (any coverage), `repeat_seasons` (at least two exposures) and `repeat_night_seasons` (at least two nights). A strong season has at least one unclipped measurement with finite flux, finite positive uncertainty and flux divided by uncertainty ≥5. These catalogue measurements do not establish independent recovery or availability of local images and masks.

## How the live search fits together

`decam_multi_season/` has one folder per stage. Files are named for what they do. A version number (`v27_three`, `multiseason_v27/`) names a detector or its saved results, never a file.

| Folder | Stage | Start with |
|---|---|---|
| `run/` | start a search | `search_des.py` (DES fields), `search_x2.py` (Planet X2 fields) |
| `maps/` | raw images to nightly maps | `zero_points.py` first measures every exposure from DES DR2 stars (DES fields) or Pan-STARRS stars (Planet X2 fields), and maps, fakes and `confirm.py` use that value instead of the header's. `image_cache.py` and `cross_archive.py` download a missing star list while they fetch the images. `tile_builder.py` builds one tile. `des_strips.py` and `x2_strips.py` build a whole field in strips, sharing `field_strips.py` and `sky_grid.py`. `strip_tiles.py` reads tiles for the 130–180 AU search straight from masked strips |
| `detect/` | nightly maps to candidates | `detector.py` holds the live settings (`THREE`), `linker.py` the search they steer |
| `verify/` | check leads | `triage.py`, then `confirm.py`. Nothing is a detection before that |
| `evaluate/` | measure the detector | `bench_run.py` compares two detectors |
| `evaluate/` | compare near DES stamp filters | [near_stamps.py](decam_multi_season/evaluate/near_stamps.py) builds examples, [near_verifier.py](decam_multi_season/evaluate/near_verifier.py) fits and scores them with [stamp_cnn.py](decam_multi_season/evaluate/stamp_cnn.py) |

### DES at 130–180 AU

Run `.venv/bin/python -B scripts/decam_multi_season/run/search_near.py tiles.json results.jsonl` on this Mac.
The manifest is a JSON array with one object per tile. Give each object's `field`, `tile`, `ra` and `dec` as
in the DES tile plan and two local nightly NPZ paths, `anchor` (eight 2016 nights) and `extra` (at least eight
other 2016 nights). Both must be centred on that tile, with 6524 × 4408 pixels at 0.5″ and MJD reference 57702.
The command selects the eight extra nights nearest that epoch. It reads prepared maps and writes a new local
file with one result per line. Any leads require independent verification.

`detect/near_des.py` scans two chronological halves, tests nearby full tracks on sixteen nights on Metal,
then refines up to 1,000 peaks. It packs only the part of the maps its tracks reach. The shuffle controls reuse the motion bank. Early stopping proves an empty
result using the full control area. A null cutoff means only a lower bound was needed. Use `--full-controls`
for calibration, including fake recovery measured against an uninjected tile. This separate search uses the
whole 5 per square degree budget. Recalibrate before pooling it with the farther search.

To search a field from its strips without writing tile maps, use `maps/strip_tiles.py`. `StripMasks` masks each strip once,
`covers` says when the strips under a tile are ready, and `tile` gives a layer that `sample_masked` or a `ControlBatch`
reads directly. `StripFeed` builds and masks the strips on a thread while the tiles before them are searched, and
`near_des.prepack` prepares the next tile's maps. Only a border of about 20 pixels at the edge of the tile maps can differ from masking each tile. The E1
run in `work/near-field/field.py` (local) is the example.

For a whole field of comparable tiles, use the experimental shared cutoff with
`.venv/bin/python -B scripts/decam_multi_season/run/search_near.py --field-controls tiles.json field.jsonl`.
List one DES field with distinct tiles and distinct map paths. This changes the statistical calibration.
Use a clean manifest without injections. Each tile gets the same number of shuffles, 1 for 31 or more tiles
and otherwise 31 divided by the tile count rounded up. A single tile uses the normal early-stop search.
Seeds follow sorted tile names. Results are written after sampling the field.

The field cutoff (`tail_cutoff`) is fitted to all unrounded shuffle scores above 6.0 and their summed covered area. A tile whose 10th highest
control score (rank 10 × number of shuffles) exceeds the field median of that statistic by more than 0.5
gets individual calibration instead. Its scores and area are excluded from the pool. Inspect `calibration`,
`controls_above`, `field_control_area_deg2` and the noisy tiles before interpreting a field. Individual
reruns include their initial sample in elapsed time and report its count separately in `pilot_controls_run`.
The 5 per square degree target applies to the pooled area. Rates can vary between tiles.
Keep the default individual mode for comparisons and use `--full-controls` to audit a tile.

### Local CNN experiment at 130–180 AU

The [experiment plan](../docs/near-cnn-plan.md) uses a single centre row of C1 and C3 for fitting, C2 for calibration and E1 for evaluation. This is an offline comparison. The search and independent verification do not load a model.

The local inputs are `work/near-cnn/{c1,c3,c2,e1}.json`. Each JSON contains `field`, the full field's `rows` (tile, field, ra, dec, seasons), and `plans`, the two eight-night `field_strips.Layer` plans in order. Each plan maps exposure keys to [image metadata, mask metadata, chip-to-local-image-path map]. The original local export used `work/near-cnn/manifest.py` and the near-field runner. Each output field directory has its own manifest copy. The examples contain detector-selected 49×49 nightly maps and injection indices, with −1 reserved for shuffles. Keep all of them under ignored local storage.

On a Metal Mac with the project environment, use a new model directory for each fit. The example below reuses completed stamp files. Use a fresh examples directory with new manifests if inputs or collection settings change.

```sh
root=work/near-cnn
bench=scripts/decam_multi_season/evaluate
uv pip install --python .venv/bin/python --target "$root/packages" mlx==0.33.0
for field in c1 c3 c2 e1; do
    V10_DEVICE=metal .venv/bin/python -B "$bench/near_stamps.py" "$root" "$field" || break
done
for stage in fit calibrate evaluate; do
    PYTHONPATH="$root/packages" .venv/bin/python -B "$bench/near_verifier.py" "$stage" "$root" "$root/model" || break
done
PYTHONPATH="$root/packages" .venv/bin/python -B "$bench/near_verifier.py" rank work/near-field/c1/field "$root/model" > "$root/c1_scores.json"
```

The network samples every other pixel, including the centre. It sees signal-to-noise and relative weight in each night and in the stack. Shared filters with mean and max pooling over nights hide the shuffle order. The combined network also sees the seven physical measurements used for logistic regression. Training balances positive and negative examples within 0.1-wide detector score bins.

`report.json` gives the C2-calibrated results on E1. Its `descriptive_roc` compares rankings at equal E1 retention and supplies no operating thresholds. The `rank` command reads `verify_clean.json` and its matching `verify/*.npz` files, then prints raw scores in descending CNN order. These scores are for inspection only. A high score has no interpretation as a discovery probability.

#### Peak normalization

The [paired comparison](../docs/near-peak-plan.md) reuses the centre rows of C1, C3 and C2 and evaluates on separate E1 rows in `e1_peak_test`. With the same `root`, `bench` and MLX environment as above, run these steps once in order.

```sh
V10_DEVICE=metal .venv/bin/python -B "$bench/near_stamps.py" "$root" e1 --peak-test
PYTHONPATH="$root/packages" .venv/bin/python -B "$bench/peak_comparison.py" fit "$root" "$root/peak-models"
PYTHONPATH="$root/packages" .venv/bin/python -B "$bench/peak_comparison.py" evaluate "$root" "$root/peak-models"
```

For each training seed, `peak_comparison.py` pairs `original.safetensors` with `near_verifier.images(stamps)` and `scaled.safetensors` with `images(stamps, normalize_peak=True)`. The latter rescales all nights and the stack together before clipping. The relative weights stay unchanged. In `peak-models/report.json`, positive paired differences favour peak scaling. Each model uses its own C2 thresholds. The original ranking command and live verifier are unchanged.

#### Dual-input CNN

The [dual-input comparison](../docs/near-dual-plan.md) trains both baselines and a third network using the original signal, relative weight and peak-scaled signal, in that order. It tests on separate E1 rows −02 and −03. Use the same environment and examples folder as above.

```sh
V10_DEVICE=metal .venv/bin/python -B "$bench/near_stamps.py" "$root" e1 --dual-test
PYTHONPATH="$root/packages" .venv/bin/python -B "$bench/peak_comparison.py" fit "$root" "$root/dual-models" --dual
PYTHONPATH="$root/packages" .venv/bin/python -B "$bench/peak_comparison.py" evaluate "$root" "$root/dual-models" --dual
```

In `dual-models/report.json`, `descriptive_roc` reports strong recovery and shuffled rejection at equal faint retention on E1. The `methods` and `dual_vs` entries instead use thresholds fixed on C2. Positive differences under `dual_vs` favour the dual model. The three seeds use the same test tiles.

### Standard multi-season search

One tile goes through them like this:

1. `run/search_tile.py` gets the maps, masks star residuals (`maps/star_mask.py`), runs the real search and up to 31 noise controls (`fast_search`), sets the cutoff and writes `result.json`. Both entry points use it. A field outside DES is passed in as its `source`, a `fake_tiles.Field` that says where its images are and how its nights are used (`search_x2.X2Field`).
2. Each search is `linker.search_v17`: it finds starting points in the anchor season, links them across seasons and vets the results. `linker_gpu.py` holds its GPU calls.
3. The detector reaches the search through `ControlBatch(masked, THREE)`. Without it you get the plain v17 search.

Still patched at run time: the map builders (`tile_builder.py`, `strip_builder.py`) and `search_radial.py`, which replaces parts of `search_tile`.

## The detector loop

To try a new detector, write a `detector.Detector` with your settings and compare it with the live one: `bench_run.py dev --cand module:NAME`. The finished v19–v34 experiments are [in git history](attic/README.md#deleted-experiments).

See the [experiment protocol](../docs/experiments.md) for development tiles, inventory, preflight and read-only rescoring.

| Task | Script |
|---|---|
| Compare two detectors | `decam_multi_season/evaluate/bench_run.py` (`dev` on retired tiles, `inventory` then `holdout` on fresh sky, `report`, `retire`, `arms`) |
| Retired tile/field registry | `decam_multi_season/evaluate/dev_tiles.py` (reads `development.json`, supports field-level keys like `"c2"`) |
| Search real sky | `decam_multi_season/run/search_des.py` (`v27_three`, every setting in `decam_multi_season/detect/detector.py`; builds multi-tile 3-season fields in strips with `des_strips`, other tiles one at a time with `tile_builder`); `search_tile.py`; `search_radial.py` for the five-season tiles |
| Add a fresh overnight field to the v17 search: fetch its 2015/2017 CCDs, then `search_tile.py plan --fields FIELD` | `decam_multi_season/run/fresh_field.py` |
| Fetch CCDs through Modal workers (used by `cross_archive.fetch` for transfers over 1 GB, and by `south/marks_modal.py` to measure files without fetching them; [docs/data.md](../docs/data.md)) | `common/modal_ccds.py` |
| Grade an object as a lead, a detection or ready to report ([standard](../docs/detection-standard.md)) | `common/detection_standard.py` |
| Check a link between tracklets or designations against the MPC's [acceptance criteria](../docs/mpc-criteria.md) | `common/mpc_criteria.py` |
| See or measure the S/N each telescope and depth needs ([results](../docs/snr-intervals.md)) | `common/snr_intervals.py` |
| Triage leads, crossmatch SkyBoT (field centre only), and check unused archive epochs | `decam_multi_season/verify/triage.py` |
| Stage-2 unused-epoch pixel confirmation (plan, masks, Modal fetch, static-star veto, fake power) | `decam_multi_season/verify/confirm.py` |
| Check long paths against real KBOs and full gravity | `decam_multi_season/verify/path_check.py` (orbits), `test_path_check.py` |
| Run real faint-KBO sanity checks (scoring/ring vetting, fake calibration, verifier) | `decam_multi_season/verify/kbo_sanity.py` (also `bench_run.py kbo`) |
| Compare with KBMOD on the tuning tile | `kbmod_compare/kbmod_bench.py` (local), `kbmod_compare/kbmod_modal.py` (Modal GPU) |

### Faster local v17 night searches

After [image preflight](../docs/data.md), run a named tile from the local v17 plan with

```sh
V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/run/search_tile.py v17_fast e1_t-04+02
```

Supply additional field_tile names to run them in sequence. Omitting names selects the full local plan. The runner resumes completed tiles under `data/decam_multi_season/multiseason_v17_fast/`, separate from the original results. It stops on errors. See [timings and limits](../docs/speed.md).

Each tile builds its three layers in one worker process (`tile_builder.py`), which exits after the tile; a failed build stops the run. The maps are read with `map_files.py` and masked in place, and the clean maps are read again only for cutouts. Each tile keeps one set of lower-resolution Metal maps and map wrappers for its real search and controls. The CPU refines single-season candidates while Metal links seasons. The batch ends before the next tile starts. The profiling and paired-timing scripts behind the [timings](../docs/speed.md) are [in git history](attic/README.md#deleted-experiments).

To check a speed change, run `V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/evaluate/parity_set.py check --quick` while iterating, and the full `check` before recording a timing claim. It compares the fast path with saved fingerprints of the plain search on 15 fixed rounds ([speed-parity set](../docs/speed.md#speed-parity-set)).

On a tile where no peak can pass the cutoff, `early_stopped` is true, `cutoff` and `controls_above` are null and `cutoff_lower_bound` rules out every real peak. `controls_run` and `control_area_deg2` describe only the controls actually run. Use the original runner for complete control distributions or calibration.

## The current detector (v17, and v18 on top of it)

All in `decam_multi_season/` unless a folder is given.

| File | Job |
|---|---|
| `linker.py` | the search, its settings (`V17Config`) and the orbit linker |
| `linker_gpu.py`, `linker_gpu.*` | the GPU scan |
| `star_mask.py`, `linker.c` | masks fixed residuals such as star halos |
| `presets.py` | named settings (`PRESETS`) |
| `radial_linker.py`, `radial_gpu.py`, `radial_gpu.metal`, `radial_linker.c` | `v18`: adds motion toward or away from us |
| `season_layers.py`, `season_gpu.py` | older, but v17 uses `SeasonLayer` and other parts of them |
| `common/v16_process.py`, `common/v10_process.py` | turn raw images into nightly maps |
| `prepare.py`, `common/orbits.py`, `common/psf_stamps.py` | make fakes and put them in the raw images ([docs/fakes.md](../docs/fakes.md)) |
| `controls.py`, `metrics.py` | shuffled controls, cutoffs and depths |

## Planet X2 and other surveys (`planet_x2/`)

| Task | Script |
|---|---|
| HSC-SSP: one SQL query (`--site ssp` or `--site la`, account from the macOS Keychain item `hsc-ssp` / `hsc-la`) | `ssp_query.py` |
| HSC-SSP: download PDR3 CORR files from a frames CSV (keeps the 20 GB reserve) | `ssp_fetch.py` |
| HSC-SSP: frozen test of the four X detections (`plan`, `fetch`, `selftest`, `run`; rule in `data/planet_x2/hsc/ssp/freeze.json`) | `ssp_test.py` |
| Subaru deep field, slow objects at 25–2,000 AU: `slid`, `fakes`, `lock`, `real`, `report` ([rules](hsc/plans/deep23_pilot.md)) | `hsc/deep_search.py` |
| Link the MPC's unlinked Subaru detections: `groups`, `fakes`, `slid`, `real` ([rules](hsc/plans/unlinked_2.md)), then test the links on other nights | `hsc/unlinked_search.py`, `hsc/extend_arc.py` |
| Join the pilot with those detections | `hsc/joined_search.py` |
| Look at the pilot's unreported objects in the pictures | `hsc/object_images.py` |
| HSC-SSP bright-mode search for Planet X2 ([docs/hsc-deep-plan.md](../docs/hsc-deep-plan.md)) | `ssp_bright.py` |
| Known distant objects on HSC-SSP frames, as stand-ins for Planet X2 | `known_slow.py`, `known_eph.py`, `known_fetch.py`, `known_test.py` |
| Survey coverage of Planet X2's band, expected depth, share excluded by other searches | `band_map.py`, `band_coverage.py`, `decam_stack_depth.py`, `x2_exclusion.py` |
| Next DECam fields to search for Planet X2, best chance per GB first (`--check` reproduces the depth map) | `next_fields.py` |
| Fetch those fields from the archive into Drive with Google Colab (`plan`, `notebook`, `import`; [docs/data.md](../docs/data.md)) | `colab_fetch.py`, `colab_worker.py` |
| Old MPC tracklets against one-night candidates | `itf_search.py`, `itf_past.py` |

## Rubin alerts (`rubin/`; a feasibility question, still open)

| Task | Script |
|---|---|
| Rubin alerts and known objects | `rubin_*.py` |
| Confirm a Rubin orbit in DECam (stage 1, tuning tile) | `rubin_decam.py` |
| Where DECam imaged the sky in 2024–2025 (records only) | `common/decam_recent.py` |
| Rubin alerts along the ecliptic, linked, and back-searched in DECam records | `fink_fields.py`, `rubin_backsearch.py` |
| One Rubin link checked in DECam images: region, CCD download, search with fakes, older template, older epochs | `rubin_check.py`, `rubin_epoch.py` (one older night stacked along the predicted motion), `rubin_coverage.py` (does the region hold simulated objects) |
| Known TNOs predicted from Rubin alone into 2024–25 DECam pixels; prior check on our leads | `known_decam.py` (`--run 1` as frozen, `--run 2` with the prior scaled to the fitted distance; protocols `plans/known_decam.md` and `known_decam_2.md`: Horizons truth, region coverage, blind pixel search), `prior_refit.py` (leads refitted with the velocity prior scaled to the fitted distance, against the searched regions), `known_link.py` (two DECam nights linked by orbit refits; protocol `plans/known_link.md`; `--veto soft`: `plans/known_link_soft.md`), `known_link3.py` (extra nights fetched and three-or-more-night tracks; protocol `plans/known_link3.md`), `retired_leads.py` (non-COSMOS three-night links: known-object proxy, orbit fits, DECam coverage, negative baseline), `link_stamps.py` (Fink alert stamps for those links and the COSMOS leads: PSF fit, shape, artefact and calibrated template checks), `cosmos_forward.py` (leads predicted into every other Rubin visit: COSMOS leads, `--control` 2016 AG401, `--links` all bound links, `--known` known TNOs cut to three alerts) |
| Four historical COSMOS leads | [DECam check](../docs/rubin.md#archival-decam-image-check-of-the-four-bound-leads-18-december-2026). `cosmos_plan.py` selects dates and propagates orbits. `cosmos_archive.py` and `cosmos_fetch.py` handle the approved transfer. With the saved inputs, run `cosmos_measure --dense 315 245 231 185` and `cosmos_score --dense 315 245 231 185` as Rubin modules. `cosmos_inject.py` measures the screen's completeness with 600 fakes per lead (`check`, `run`, `report`; protocol `plans/cosmos_injection.md`). |
| Retired historical Rubin sky | `retired_348.py` searched 114 patches separately on 18 December. [Results](../docs/rubin.md#historical-rubin-sky-retirement-18-december-2026) are exploratory. |
| Rubin alerts at 130–180 AU | `inner_search.py` with `fakes`, `neg`, `pos`, `slid`, then `report`. It runs the frozen linker on rescaled nights. [Results](../docs/rubin.md#search-at-130180-au-23-december-2026): nothing found. |
| Rubin alerts at 25–130 AU | `near_search.py` with `pos`, `fakes`, `slid`, then `report` and `known_catalogue.py near`. [Results](../docs/rubin.md#search-at-25130-au-in-the-other-183-patches-23-december-2026) |
| Rubin alerts across two seasons | `season_search.py` with `pos`, `slid`, `fakes`, `known`, then `report`. Add `--band far` for 130–2,000 AU. The GPU steps are in `season_gpu.py`. [Results](../docs/rubin.md#links-across-two-seasons-23-december-2026) |
| Rubin links against the MPC orbit catalogue, on this machine | `known_catalogue.py` needs `data/rubin/mpc/MPCORB.DAT.gz`. [Results](../docs/rubin.md#links-at-4080-au-against-the-mpc-catalogue-23-december-2026) |
| Distant objects posted to Skydex twice, on this machine | `skydex_duplicates.py` compares positions and orbits in a local copy of Skydex; its docstring has the clone command. [Results](../docs/rubin.md#duplicates-on-skydex-24-december-2026) |
| Is a Rubin lead visible in downloaded DECam CCDs, on this machine | `lead_images.py FOLDER PATCH DISTANCE design`, then `test`, subtracts other nights and compares with shifted searches and fakes. [Rule](rubin/plans/lead_images_1.md). [Results](../docs/rubin.md#links-at-4080-au-against-the-mpc-catalogue-23-december-2026) |
| Frozen survey_3 | [Protocol](rubin/plans/survey_3.md) and [plan](rubin/plans/survey_3.json). Run `.venv/bin/python -B -m scripts.rubin.survey_3 verify` to check the method and data lock status. |
| Whole Fink export linked patch by patch, with injections, shuffles, negatives and known TNOs (frozen plan `rubin/plans/survey_2.json`) | `survey_link.py`, `survey_bench.py` (timing on a synthetic dense patch) |
| Deep-drilling fields: merge each night's repeat detections before linking (exploratory, not in any plan) | `night_merge.py`, `ddf_bench.py` (synthetic deep patch, merged against unmerged), `survey_merge.py` (survey_link's steps and criteria with merging, on development plus retired validation sky), `rubin_link_snr.py` (the Metal linker with a sigma per detection, `survey_merge --sigma snr`, and anchored night subsets for `survey_merge --window all`), `known_trends.py` (known TNOs against distance, extended to 180–2000 AU), `brightness.py` and `brightness_scan.py` (brightness rule with a colour allowance, scored on shuffles, injections and known TNOs), `rubin_chi_gpu.py` with `rubin_chi_metal.m`/`.metal` (seed-thinning χ² and fit screen on Metal, same links; used by `rubin_link_snr`) `chi_parity.py` (real-patch equivalence and timing), `golden.py` (frozen per-stage inputs and outputs; `golden check` after any change meant to keep results identical) |
| Rubin development rerun | `survey_merge run --window all --device metal --into merge_win_audit_dev`, then `verdict` with the same window and folder. `planet_injections.py` replays visit opportunities for `--step inj600h_v2_icegiant`, `inj600h_v2_neutral` and `inj600h_v2_red`. `brightness_scan --variant merge_win_audit_dev` scores one link per eligible object. |
| Approved monthly Fink exports | `fink_month.py` enforces a cumulative 1 GB file budget across the four monthly directories. See the [approved scope](rubin/plans/survey_3_draft.md). |
| The linker on the Metal GPU, same links as `rubin_link.py` | `rubin_link_gpu.py` (+ `rubin_link_metal.metal`, `rubin_link_metal.m`), `rubin_link_gpu_parity.py` |

## Traps

- `refine.py`, `s2_common.py` and `fast_stack.py` exist both in `common/` and in `common/v9/code/`, and the first two differ. v17 uses the `common/v9/code/` copies, because that folder comes first on `sys.path`. `fields.py` also exists in several folders.
- Do not edit `common/v9/code/` or `common/v10_*.py` when you need to reproduce legacy baselines. For active work, edit live modules in place and rely on Git commits for provenance rather than stacking `vNN_*` wrappers.
- Map building starts new Python processes during a run, so editing a file it uses changes a search that is already running. Check `status.py` first.
- Legacy freezes record per-file SHA-256 hashes and `status.py` reports any changes since; new `bench_run.py holdout` freezes record Git `HEAD`. Preserve original freezes. `development.json` supports field-level retirement (e.g. `"c2"`); load it via `dev_tiles.load()` rather than raw `json.loads`.
- Google Drive keeps the bundle names from before the regroup (`field_runs/x3/raw/S12.tar`). `common/data_layout.json` maps old `data/` paths to new ones, and `image_cache.py` and `drive_bundles.py` use it.

## Old names

Until 21 December 2026 the multi-season files sat in one folder and carried the version that introduced them. Frozen plans and reports still use those names.

| Old | Now |
|---|---|
| `fields.py` | `maps/field_registry.py` |
| `multiseason_search_v17.py` | `run/search_tile.py` |
| `multiseason_search_v18.py` | `run/search_radial.py` |
| `multiseason_search_v27.py` | `run/search_des.py` |
| `stage2_verify.py` | `verify/confirm.py` |
| `tile5.py` | `evaluate/fake_tiles.py` |
| `v11_algos.py` | `detect/track_scoring.py` |
| `v11_kernel.c` | `detect/track_scoring.c` |
| `v13_gpu.py` | `detect/season_gpu.py` |
| `v13_kernel.c` | `detect/season_layers.c` |
| `v13_metal.m` | `detect/season_gpu.m` |
| `v13_metal.metal` | `detect/season_gpu.metal` |
| `v13_multiseason.py` | `detect/season_layers.py` |
| `v17_build_worker.py` | `maps/tile_builder.py` |
| `v17_clean.py` | `maps/star_mask.py` |
| `v17_gpu.py` | `detect/linker_gpu.py` |
| `v17_kernel.c` | `detect/linker.c` |
| `v17_maps.py` | `maps/map_files.py` |
| `v17_metal.m` | `detect/linker_gpu.m` |
| `v17_metal.metal` | `detect/linker_gpu.metal` |
| `v17_process.py` | `maps/sharp_maps.py` |
| `v17_search.py` | `detect/linker.py` |
| `v17_template.m` | `maps/median_template.m` |
| `v17_template.metal` | `maps/median_template.metal` |
| `v17_template.py` | `maps/median_template.py` |
| `v18_gpu.py` | `detect/radial_gpu.py` |
| `v18_kernel.c` | `detect/radial_linker.c` |
| `v18_link.metal` | `detect/radial_gpu.metal` |
| `v18_search.py` | `detect/radial_linker.py` |
| `v19_builder.py` | `maps/tile_builder.py` |
| `v20_builder.py` | `maps/tile_builder.py` |
| `v22_builder.py` | `maps/strip_builder.py` |
| `v23_gpu.py` | `detect/linker_gpu.py` |
| `v23_metal.m` | `detect/linker_gpu.m` |
| `v23_metal.metal` | `detect/linker_gpu.metal` |
| `v33_field.py` | `maps/des_strips.py` |
| `verify_leads.py` | `verify/triage.py` |
| `x2_strip.py` | `maps/x2_strips.py` |
| `x2_three.py` | `run/search_x2.py` |
| `x2_three_check.py` | `evaluate/x2_fakes.py` |

## History

- **`attic/`**: scripts from earlier searches that nothing live imports or runs (ZTF, Milky Way, Planet Nine region, candidate A, V9 checks), and finished multi-season experiments. Do not start new work from them.
- **The single-season searches** (`decam_single_season/`: `v2`–`v9`, `overnight/`, cross-season follow-up) and the V10 field runner, joint scoring and benchmarks were deleted on 21 December 2026; `334d73c` has them. They produced the DES tile folders and the `chosen.json` night lists that `search_tile.py` and `fresh_field.py` still read ([preparing another DES field](attic/README.md#single-season-searches)).
- Most scripts that ran the past tests (`evaluate_v17*.py`, `validate_v17_v2.py`, `holdout.py`, `runner.py`, `v27_validate.py`, `v31_validate.py`) are in `attic/`. `evaluate.py`, `validate_v17.py` and `harness.py` are [in git history](attic/README.md#deleted-experiments). Use `bench_run.py` for new tests.
- Notes on the V10 speed-ups (`V10*.md`) are in [docs/archive/v10/](../docs/archive/v10/).


## Southern catalogue linking

`south/area.links` runs `south/recovery.search` on each watched plane before merging overlapping links. Use `recover=False` for the wide pass alone. With no visibility watch, only the wide pass runs.

1. **Wide** starts triples spanning 5–200 days and pairs doublets separated by up to 20, 45 or 80 days within each season at <50, 50–75 or ≥75 AU.
2. **Longer** removes the accepted rows. It expands to 2–330 days and 25, 80 or 80 days. It skips old triple spans and requires at least one newly allowed doublet. When the remaining nights or time endpoints change, it repeats the full longer search. All fits stay in the original plane and epoch.
3. **Cross and sparse** look for prograde motion along the projected ecliptic over 331–1120 days. Cross requires a repeated endpoint and at least one endpoint night with at most 3,200 rows. Sparse uses two single endpoints and at most 2,500 rows on each night. Both require gaps over 100 days on each side of the middle night. The search also tries shorter 2–4 day starts and five-night subsets of six-night links, then compares competing fits.
4. **Local** starts across 331–1550 days on locally uncrowded rows and follows into all nights. The final comparison uses local source density and the range of possible orbits. See the [benchmark](../docs/status.md#southern-link-recovery).

The triple search bounds the possible positions on each axis of a middle night and checks a table of cell counts to skip empty regions. Doublets retain the first state of each quad in inverse-distance order. The long-arc search prepares one batch ahead while Metal follows the previous batch. Each plane keeps a fixed catalogue on Metal. For broad search strips Metal shares one prediction among detections with identical times and telescope positions, then checks individual matches in the original fitting arithmetic. Shifts and row removal create new catalogues. Scrambles can share within-night source counts, with a fresh count for any row close enough to a boundary for rounding to matter.

Run `.venv/bin/python -B -m scripts.south.run AREA chance` for scrambled controls. Add `--stop-after 3` to pause after three total skies. Run `chance --resume` with the same code and catalogue to continue. Each finished plane updates `chance.planes.json` with original catalogue rows. After resolving overlaps the runner records the whole sky in `chance.partial.json`. A partial run leaves any previous `chance.json` in place. Only a completed run replaces it. This file counts 5+ nights in east and west, 6+ near the Milky Way. Its `chance` list includes all five-night links as well.

Use `.venv/bin/python -B -m scripts.south.run AREA link` for the real catalogue. The output `links.json` contains unverified leads. Run `.venv/bin/python -B -m scripts.south.leads AREA` to refresh the local catalogue comparisons.

### Reusing candidate fits

For repeated experiments, supply `--reuse-fits` on both the first and subsequent runs. For example, repeat either of these commands after updating the ranking rule.

```sh
.venv/bin/python -B -m scripts.south.run west chance --reuse-fits
.venv/bin/python -B -m scripts.south.run east link --reuse-fits
```

[`fit_cache.py`](south/fit_cache.py) stores candidate orbits under the area's `fits/` directory, separately for each scramble, plane and stage. The first run computes them. Later runs verify the catalogue inputs, projected positions, proposal code, settings and stage dependencies before reusing fits. Selection, visibility, ranking and overlap resolution run again. Changed input rows or changed masks can require a fresh search. Omitting the flag bypasses the cache. For a new ranking experiment, start at sky zero. Reserve `--resume` for interruptions during the same experiment because it skips completed planes and skies.
