# Planet Nine / distant-body search in NSC DR2

A search of the NOIRLab Source Catalog DR2 (public, via Astro Data Lab TAP) for
very slow single-night movers in the predicted Planet Nine region (Taurus/Orion).

## Experimental V9 search

The [V9 guide](scripts/v9/README.md) covers distance-dependent speed limits,
native CCD impulse masking, extended-background checks and the trained peak
rankers. Use the ranks for review only. V9.1 prioritized 171 of 177 correctly matched
simulated tracks on fresh S1 and S2 runs. The [E1 review list](data/v9/accuracy/review.json)
includes independent-date checks for seven peaks from the flagged-tile replay.

## Validated image search

Use [survey_search.py](scripts/survey_search.py) for the cached DECam fields.
Each run needs an unused name and writes under `data/search_runs/<name>/`.
It operates offline. Candidate lists and measurements are unconfirmed.

```sh
.venv/bin/python -I -B scripts/survey_search.py s1 clean_example
.venv/bin/python -I -B scripts/survey_search.py c2 deep_example --deep
.venv/bin/python -I -B scripts/survey_search.py e1 injection_example --injections 120 --seed 20261223
```

The default searches the original window available for `s1`, `s2`, `x1`,
`x2`, `c1`, `c2` or `e1`. The optional 88-day search uses the extra data
cached for `c2` and `x1`. Omitting injection flags runs on clean exposures.
The optional test inserts 120 Moffat sources in calibrated native CCDs.

| Held-out test | Main measurement |
|---|---|
| [X2](data/v2/x2/comparison.json) | 145/240 vs 142/240. One seed regressed. Processing and search 1.66× faster. |
| [X1](data/v2/x1/comparison.json) | Native recovery 126/240 vs 109/240. Clean counts 0 vs 2. |
| [X1 CPU](data/v2/x1/kernel.json) | Additional 1.48× scan speedup on identical output. |
| [C1](data/v3/c1/comparison.json) | Bright-source recentering gained just one detection in 240. |
| [C2](data/v4/c2/comparison.json) | Deep mode 176/240 vs 147/240, faint 29/77 vs 11/77, zero clean peaks in both, 2.68× runtime. |
| [E1](data/v5/e1/comparison.json) | Joint fitting reduced median RMS from 0.314″ to 0.141″. One unconfirmed clean peak. |

These comparisons use real images with injected sources. For actual catalogued
KBOs, targeted recall stayed 3/3 and two track errors worsened. The targeted
algorithm remains unchanged. Small clean areas limit contamination estimates.

Inspect `summary.json` for counts and timings. In the seed directory the
original detections stay in `candidates_wide_*.json`. The separate
`measurements.json` refers to those indices and reports joint astrometry or
an explicit fallback. Distances are approximate model values. The fit never
changes detection decisions. The [short E1](data/search_runs/e1_measured/summary.json)
and [deep C2](data/search_runs/c2_deep/summary.json) CLI tests reproduced the
respective candidate and evaluation files byte for byte. All 32 tests passed.

Earlier entry points are retained for reproduction. [search_images.py](scripts/search_images.py)
runs the C1 version with adjustable injection counts. [validated_search.py](scripts/validated_search.py)
runs the preceding X1 version. Original S1 and S2 runs remain separate.

## Frozen blind search in DES SN-S1 (2026-12-12)

**S1 recovered 76/120 injected objects (63.3%) versus 66/120 (55.0%) in S2.**
S1 did worse in the two brightest bins. At magnitude 24.5 and fainter it
recovered only 2/33. These are different random draws in two small fields.
The difference alone does not establish better performance in S1.

### What was frozen

The [manifest](data/s1_blind/freeze.json) and [settings](data/s1_blind/settings.json)
were recorded before either search started. Manifest SHA-256
`03166f9185f550c9c393b3b1f2260a2331ef887cb7cc5f0a5ab01606b364d803`.
The [snapshot](data/s1_blind/code/) changes only the S2 field constants and
paths in `s2_common.py`. S1 requires its own tangent point (42.82°, 0°),
season (MJD 57680–57732, reference 57706) for parallax and separate input
and output directories to preserve S2. The targeted archive plan had empty
chip lists, so we populated them from the swept footprint with the same 30″
padding, using 95 cached CCD image/mask pairs in 34 r/i/z exposures over nine nights.
Each arm ran once. The [output hashes](data/s1_blind/sealed.json) were recorded
before scoring or catalog matching. No S1 adjustment or search rerun followed.

The frozen wide search tested 74,927 paths in a 10′ × 10′ reference box.
It retained the five-night minimum, score floor 5 for seeds, nightly cap ±4,
3.2″ ring test (>20% of core on ≥5 nights with ≥12/16 samples), and flux
χ² test (25% scatter allowance, tail probability 0.001). The cut is strictly
above the largest surviving negative score in each reduction. This gave
6.842002 clean and 6.868844 injected in S1. The prespecified secondary check
using the numeric S2 120-injection cut of 6.897039 also gave 76/120 and zero clean peaks.

We chose 120 injections and seed 20261213 before searching. As in S2, independent
uniform draws covered ±280″ per position axis, magnitude 22.5–25.5, inverse
distance from 1/2000 to 1/250 AU⁻¹ and drift ±0.5″/day per axis plus parallax.
Each Gaussian source was added to the homogenized exposures before template
construction and subtraction. There were no replacement draws.

### Blind recall

Cells show recovered/total, recall and exact two-sided 95% Clopper–Pearson
intervals. These intervals condition on the shared images and cut and omit
field-to-field variation. Magnitude bins include the lower edge only. A hit
requires a pre-fit peak above the cut within 2″ at the reference epoch.
The track rows additionally require <2″ RMS over all nights. The first group
includes every injection. The second requires a centroid on a loaded CCD in
at least one retained exposure on each of ≥5 distinct nights, before masking.

| Sample | Magnitude or test | S1 | S2 development field |
|---|---|---|---|
| All | overall | 76/120 · 63.3% (54.1–71.9%) | 66/120 · 55.0% (45.7–64.1%) |
| All | 22.5-23.0 | 19/23 · 82.6% (61.2–95.0%) | 18/19 · 94.7% (74.0–99.9%) |
| All | 23.0-23.5 | 18/22 · 81.8% (59.7–94.8%) | 17/20 · 85.0% (62.1–96.8%) |
| All | 23.5-24.0 | 19/21 · 90.5% (69.6–98.8%) | 15/19 · 78.9% (54.4–93.9%) |
| All | 24.0-24.5 | 18/21 · 85.7% (63.7–97.0%) | 15/24 · 62.5% (40.6–81.2%) |
| All | 24.5-25.0 | 2/15 · 13.3% (1.7–40.5%) | 1/21 · 4.8% (0.1–23.8%) |
| All | 25.0-25.5 | 0/18 · 0.0% (0.0–18.5%) | 0/17 · 0.0% (0.0–19.5%) |
| All | track | 75/120 · 62.5% (53.2–71.2%) | 66/120 · 55.0% (45.7–64.1%) |
| ≥5 nights | overall | 76/115 · 66.1% (56.7–74.7%) | 66/115 · 57.4% (47.8–66.6%) |
| ≥5 nights | 22.5-23.0 | 19/23 · 82.6% (61.2–95.0%) | 18/19 · 94.7% (74.0–99.9%) |
| ≥5 nights | 23.0-23.5 | 18/20 · 90.0% (68.3–98.8%) | 17/19 · 89.5% (66.9–98.7%) |
| ≥5 nights | 23.5-24.0 | 19/21 · 90.5% (69.6–98.8%) | 15/18 · 83.3% (58.6–96.4%) |
| ≥5 nights | 24.0-24.5 | 18/21 · 85.7% (63.7–97.0%) | 15/23 · 65.2% (42.7–83.6%) |
| ≥5 nights | 24.5-25.0 | 2/15 · 13.3% (1.7–40.5%) | 1/19 · 5.3% (0.1–26.0%) |
| ≥5 nights | 25.0-25.5 | 0/15 · 0.0% (0.0–21.8%) | 0/17 · 0.0% (0.0–19.5%) |
| ≥5 nights | track | 75/115 · 65.2% (55.8–73.9%) | 66/115 · 57.4% (47.8–66.6%) |

The earlier S2 batches recovered 25/40 (62.5%, 45.8–77.3%) and 44/80
(55.0%, 43.5–66.2%). The [results JSON](data/s1_blind/results.json) keeps
all batches separate and lists every injection and all 93 above-cut S1
injected peaks. Of these, 89 matched 76 unique injections. The remaining
four came within 3″ of an injection on at least one night and were flagged
as possible cross-talk. We estimate contamination from the clean run.

### Injection-free peaks and known objects

**The complete S1 above-threshold list is empty.** The largest of 756 positive
peaks scored 6.714852. There were zero known matches, zero artifacts and zero
unexplained peaks. S1 and S2 each had 0 false positives per 100 arcmin²
(0 observed per deg²). With so little geometric area, even a homogeneous
Poisson model allows up to 107.8 per deg² per field at 95% confidence
(one-sided). The empirical cuts and spatially correlated residuals limit
that approximation.

Only after the searches did we compare the clean list with cached SkyBoT
tracks. None of the ten previously catalogued S1 movers (nine KBOs and a
Centaur) were recovered blindly, including 2012 VV113, 2013 VV71 and 2020 VA45.
All ten were at roughly 23–41 AU geocentric distance, outside the 250–2000 AU
search range. None had more than two nights on the loaded CCDs inside the
blind maps. **Real-object recall is undefined here** because zero known
targets qualified. The targeted test below used a larger footprint and
predicted positions.

The **14 replayed false-positive tracks come from three artifact groups in
S2, the field where the filters were developed**. They are correlated regression
checks. Only the clean S1 box measures held-out contamination here.

To verify the snapshot and rebuild only the accounting from saved outputs, run
`.venv/bin/python -I -B data/s1_blind/code/s1_blind_freeze.py verify` and
`.venv/bin/python -I -B scripts/s1_blind_report.py` from the project root.

## Cross-field validation (2026-12-12)

**The targeted search recovered 3 of 3 eligible TNOs in a second field.** The
sample is small. The exact 95% binomial interval is 29–100%, and field-dependent
systematics can correlate the results. The separate S2 development result was
7 of 8. Neither measures blind discovery completeness at 250–2000 AU.

### New image test in DES SN-S1

The [NOIRLab archive](https://astroarchive.noirlab.edu/) supplied 34 usable
DECam r/i/z exposures over nine nights in October–December 2016, with 782
CCD images and matching masks. [SkyBoT](https://ssp.imcce.fr/webservices/skybot/)
provided candidate tracks and [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/)
provided a position cross-check. The same targeted detector used the frozen
S2 cut of 4.972386, at least five nights and a match within 2″ RMS to the
Horizons offsets over the arc. We used the pre-fit detection positions for this test.

| Target | Nights | Score | Track RMS | Interpretation |
|---|---:|---:|---:|---|
| 2012 VV113 | 9 | 11.10 | 0.62″ | Recovered |
| 2013 VV71 | 7 | 9.51 | 0.14″ | Recovered |
| 2020 VA45 | 7 | 9.68 | 0.42″ | Recovered |
| 2014 SB349 | 8 | 9.75 | — | Centaur, a real mover that would contaminate a TNO-only list |
| 2007 TR436 | 8 | 3.54 | — | Position unreliable, excluded from primary recall |

Five more catalogued objects on silicon had fewer than five nights. All appear
in [the S1 report](data/validation_s1/scores.json). For 2007 TR436 the Horizons
solution uses only five observations over 31 days and differs from SkyBoT by up
to 4,306″. This exceeds the ±15″ search extent. Counting this uncertain target as
a miss gives 3/4. The new eligible objects are distinct from the S2 test set.
Recall counts detected positives divided by all eligible positives. False alarms
are reported separately.

### False alarms and control populations

* The injection-free [S2 replay](data/s2_work/seed_0/artifact_replay.json) uses
  14 archived positions in three previously investigated groups. Six are G1
  extended residuals, five are G2 mask/halo hypotheses and three are peaks in a
  Gaia star halo. The plain search reproduced the three halo peaks. The current
  search returned no above-threshold peaks anywhere in the clean S2 box.
  We also sampled every archived track directly, even the ten outside the
  current velocity bounds. All 14 failed the shape test. This is a regression
  check on known failures used during development, not 14 independent trials.
* S1 yielded 0/195 above threshold on offset and sign-inverted control families,
  and 0/21 on tracks passing over parallax-selected [Gaia DR3](https://gea.esac.esa.int/archive/)
  stars. We used one 40–85″ offset per source per target. Some trial regions
  overlap. These are contamination checks, not independently verified false
  positives. Neither the controls nor the Centaur enter the TNO recall denominator.

### Published photometry check

We verified the checksums of all 814 records and joined 22,453 measurements
to orbital classifications from the [DES Y6 release](https://github.com/bernardinelli/des_tno_catalog).
See [Bernardinelli et al. 2022](https://doi.org/10.3847/1538-4365/ac3914) for
the search and [Bernardinelli et al. 2023](https://arxiv.org/abs/2304.03017)
for the photometry. Excluding the Centaur and Oort cloud comet leaves 812
catalogued TNOs, including the release's 1:1 resonators.

We combined published fluxes normalized to 30 AU using inverse variance within
each night, ignoring clipped or invalid measurements, then applied the same
nightly cap and numerical threshold. 794/812 exceeded it on their first five
nights. Requiring five nights within 60 days left 587 objects, of which 569
passed on their first such sequence. At r=24–24.5 this was 50/58. The
[per-object report](data/validation_s1/photometry.json) covers all 814 records.
The catalog is selected for prior discoveries and supplies positions and fluxes.
This tests only score combination, bypassing image processing, trajectory search
and shape filtering. These counts must not be pooled with image recoveries.

### Reproduction

Use the project environment with h5py installed. For a cached rerun use

```bash
.venv/bin/python -I scripts/validation_score.py
.venv/bin/python -I scripts/validation_artifacts.py
.venv/bin/python -I scripts/validation_flux.py
.venv/bin/python -I scripts/test_validation.py
```

To rebuild S1 from the public archives, run the following in order. Downloads
and projections are cached in `data/validation_s1`. A new archive selection
requires a separate empty cache. The scripts below assume the published S2
comparison files and KBMOD labels already in this project.

```bash
.venv/bin/python -I scripts/validation_data.py
.venv/bin/python -I scripts/validation_sky.py
.venv/bin/python -I scripts/validation_download.py
.venv/bin/python -I scripts/validation_stamps.py
.venv/bin/python -I scripts/validation_horizons.py
.venv/bin/python -I scripts/validation_gaia.py
.venv/bin/python -I scripts/des_photometry.py
.venv/bin/python -I scripts/s2_process.py --seed 0
maps=data/s2_work/seed_0/nightly.npz
.venv/bin/python -I scripts/s2_stack.py "$maps" --plain
.venv/bin/python -I scripts/s2_stack.py "$maps"
```

## Full-field S2 search (2026-12-11)

The CPU search now uses a coarse pass followed by a local fit on the original
0.5″ maps and subpixel interpolation. The targeted benchmark also checks the SkyBoT predictions against
[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) for DECam at Cerro Tololo
(observatory W84). No GPU is required.

### Reproduce with local data

Run from the repository root. The blind search needs a C compiler (`cc`, or set
`CC` to the compiler path). The previous `--refined` and `--capped` modes use
`data/kbmod_results/gaia_bright.ecsv`. Set `S2_THREADS` to change the eight
search workers and `S2_PREP_THREADS` to change the three preprocessing workers.

```bash
.venv/bin/python -I scripts/test_fast_stack.py
.venv/bin/python -I scripts/known_horizons.py  # fetches missing ephemerides
.venv/bin/python -I scripts/known_fast.py --skybot-only
.venv/bin/python -I scripts/known_fast.py
.venv/bin/python -I scripts/known_astrometry.py
.venv/bin/python -I scripts/known_compare.py  # also reads known_score.py's benchmark.json
.venv/bin/python -I scripts/s2_stack.py data/s2_work/nightly_fakes40.npz
.venv/bin/python -I scripts/s2_evaluate.py data/s2_work/nightly_fakes40.npz
```

The explicit seed isolates maps and injection truth in a subdirectory. Use a
separate seed for each new batch. To repeat the 120-object test use the
following commands. The 80-object test used seed 20261211.

```bash
.venv/bin/python -I scripts/s2_process.py --fakes 120 --seed 20261212
maps=data/s2_work/seed_20261212/nightly_fakes120.npz
.venv/bin/python -I scripts/s2_stack.py "$maps" --refined
.venv/bin/python -I scripts/s2_evaluate.py "$maps" --refined
.venv/bin/python -I scripts/s2_stack.py "$maps"
.venv/bin/python -I scripts/s2_evaluate.py "$maps"
.venv/bin/python -I scripts/s2_compare.py "$maps"
```

Preprocessing now checks seeing before reading pixel arrays, reprojects each
CCD inside a padded footprint and processes exposures concurrently in plan
order. Regenerating the 40-injection maps with `--seed 42` took 73 s and
matched all original map arrays exactly. The 120-injection run took 81 s for
preprocessing. The earlier 80-injection run took 348 s with the previous code,
so these preprocessing times compare different batch sizes.

### Real TNO recovery

| Targeted method | Recovered | Additional control hits | Precision | F1 |
|---|---:|---:|---:|---:|
| Drop two nights | 6/8 | 2/364 | 75.0% | 0.750 |
| Capped with SkyBoT position penalty | 7/8 | 2/364 | 77.8% | 0.824 |
| Capped with Horizons check and drift penalty | 7/8 | 0/364 | 100% | 0.933 |

The same seven objects pass both capped runs, including 2020 VH46. 2020 VK45
remains below threshold. Its two predicted tracks differ by at most 0.43″,
which gives little support for identifying the 5″-offset peak with this object.
2016 QU89 has only two usable nights and is excluded from all three methods.

All methods search ±15″ and ±0.1″/day per axis. Both capped methods clip each
nightly SNR at ±4. Subtract squared midpoint separation in units of positional
uncertainty from the squared positive stack score, floor at zero and take the
square root. For the SkyBoT run use its maximum reported error with a 1.6″
floor. When cached Horizons uncertainties exist, the updated run uses the
largest quoted three-sigma axis error plus the largest separation of the two
predictions, with the same floor. Otherwise it keeps the SkyBoT position scale.
The updated run also subtracts squared drift displacement over the observed
arc, in units of one PSF width, before taking the square root.

Each control uses the same prior around its own centre. Of the original 136
calibration families, 128 have a trajectory with five valid nights. Both capped
runs retain the earlier control maximum of 4.972 as the minimum threshold. Using
the updated control maximum alone (3.859) would yield four outer control hits.
The table uses 364 usable families from an outer ring of 24 offsets per object,
both signs, at the boundary of a ±90″ square. Nearby windows can overlap and the
outer ring informed development. These exploratory precision estimates depend on
the control-to-target ratio. See `data/known_bench/comparison.json` and `joint.json`.

After detection, `known_astrometry.py` fits the uncapped maps locally to avoid
flat-topped peaks on bright objects. For the seven detections, the median RMS
separation from the Horizons predictions fell from 0.356″ to 0.244″. Five
improved. 2016 QP85 and 2016 SJ105 worsened by 0.002″ and 0.028″ respectively.
These are residuals relative to the predicted track in the SkyBoT frame.
Horizons also informed the search priors, so this check is not independent.
See `data/known_bench/astrometry.json`.

### Blind search with injections

The default `wide_` mode scans 41,179 integer seed paths on the S2 maps over
the full 600 × 600 reference grid. It retains the image-level masks. An object
crossing a Gaia exclusion zone at the reference epoch can now be detected on
its other nights. Peaks scoring at least 5 are fit at the native 0.5″ scale,
then at steps down to 0.125″, with quadratic interpolation of the matched filter
and bilinear interpolation of the weights. The distance stays fixed during
the fit. A true source can still fail to produce a seed.

The two signs share a tiled C loop, the same flux consistency test and the
same shape test. The latter rejects extended residuals when the stacked flux
on a 3.2″ ring exceeds 20% of the central flux on at least five well-sampled
nights combined. Each run uses its maximum surviving negative score as the
threshold. Saved score maps show the seed pass. Candidate JSON includes
`astrometry` for above-threshold peaks, fitted without the nightly cap after
selection. Use these coordinates and velocities for localization. Top-level
coordinates and fluxes describe the original detection.

| Batch | Previous refined | Full field | Shared tracks | Median RMS on shared tracks | Unmatched peaks |
|---|---:|---:|---:|---:|---:|
| 40 | 22 | 25 | 22 | 0.479″ → 0.181″ | 1 → 0 |
| 80 | 38 | 44 | 38 | 0.525″ → 0.192″ | 1 → 0 |
| 120 | 62 | 66 | 59 | 0.535″ → 0.268″ | 1 → 0 |

Recovery requires a detection within 2″ at the reference epoch. Every recovery
also matched within 2″ RMS over nine nights. The 120-object batch used new
injections after choosing the detection settings. Seven detections were gained
and three lost. The stack command took 8.2 s versus 11.9 s on those cached maps.
The separate uncapped astrometric fit was added after examining this batch.
Before that fit the full-field median RMS on the 59 shared tracks was 0.549″.
All batches use the same underlying DECam exposures. Unmatched counts exclude
paths that come within 3″ of an injection on any night. The absence of remaining
peaks does not establish a zero false-alarm rate.

Use `--refined` for the previous 67,602-track search with the Gaia mask,
`--capped` for the older 207,301-track grid or `--plain` for uncapped likelihood
and drop-two ranking. Set the same mode for stack and evaluation.
`s2_compare.py --dense` compares capped and refined output. This 250–2000 AU
injection test is separate from targeted recovery at 29–44 AU.

## Result (2026-12-10)

**No Planet Nine or new distant-body candidate found.** The pipeline does recover a
known Kuiper-belt object, which shows it can detect real distant movers.

| Stage | Count |
|---|---|
| Field-nights with ≥3 exposures spanning >1 h (RA 40–100°, Dec −15…+35°) | 137 |
| Area covered by those revisits | ~308 deg² of 2,862 deg² (10.8%) |
| NSC objects with 0.04–2″/hr single-night motion | 414,363 |
| Motion significance >5σ | 2,240 |
| …and direction within 20° of Earth's reflex | 279 |
| Null test: same cut but pointing *against* the reflex (unphysical) | 243 |

Reflex-aligned movers never outnumber the anti-aligned null by a meaningful
margin, at any displacement cut. So the population is dominated by astrometric
systematics, not real objects. Most of it comes from one crowded galactic-plane
field-night (MJD 56732, RA 96°, Dec +21°), where every checked "mover" matched a
static Gaia DR3 star.

Individually inspected:

| NSC id | Apparent distance | Verdict |
|---|---|---|
| 120633_2598 | ~60 AU | **Known KBO 2014 RL74** (SkyBoT, 0.1″). Validates the pipeline. |
| 86884_10002 | ~655 AU | Blended centroid of a G=13.7 Gaia star 1.4″ away (FWHM 11″) |
| 78175_4801 | ~706 AU | Extended galaxy (Legacy Survey DR10 EXP source); centroid jitter |
| 107383_8040 | ~256 AU | Nebulosity knot in M42 (FWHM 17–31″) |
| 4 from field MJD 56732 | 54–86 AU | Static Gaia DR3 stars |

### Limits of this search
- Covers only ~11% of the region, and only DECam/NSC fields revisited within one night.
- Single-exposure depth ~22.6 mag (95%). Planet Nine predictions span roughly V≈20–24,
  so the faint half of that range is out of reach.
- Brown, Holman & Batygin (2024) already searched most of this region with
  Pan-STARRS, so a null result here is expected.

## Pipeline
```bash
.venv/bin/python scripts/search.py      # TAP queries per field-night -> data/slow_movers_raw.ecsv
.venv/bin/python scripts/vet.py         # reflex-motion distance + direction, null test
.venv/bin/python scripts/deep.py 150    # per-detection refit, static-source check, SkyBoT
```
Run `scripts/fetch_exposures.py` first: it writes `data/exposures_p9region.ecsv`, the
exposure list (RA 40–100°, Dec −15…+35°) that `search.py` reads.

## Shift-and-stack on DECam images (DES SN field S2)

Pipeline: `scripts/s2_download.py` (calibrated CCDs + DQ masks from the NOIRLab Astro Data
Archive, ~0.7 GB) → `scripts/s2_process.py --fakes N [--export-diffs]` (difference images,
fake injection, nightly matched-filter maps) → `scripts/s2_stack.py` (CPU shift-and-stack over
250–2000 AU parallax trajectories plus orbital drift, with a negated-image null run).

### Historical result (2026-12-10): no candidate
Field: DES SN deep field S2 (RA 41.19°, Dec −0.99°), 10′×10′ box, 51 DECam exposures on 10 nights
(2016-10-20 → 12-01; 37 usable after the 1.6″ seeing cut, 9 nightly maps). Search: 250–2000 AU, orbital
drift ≤ 0.5″/day per axis. 40 fake movers (22.5–25.5 mag) injected before templating.

| | CPU stack (`s2_stack.py`) | KBMOD on Colab T4 + robust re-score |
|---|---|---|
| Trajectories | ~207k per pixel, 1″ grid | 24 distance slices × 71² velocities, 0.5″ grid |
| Null threshold | robust SNR 7.67 | robust SNR 5.16 (KBMOD's top 600 null positions) |
| Fakes recovered | 10/40; all ≤ 23.5 mag | 18/40: 5/5, 5/5, 3/4, 4/12, 1/7, 0/7 per 0.5 mag from 22.5 |
| 50% completeness | ≈ 23.5 mag | ≈ 24.0 mag |
| Candidates | 3, all halo of the G = 9.3 star at (41.1346, −1.0493) | 2 groups, both artefacts (below) |

KBMOD's own likelihood is not usable as a detection statistic here. Its null maximum is 83 (65.8 outside
bright-star zones), set by static residuals: the over-subtraction ring 44–56″ around the G = 9.3 star and an
extended negative residual near (41.209, −0.977). At that threshold only 6/40 fakes pass. So KBMOD is
used as the trajectory generator, and every distinct trajectory (search and null, outside bright-star zones)
is re-scored on the nightly maps with the CPU pipeline's drop-two-strongest-nights robust SNR
(`scripts/kbmod_vet.py`). The two search groups above the null maximum:
- **G1** (RA 41.257, Dec −0.960, 1391–1745 AU): robust 6.8. Per-night fluxes are inconsistent with a
  constant source (χ² = 28 for 8 dof, p = 4×10⁻⁴; fakes of similar SNR have χ²/dof ≤ 3.1). Its two strongest
  nights sit on broad, extended positive residuals.
- **G2** (RA 41.191, Dec −1.032, 287–313 AU): robust 5.9. Signal on 3 of 9 nights only (p = 2×10⁻¹¹):
  a mask edge on night 2, and the G = 9.3 star halo on nights 7–8.

Cutouts: `data/kbmod_results/candidate_tracks.png`. Numbers: `data/kbmod_results/evaluation.json`,
`vet.json`. The 5.16 threshold covers only KBMOD's highest-ranked trajectories, so it is less conservative
than the CPU run's full-grid 7.67; neither group passes 7.67.

Main limitation: residuals from bright stars and galaxies, not depth. The bright-star exclusion zone
(`kbmod_evaluate.py`: 82″ at G = 9.3, 24″ at G = 12, 3″ floor) removes ~14% of result rows.

### GPU version (KBMOD on Google Colab)
`notebooks/kbmod_s2_colab.ipynb` is self-contained. Upload it to Colab, pick a T4 GPU runtime,
then Run all (~2 h: install 5 min, download 15 min, preprocessing 20 min, search 32 slices × 3 min).
It installs KBMOD (pinned commit), downloads and preprocesses the same data with the scripts above,
then for each of 24 distance slices removes Earth's parallax with a per-image affine resample (same
parallax model as the CPU pipeline, ≤ 0.14″ from the exact track over this field) and runs KBMOD's
GPU velocity-grid search. KBMOD's own EBD reprojection took 23 min per slice on Colab's 2 CPUs, so
it isn't used. Each slice runs in its own process: in-process, KBMOD keeps ~3 GB per search and the
12 GB VM runs out after 3 slices. Finished slices land in `results/slices/`, and re-running the cell
resumes. KBMOD's DBSCAN clustering is off; results are deduplicated by 1.5″ position bins.

The notebook's last cells use the plain (unmasked) KBMOD null, so they are conservative. The bright-star
masking and robust re-scoring were run locally on the downloaded slices:
```bash
.venv/bin/python -I scripts/kbmod_evaluate.py   # star-zone masked KBMOD threshold, fakes, candidates
.venv/bin/python -I scripts/kbmod_vet.py        # robust re-score on data/s2_work/nightly_fakes40.npz
```
Regenerate the notebook after editing the `s2_*` scripts:
```bash
.venv/bin/python scripts/make_kbmod_notebook.py
```

### GPU fallback: Modal
If Colab runs out of GPU quota, `scripts/modal_run.py` runs the same notebook unchanged on a
[Modal](https://modal.com) GPU (T4 by default). KBMOD (same pinned commit) is compiled into a cached
container image, so the notebook's Colab install cell is skipped. The notebook's working directory
is the persistent Modal Volume `tno-search`, so downloads and difference images carry over between
runs. Needs the `modal` CLI, logged in (`modal setup`).
```bash
modal run scripts/modal_run.py --smoke       # GPU + KBMOD import check
modal run --detach scripts/modal_run.py      # full notebook; keeps running if the laptop disconnects
modal run scripts/modal_run.py --notebook data/kbmod_s2_colab_search.ipynb   # search only, reuses the volume
MODAL_GPU=L4 modal run scripts/modal_run.py  # other GPU type
modal run scripts/modal_run.py --fetch       # pull results after a detached run
```
Output goes to `data/<notebook>_modal_output.ipynb` and `data/modal_results/`. Follow progress with
`modal app logs tno-search-kbmod`.

## Benchmark on real, catalogued TNOs (S2 exposures)

Fakes test the pipeline only against its own noise model. This benchmark scores the same difference-imaging,
matched-filter and night-combination steps on **real known KBOs** that cross the S2 DECam exposures,
and compares three detection statistics.

Pipeline:
```bash
.venv/bin/python -I scripts/known_query.py      # SkyBoT per exposure -> known KBOs/Centaurs on which CCD (hits.ecsv)
.venv/bin/python -I scripts/known_download.py   # extra CCDs around each object-night, all usable exposures (~5.5 GB)
.venv/bin/python -I scripts/known_stamps.py 8   # moving-frame nightly psi/phi stamps per object (~10 min, 8 workers)
.venv/bin/python -I scripts/known_score.py      # recall / controls / F1 per statistic -> data/known_bench/benchmark.json (~8 min)
```
Each object's stamps (220″, 0.5″/px) follow its SkyBoT ephemeris. Templates come from other nights in the same
band. Detection score = max of the statistic over a trajectory family centre ± 15″ (per axis) ± 0.1″/day drift,
which absorbs ephemeris errors (up to 11″). Negatives: the same family at 8 blank-sky offsets 60″ away, plus
negated maps (17 control families per object, 136 total). Threshold = control maximum, so FP = 0 on the
controls and F1 = 2·TP / (2·TP + FN).

### Original benchmark (2026-12-11)
9 known KBOs (28.7–43.6 AU, V 22.4–24.8) land on silicon; 8 have ≥ 5 usable nights (2016 QU89 has 2).

| Statistic | Control max | Recall | F1 | Detected |
|---|---|---|---|---|
| Plain stacked SNR (KBMOD likelihood) | 38.2 | 1/8 | 0.22 | 2015 PF312 only |
| KBMOD-style σ-G clipping | 6.95 | 6/8 | 0.86 | all with V ≤ 24.4 |
| Drop-2-nights robust SNR (this repo) | 3.59 | 6/8 | 0.86 | same six |

- Missed by both robust statistics: 2020 VH46 (V 24.5, 5 nights) and 2020 VK45 (V 24.8). Recall goes from
  6/6 at V ≤ 24.4 to 0/2 fainter, consistent with the ≈ 24.0 50%-completeness from fakes.
- The plain stack's null is set by one control (60″ south of 2014 SQ350) at stacked SNR 38 but robust 3.3: a
  single-night artefact. This is the same failure mode as KBMOD's raw likelihood in the blind search; at that
  search's masked threshold (65.8), the plain stack recovers 0/8.
- **Caveat on thresholds.** The 136 control families are far fewer trials than a blind search over 30–2000 AU,
  so these thresholds are those of a *targeted* search. At the blind S2 searches' robust thresholds, recall is
  6/8 at 5.16 (KBMOD top-600 null) and 2/8 at 7.67 (CPU full-grid null: only 2015 PF312, 2016 SJ105).
- Small sample (8 objects): σ-G and drop-2 are not separable here. The F1 values are in-sample.

## Post-freeze development log

S1 and S2 are now development fields. The original blind result above is archived.
[Truth-path diagnostic](data/v2/diagnosis.json) samples the saved maps by bilinear
interpolation and uses the nightly cap. Of the 31 S1 misses at magnitude ≥24.5,
three lacked geometric coverage and 28 scored below the cut even at their input
paths. S2 had two coverage losses and 35 weak misses in the same range. At brighter
magnitudes nine S1 and five S2 misses scored above the cut at truth. This proxy
does not apply shape or consistency cuts. It motivates improving the signal in
the images first. All nine automated tests passed.

### Image processing experiments on development data

[Paired development results](data/v2/dev_injected.json) use unchanged injection
lists. A 0.8-native-pixel Gaussian before downsampling, with its variance
subtracted from the subsequent smoothing budget, improved faint recovery
from 2 to 9 of 33 in S1 and 1 to 5 of 38 in S2. Total recovery was 84 and
68 of 120. A 32-pixel WCS mesh and separable filtering reduced S1 preparation
to 31 s from about 59 s. The combined change also produced one unconfirmed
clean S1 peak. An alternative with 1.75″ grid spacing and a 7.1 score floor
recovered only 79 and 66, losing much of the benefit. Neither trial was
adopted. Twelve tests passed including a real CCD mesh comparison, Gaussian
flux and centroid checks, and masked constant sky.

[Clean development controls and grid comparison](data/v2/dev_complete.json)
show the 1.5″ spacing, 2-pixel peak radius and 6.9 floor trial recovered
81/120 and 67/120 but also left one clean S1 peak. All such peaks are
unconfirmed. We rejected both altered grids. For X2 we selected the original
1.25″ wide grid with the new projector and a 7.1 minimum score. The
[paired protocol](data/v2/x2/freeze.json) requires higher overall recall,
nondecreasing faint and track counts, no additional clean peaks and lower
aggregate wall time. Two fresh 120-object batches share one field.

### Development kernel benchmark and launcher check

The [24-pixel accumulator test](data/v2/bench_24.json) took 0.17 s versus
0.27 s on six rows of real S2 maps with 41,179 paths. Both signs and track
indices agreed exactly at widths 24, 137 and 600. Tiles of
[20](data/v2/bench_20.json), [40](data/v2/bench_40.json) and
[60](data/v2/bench_60.json) also matched. This is a single-thread microbenchmark.
The alternative kernel is excluded from the frozen X2 comparison.

A native-injection development run exposed a launcher failure before trial
image processing. Python isolated mode skipped the local directory required
by the new resample import. Before running X2, the [launcher](scripts/v2/paired.py)
dropped only the child interpreter's `-I` flag in both arms.
Its [hash](data/v2/x2/launcher.sha256) supplements the original freeze.
No detector code or data selection changed. Thirteen tests passed.

### Native CCD stress test on S1

The [separate native test](data/v2/native_s1/result.json) placed the same
120 sources (seed 20261216) into calibrated, masked CCD pixels before
reprojection. A Moffat profile with β=3.5 and each chip's measured seeing
was integrated by 2×2 subpixel sampling. This includes wings and interpolation
losses. It omits source shot noise and empirical PSF asymmetry. The original
search recovered 57/120, including 55 track matches and 0/37 faint sources.
The frozen trial recovered 60/120 with 60 track matches and 3/37 faint.
Neither injected arm had unmatched peaks. This was a development stress test
with a different seed and profile, so the totals cannot isolate the cost of
changing the profile alone. Fifteen tests passed.

On full 600×600 development maps the 24-pixel CPU kernel gave identical
scores and winning indices at every pixel in both signs. The alternating
baseline/trial/trial/baseline benchmark measured 1.54× speedup on
[S1](data/v2/full_kernel_s1.json) and 1.80× on
[S2](data/v2/full_kernel_s2.json) using eight threads. The first S2 timing
overlapped other work and likely inflates that ratio. These timings exclude
map preparation, compilation and refinement. No deployment decision uses
these development timings.

### Independent native validation design

Before accessing DES X1 or seeing X2 search results, we [froze a second
test](data/v2/x1/freeze.json). X1 uses native Moffat injections with new
seeds 20261217 and 20261218. The image-processing bundle must pass the same
paired criteria on both fields. A separate test on the original clean X1 maps
requires identical positive and negative scores and track indices at all
360,000 reference positions, plus >5% median speedup in six alternating timed
runs. Neither arm in the recall experiment uses the experimental CPU kernel.

### Regression on known S2 artifacts

The [trial replay](data/v2/s2/smooth/seed_0/replay.json) used identical
archived positions, velocities and labels on the new clean S2 maps. Zero
of the three groups produced a peak above the 7.255 cut within 4″. Direct
sampling of all 14 historical tracks rejected every one as extended, including
out-of-range tracks. This matches the earlier wide replay and supplies no
evidence of fewer false alarms in a new field. Fifteen tests passed.

### Held-out DES X2 with homogenized Gaussian injections

The frozen trial **passed the X2 gate**. Both versions used the same
30 exposures over 8 nights. Each injection batch contained
120 independent draws. The two batches and the clean run share a 100 arcmin² box.
Parentheses show exact two-sided 95% binomial intervals conditional on the field.

| Sample | Original wide | Trial |
|---|---|---|
| Seed 20261214 | 69/120 · 57.5% (48.1–66.5%) | 67/120 · 55.8% (46.5–64.9%) |
| Seed 20261215 | 73/120 · 60.8% (51.5–69.6%) | 78/120 · 65.0% (55.8–73.5%) |
| All injections | 142/240 · 59.2% (52.7–65.4%) | 145/240 · 60.4% (53.9–66.6%) |
| Full-track match | 142/240 · 59.2% (52.7–65.4%) | 144/240 · 60.0% (53.5–66.2%) |
| ≥5 nights on silicon | 142/222 · 64.0% (57.3–70.3%) | 145/222 · 65.3% (58.7–71.6%) |
| 22.5-23.0 | 45/50 · 90.0% (78.2–96.7%) | 41/50 · 82.0% (68.6–91.4%) |
| 23.0-23.5 | 34/38 · 89.5% (75.2–97.1%) | 34/38 · 89.5% (75.2–97.1%) |
| 23.5-24.0 | 35/43 · 81.4% (66.6–91.6%) | 35/43 · 81.4% (66.6–91.6%) |
| 24.0-24.5 | 22/31 · 71.0% (52.0–85.8%) | 23/31 · 74.2% (55.4–88.1%) |
| 24.5-25.0 | 6/42 · 14.3% (5.4–28.5%) | 12/42 · 28.6% (15.7–44.6%) |
| 25.0-25.5 | 0/36 · 0.0% (0.0–9.7%) | 0/36 · 0.0% (0.0–9.7%) |
| Magnitude ≥24.5 | 6/78 · 7.7% (2.9–16.0%) | 12/78 · 15.4% (8.2–25.3%) |

The trial gained 8 and lost 5 recoveries (+1.2 percentage points,
paired exact two-sided p = 0.5811). Among 137 mutual recoveries,
median fitted track RMS was 0.271″ originally and 0.235″ in the trial.
Aggregate processing and search time was 169.0 s versus 102.0 s
(1.66×). These timings include three reductions and searches per version.

Original and trial clean peak counts were 4 and 0, respectively.
Counting every clean peak conservatively gives 144 and 0 per deg².
One-sided 95% Poisson upper limits are 329.5 and 107.8 per deg².
All peaks remain unconfirmed. No catalog identity or discovery claim is implied.

[Comparison](data/v2/x2/comparison.json) · [Coverage](data/v2/x2/coverage.json) · [Protocol](data/v2/x2/freeze.json)

### X2 post-seal loss audit

After recording the X2 result, we traced each of the five lost matches at its
archived local maximum. [All five](data/v2/x2/loss_audit.json) had a seed
within 1.01″, a refined separation below 1″ and a passing shape. Every one
failed flux consistency. Four had 6–8 nights clipped by the score cap, so a
wide range of positions can score equally well even when their flux estimates
differ. The X2 comparison remains frozen. X2 is now development data for the
next iteration. Sixteen tests passed and the X1 audit awaits its sealed output.

### Bounded recentering diagnostic

A [development-only check](data/v2/x2/polish_diagnostic.json) refit the five
lost X2 seeds with a cap of 16 during centering. It then restored the ±4
scoring cap, kept the lesser of old and new scores and required the original
shape and flux tests. All five passed locally. This targeted check cannot
measure blind recall or clean peak counts. The [experimental code](scripts/v3/polish.py)
only considers shape-passing, inconsistent seeds above 7 with at least
three clipped nights. Seventeen tests passed including synthetic checks of
both signs and the score bound. The X1 audit is pending.

### Held-out DES X1 with native CCD Moffat injections

The frozen trial **passed the X1 gate**. Both versions used the same
29 exposures over 8 nights. Each injection batch contained
120 independent draws. The two batches and the clean run share a 100 arcmin² box.
Parentheses show exact two-sided 95% binomial intervals conditional on the field.

| Sample | Original wide | Trial |
|---|---|---|
| Seed 20261217 | 60/120 · 50.0% (40.7–59.3%) | 69/120 · 57.5% (48.1–66.5%) |
| Seed 20261218 | 49/120 · 40.8% (32.0–50.2%) | 57/120 · 47.5% (38.3–56.8%) |
| All injections | 109/240 · 45.4% (39.0–51.9%) | 126/240 · 52.5% (46.0–59.0%) |
| Full-track match | 109/240 · 45.4% (39.0–51.9%) | 126/240 · 52.5% (46.0–59.0%) |
| ≥5 nights on silicon | 109/224 · 48.7% (41.9–55.4%) | 126/224 · 56.2% (49.5–62.8%) |
| 22.5-23.0 | 37/41 · 90.2% (76.9–97.3%) | 37/41 · 90.2% (76.9–97.3%) |
| 23.0-23.5 | 32/36 · 88.9% (73.9–96.9%) | 32/36 · 88.9% (73.9–96.9%) |
| 23.5-24.0 | 32/35 · 91.4% (76.9–98.2%) | 32/35 · 91.4% (76.9–98.2%) |
| 24.0-24.5 | 8/43 · 18.6% (8.4–33.4%) | 24/43 · 55.8% (39.9–70.9%) |
| 24.5-25.0 | 0/35 · 0.0% (0.0–10.0%) | 1/35 · 2.9% (0.1–14.9%) |
| 25.0-25.5 | 0/50 · 0.0% (0.0–7.1%) | 0/50 · 0.0% (0.0–7.1%) |
| Magnitude ≥24.5 | 0/85 · 0.0% (0.0–4.2%) | 1/85 · 1.2% (0.0–6.4%) |

The trial gained 17 and lost 0 recoveries (+7.1 percentage points,
paired exact two-sided p = 1.526e-05). Among 109 mutual recoveries,
median fitted track RMS was 0.256″ originally and 0.215″ in the trial.
Aggregate processing and search time was 167.7 s versus 101.2 s
(1.66×). These timings include three reductions and searches per version.

Original and trial clean peak counts were 2 and 0, respectively.
Counting every clean peak conservatively gives 72 and 0 per deg².
One-sided 95% Poisson upper limits are 226.6 and 107.8 per deg².
All peaks remain unconfirmed. No catalog identity or discovery claim is implied.

[Comparison](data/v2/x1/comparison.json) · [Coverage](data/v2/x1/coverage.json) · [Protocol](data/v2/x1/freeze.json)

### Accepted processing and search changes

Both frozen field comparisons passed. X2 improved modestly with mixed seeds.
X1 gained 17 and lost zero in a test with realistic wings but still recovered
only 1 of 85 very faint injections. These measurements describe synthetic
objects on real survey images. They do not establish the completeness of
a real-object catalog. The original clean peaks remain unconfirmed.

The [X1 kernel check](data/v2/x1/kernel.json) passed independently.
On 54,943 paths the median paired-sign scan took 4.63 s versus 6.87 s
(1.48×). All six runs returned identical scores and indices in both signs
at all 360,000 positions. This speedup was measured separately from the
processing comparison and cannot be multiplied by its overall ratio.
All 18 tests passed, including independent recounts of both field results.

### Post-seal recentering on X2

The [full development rerun](data/v3/dev_x2b/trial/summary.json) with
recentering improved 145 to 150 of 240 on the accepted X2 maps. It regained
five matches, lost none and kept zero clean peaks. This is development evidence
only. We [froze the C1 test](data/v3/c1/freeze.json) before acquisition,
requiring more total and bright recoveries, no loss in faint or track counts,
no extra clean peaks and at most 10% added search time. The archive script's
output-directory check was restricted to the new C1 directory in place of
its older v2 prefix. Its [supplementary hash](data/v3/c1/acquire.sha256)
records this path-only change. All 18 tests passed.

### Rejected narrower filter

On the two native X1 batches, now development data, a detection Gaussian
at 60% of the original width [gained five and lost four](data/v4/w0.60/result.json).
It yielded two unconfirmed clean peaks instead of zero. We rejected it.
At the true paths, among injections with positive weights on ≥5 nights,
the median clipped score for magnitude 24.5–25.0 rose only from
[4.42](data/v4/reference_truth.json) to [4.54](data/v4/narrow_truth.json).
For 25.0–25.5 it rose from 2.82 to 2.97. Neither filter reached the 7.1
cut at the exact bilinearly sampled paths for any of these faint injections.
The blind search optimizes over nearby paths, explaining occasional hits.
Twenty tests passed.

### Held-out C1 recentering test

The two searches shared exactly the same native-injection maps for each seed.
The shape test and flux-consistency limit were unchanged. Only previously
inconsistent high-score seeds could be refit, in both positive and negative searches.

| Sample | Accepted search | With recentering |
|---|---|---|
| Seed 20261219 | 74/120 · 61.7% (52.4–70.4%) | 74/120 · 61.7% (52.4–70.4%) |
| Seed 20261220 | 65/120 · 54.2% (44.8–63.3%) | 66/120 · 55.0% (45.7–64.1%) |
| Overall | 139/240 · 57.9% (51.4–64.2%) | 140/240 · 58.3% (51.8–64.6%) |
| Track | 139/240 · 57.9% (51.4–64.2%) | 140/240 · 58.3% (51.8–64.6%) |
| Faint | 2/65 · 3.1% (0.4–10.7%) | 2/65 · 3.1% (0.4–10.7%) |
| 22.5-23.0 | 40/46 · 87.0% (73.7–95.1%) | 41/46 · 89.1% (76.4–96.4%) |
| 23.0-23.5 | 35/37 · 94.6% (81.8–99.3%) | 35/37 · 94.6% (81.8–99.3%) |
| 23.5-24.0 | 36/42 · 85.7% (71.5–94.6%) | 36/42 · 85.7% (71.5–94.6%) |
| 24.0-24.5 | 26/50 · 52.0% (37.4–66.3%) | 26/50 · 52.0% (37.4–66.3%) |
| 24.5-25.0 | 2/35 · 5.7% (0.7–19.2%) | 2/35 · 5.7% (0.7–19.2%) |
| 25.0-25.5 | 0/30 · 0.0% (0.0–11.6%) | 0/30 · 0.0% (0.0–11.6%) |

**Passed.** The trial gained 1 and lost 0 matches.
Clean counts were 0 and 0 per 100 arcmin², or 0 and 0 per deg²
if every unconfirmed peak counts as contamination. Aggregate search times
were 15.59 s and 15.08 s, excluding the shared reduction.
Intervals are two-sided exact 95% binomial intervals conditional on one field.
Faint means magnitude ≥24.5. The bright criterion uses magnitude <23.0.

[C1 comparison](data/v3/c1/comparison.json) · [Post-seal checks](data/v3/c1/audit.json)

### Development test of additional nights

On X1 the longer window retained 14 nights instead of eight. The reference
epoch and injected native Moffat sources stayed the same. The larger map
used 64-row template blocks and a 2″ seed spacing to bound memory and work.
The first [120-object development batch](data/v4/long_x1/seed_20261217/summary.json)
recovered 83 instead of 69 in about 96 s. Three additional unmatched
peaks in the injected arm remain unconfirmed. In an exploratory
[cutoff comparison](data/v4/long_x1/seed_20261217/cutoff_comparison.json),
a 7.5 floor removed these three and reduced hits to 81. This motivated a
7.5 floor for the long window in the independent C2 test. The short window
retains 7.1. This exploratory comparison uses the X1 pre-recentering version.
The 24 automated tests passed.

For C2 we [froze both search windows](data/v4/c2/freeze.json) before
retrieving the field. We compare the accepted search on the central 44 days
against an 88-day option with the same reference date and both using
recentering. The long option includes the wider map, 2″ seed spacing and
7.5 floor, so this measures the combined strategy. Adoption requires more
total, faint and full-track recoveries, no additional clean peaks and under
six times the short runtime. Neither the decision nor the experiment
replaces the fast default.

[Completed X1 development comparison](data/v4/long_x1/result.json) at
the original 7.1 floor gave 160/240 (66.7%, 95% CI 60.3–72.6%) versus
126/240 on the central window. Full-track recovery rose to 157/240 and
faint recovery to 16/85 from 1/85. This cost 293 s for three runs. The
two RMS values use different arcs. Median fitted RMS among common matches
was 0.245″ on the long arc versus 0.228″ on the short arc. The long
search also produced **five unconfirmed clean peaks** versus zero, so
the relaxed long search was rejected. With the 7.5 cutoff already frozen
for C2, the archived [first](data/v4/long_x1/seed_20261217/cutoff_comparison.json)
and [second](data/v4/long_x1/seed_20261218/cutoff_comparison.json) batches
gave 153/240 and 11/85 faint, with [zero clean peaks](data/v4/long_x1/seed_0/cutoff_comparison.json).
The latter numbers are exploratory rescoring on development data. All 24 tests passed.

### Real S1 KBOs after resampling

The [targeted check](data/v4/real_s1/comparison.json) reprojected the
archived S1 CCDs with the new anti-aliasing and adjusted smoothing. The
original targeted rules, ephemerides and 4.972386 cut stayed fixed.
Both versions recovered 3/3 eligible KBOs (95% CI 29.2–100%), with
0/195 offset or inverted controls and 0/21 Gaia crossings. Both detected
the real Centaur 2014 SB349. The imprecise 2007 TR436 orbit remains excluded.

| Object | Original track RMS | Resampled track RMS |
|---|---:|---:|
| 2012 VV113 | 0.621″ | 0.512″ |
| 2013 VV71 | 0.137″ | 0.749″ |
| 2020 VA45 | 0.423″ | 0.734″ |

Two of three track errors increased. This test offers no reason to change
the targeted detector, which remains as before. Its use of catalog positions
and nearer targets makes its recovery rate distinct from the distant blind
search. The new stamp products live separately under `data/v4/real_s1`.
All 25 tests passed.

### Joint motion fit on development X1

With detections held fixed, we fitted position, drift and inverse distance
together in the nightly maps. We tested a bound of 1″ relative to the
existing fit in each coordinate. Cases lacking enough consistent weight
or failing optimization retain their old parameters. The paired audit
reproduces every original fitted RMS before comparing changes.

| Window | Matched | Median track RMS | 90th percentile | Median error 14 days later |
|---|---:|---:|---:|---:|
| [Short](data/v5/short_paired.json) | 126 | 0.228″ → 0.136″ | 0.487″ → 0.304″ | 0.834″ → 0.403″ |
| [Long](data/v5/long_paired.json) | 160 | 0.263″ → 0.108″ | 0.725″ → 0.472″ | 0.886″ → 0.235″ |

These are simulated positions in two different recovered samples. Future
errors compare the same injected motion model at the last night plus 14 days.
The fits did worse on 28 short and 26 long tracks. All 28 tests passed.
We [froze the E1 check](data/v5/e1/freeze.json) before retrieving any E1
images. Measurement cannot add or remove a detection.

### Held-out C2 observing-window comparison

The short window used 32 exposures on 9 nights and the long window
used 54 on 15 nights. Both used identical injections. Intervals
are two-sided exact 95% binomial intervals conditional on this field.

| Sample | Short | Long |
|---|---|---|
| Seed 20261221 | 67/120 · 55.8% (46.5–64.9%) | 83/120 · 69.2% (60.1–77.3%) |
| Seed 20261222 | 80/120 · 66.7% (57.5–75.0%) | 93/120 · 77.5% (69.0–84.6%) |
| Overall | 147/240 · 61.2% (54.8–67.4%) | 176/240 · 73.3% (67.3–78.8%) |
| Track | 145/240 · 60.4% (53.9–66.6%) | 174/240 · 72.5% (66.4–78.0%) |
| Faint | 11/77 · 14.3% (7.4–24.1%) | 29/77 · 37.7% (26.9–49.4%) |
| ≥5 nights on silicon | 147/225 · 65.3% (58.7–71.5%) | 176/238 · 73.9% (67.9–79.4%) |
| ≥5 nights in both | 147/225 · 65.3% (58.7–71.5%) | 175/225 · 77.8% (71.8–83.0%) |
| 22.5-23.0 | 32/34 · 94.1% (80.3–99.3%) | 33/34 · 97.1% (84.7–99.9%) |
| 23.0-23.5 | 34/37 · 91.9% (78.1–98.3%) | 35/37 · 94.6% (81.8–99.3%) |
| 23.5-24.0 | 40/46 · 87.0% (73.7–95.1%) | 43/46 · 93.5% (82.1–98.6%) |
| 24.0-24.5 | 30/46 · 65.2% (49.8–78.6%) | 36/46 · 78.3% (63.6–89.1%) |
| 24.5-25.0 | 9/40 · 22.5% (10.8–38.5%) | 25/40 · 62.5% (45.8–77.3%) |
| 25.0-25.5 | 2/37 · 5.4% (0.7–18.2%) | 4/37 · 10.8% (3.0–25.4%) |

**Passed.** The long run gained 31 and lost 2 detections
(paired exact p = 1.309e-07). Of the gains, 1 newly met the geometric
five-night minimum. Among mutual hits, median fitted RMS evaluated on the
same short dates was 0.328″ versus 0.240″.
The clean lists had 0 and 0 unconfirmed peaks per 100 arcmin²
(0 and 0 per deg²). Three runs took 109.2 s versus 292.6 s
(2.68× as long). No acquisition time is included.

[C2 comparison](data/v4/c2/comparison.json) · [Coverage audit](data/v4/c2/audit.json)

The long C2 inventory contained 56 planned exposures. Two had no unmasked
pixels across any loaded CCD. The reduction dropped them automatically.
The audit verified all three reduction logs against the quality masks,
then matched the resulting 54-exposure nightly dates to the saved maps.
No search or score changed during this accounting correction. The C2
result passed the gate for an optional deeper search. The short window
remains the default. Twenty-nine tests passed, with E1 pending.

### Independent E1 measurement check

The original detections were selected before fitting and kept fixed.
The comparison includes all 165 recovered injections out of 240. The clean
control had one unconfirmed peak per 100 arcmin². Fallbacks retain their
old measurements. The 14-day test uses the injected track model to predict
positions after the last observation. It does not use later images.

| Error | Median before | Median after | 90th before | 90th after |
|---|---:|---:|---:|---:|
| Track RMS | 0.314″ | 0.141″ | 0.870″ | 0.680″ |
| Reference position | 0.271″ | 0.090″ | 0.623″ | 0.326″ |
| 14-day prediction | 1.287″ | 0.373″ | 3.341″ | 1.926″ |
| Absolute fractional distance | 1.91% | 0.51% | 6.47% | 3.23% |

**Passed.** RMS improved on 124 tracks, worsened on 23
and was unchanged on 18 (paired sign-test p = 6.079e-18).
Fitting all 257 above-cut peaks took 0.195 s after loading maps.
Model distances are approximate. No orbit determination was performed.

[Measurement comparison](data/v5/e1/comparison.json) · [Audit](data/v5/e1/audit.json)

### Additional dates outside the E1 fit

We [locked the predictions and scoring rule](data/v6/e1_epochs/freeze.json)
before fetching additional public E1 images. This follow-up uses the same
sky field on disjoint dates. It tests extrapolation on new exposures, with
the native injection model, fixed trajectory predictions and templates built
only from the extra nights. The original short-window results remain sealed.
No candidate information goes to the archive.

### Rejected near-threshold rescoring

We tested using the distance fit for detection on the now-development
[C1](data/v7/c1/summary.json) and [E1](data/v7/e1/summary.json) maps. For
peaks between 5.8 and 7.1 we rechecked the cap, shape and flux consistency
at the fitted positions on both signs. C1 stayed at 140/240 with zero
clean peaks. E1 rose from 165 to 167/240 but the number of unconfirmed
clean peaks doubled from one to two. We rejected the change. Production
uses joint fitting only for measurements of already selected detections.

### Fixed predictions on five extra E1 nights

[The outer-date results](data/v6/e1_epochs/results.json) use 20 additional
exposures, disjoint in file checksums, exposure IDs and observing nights.
Across all 165 matched injections the median extrapolated track RMS on
those dates fell from 1.584″ to 0.474″. Of these, 161 had positive weights
for both predictions on at least three nights. Their median capped score
rose from 5.34 to 6.86. The paired median change was +0.53. Scores improved
on 113 tracks, worsened on 31 and tied on 17. The motion and PSF models
are still simulated. This is an out-of-date-range check on the same field.

The original unconfirmed clean E1 peak had four common nights with scores
−0.04 and −0.38 under the two predictions. There is no supporting positive
signal on those dates. This is insufficient to label the peak a known
artifact. It remains unconfirmed and local. All 35 tests passed.
