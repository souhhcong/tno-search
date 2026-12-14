# Images: this Mac, Google Drive and the archive

## Data on Google Drive

Raw public images go to the user's SOUHHCONG Google Drive, through the rclone remote `tnodrive`, in the folder `tno-search`. Each bundle holds one CCD from one folder: `data/field_runs/x3/raw` CCD S12 is `field_runs/x3/raw/S12.tar`.

```sh
.venv/bin/python -B scripts/drive_bundles.py plan     # list bundles
.venv/bin/python -B scripts/drive_bundles.py upload   # resumable
.venv/bin/python -B scripts/drive_bundles.py verify   # compare all bundles with Drive
```

To get one CCD back, run this from the project root. The tar restores files to their original paths:

```sh
rclone copy tnodrive:tno-search/field_runs/x3/raw/S12.tar data/drive_staging/
tar -xf data/drive_staging/S12.tar
```

- The first upload (765 bundles, 40,607 files, 111.8 GB) finished and every bundle matched Drive on 13 December 2026. Images downloaded later, such as `data/overnight/seasons/s2/raw`, are not on Drive yet. Run `upload` again once those downloads finish, then `verify`. Do not use `data/drive_staging` while an upload is running.
- `data/drive_manifest/` holds the checksums. Keep it.
- **Delete local images only through `scripts/image_cache.py`.** The user approved this on 13 December 2026: when the disk is full, images that are already on Drive may go without asking. Any other deletion still needs an explicit yes.
- If rclone says the sign-in has expired, the user must sign in again.

## The disk is a cache

Images are looked up on this Mac, then on Drive, then in the public archive. The cache only reads Drive and the archive.

```sh
.venv/bin/python -B scripts/image_cache.py status             # what is here, on Drive and in use
.venv/bin/python -B scripts/image_cache.py need PATH          # bring images back from Drive
.venv/bin/python -B scripts/image_cache.py need PATH --archive  # also download from the archive
.venv/bin/python -B scripts/image_cache.py free 30            # make sure 30 GB are free
.venv/bin/python -B scripts/image_cache.py check              # compare all Drive copies with their manifests
```

- **Run `need` before reading images**, or use `with images(PATH):` in a script, which also keeps them here until the block ends. PATH can be a tile's `raw` folder of links. Some older code uses whatever files it finds, so missing images can thin out a map without an error.
- Images are deleted only when less than 24 GB would stay free, oldest use first, and only as many as needed. Each Drive copy and each local file is checked against its manifest first.
- Images that are only on this Mac, `data/candidate_a`, and images in use are never deleted.
- Nothing is deleted while another Python program runs in this project without saying which images it uses. Declare it with `image_cache.py pin PATH --pid N`, or without a PATH if it uses none.
- Older scripts do not call the cache, so it cannot step in when they fill the disk. Run `free` before starting them.
- `--archive` is needed for every archive download. Still ask the user before a large one.
- New archive images stay on this Mac until `drive_bundles.py upload` copies them, which is a separate step. `upload` skips a CCD that already has a manifest, so new exposures added to an existing folder are not uploaded yet. The cache keeps them.

Tests: `.venv/bin/python -B -m unittest scripts/test_image_cache.py`

## Huang et al. archive search, checked 14 December 2026

The local [release](https://huggingface.co/datasets/huangzs/decam-tno-candidates/tree/8a4843a7ce89b6bf69aca327899eda2b490d9e92) is in `data/decam-tno-candidates/` (7,174 tracked files, Git integrity checked). It has tables and evidence only. A shallow Git clone worked after per-file HF requests hit HTTP 429. Run `.venv/bin/python -B data/huang_distance_audit.py` locally to repeat the distance checks.

### How they moved the images

The [transfer log](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/download/fill/README.md) describes a NERSC mirror and 154.4 TB of gaps. They subtracted existing holdings from a manifest, split the remaining work among sites, and used [whole-file retrieval](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/download/fill/fetch.py) from NOIRLab via /api/retrieve/{md5}/ for calibrated science, weight and mask files. They checked sizes and hashes, with FITS data checks for stale hashes. Completed files survive restarts. The [pipeline](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/conveyor/PIPELINE.md) used Globus and rsync to relay files and a 200 GB Mac buffer. Their controller shared 5–10 streams per device, backed off on limits and increased slowly. One simultaneous reading was 105 MB/s at NERSC, 47 at Lonestar6 and 51 on the Mac. The reported 640 MB/s was between clusters. These are their measurements.

Our scripts/field_search.py already switches between streams and selected HDUs. scripts/cross_archive.py notes about 30 s staging for selected HDUs. Before changing policy, measure time to first byte, downloaded bytes, retries and total time per usable CCD on identical E1 tuning requests. Compare the current policy with one shared whole-exposure stream for dense requests. Keep sparse requests separate. No new image transfers or local throughput tests were made.

### What the search covered

The [small-field solver](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/rsi-loop/planet-search/rsi/REFERENCE_SOLVER.md) used night stacks and pixel scores. The [archive detector](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/detect/archive5/tacc/detect.py) extracted single-exposure peaks. The [gen067 linker](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/programs/decam-big-tno/r2/gen067/finder.py#L5131-L5149) schedules 110–1,200 AU between the 38% and 42% deadlines of its pass budget. Unused time can carry over and late passes can be skipped. 263 candidate records mention gen067, including combined runs. Logs proving completed coverage or sensitivity above 180 AU are unavailable in the release.

Of 510 DECam rows, 499 have full elements. Using r = a(1−e²)/(1+e cos ν) at each listed epoch gives a maximum of 64.24 AU. The 13 with a > 180 AU have r ≤ 60.40 AU. Seven partial ellipses have aphelia below 180 AU. Three remaining records have field labels around 32–40 AU and one reports 44.43 AU in prose. Independently, propagating the 494 available fitted Cartesian states with solar gravity to 9,747 distinct (body, W84 time) pairs gives a maximum near 66.5 AU. This approximates the published fits and does not independently verify detections. The separate Rubin table has one of 346 fits beyond 180 AU, flagged doubtful by the authors. No evidence here establishes completeness for faint objects in our distance range.

## Public Rubin alerts for a distant-object search, 14 December 2026

[Public alerts began in February 2026](https://rubinobservatory.org/for-scientists/resources/early-science). The DP2 detections in Huang's release predate the stream. Rubin [detects at 5 sigma](https://prompt-products.lsst.io/processing/dia/index.html) on difference images and [filters artifacts and low-reliability detections](https://prompt-products.lsst.io/processing/filtering/index.html). Template availability limits coverage. A missing alert does not establish that a visited position was empty.

- [Fink REST](https://doc.lsst.fink-broker.org/services/api/conesearch/) supports unauthenticated object cone queries. Check small regions this way. Object counts are insufficient to measure per-visit completeness.
- [Fink Data Transfer](https://doc.lsst.fink-broker.org/services/data_transfer/) supports historical night ranges, SQL conditions and selected fields. Registration is needed to consume the Kafka topic. For a pilot use a public calibration field, a margin for motion and 1–2 months of data. Keep individual IDs as 64-bit integers, visit, midpoint MJD TAI, coordinates and uncertainties, band, flux and error, reliability, flags and association IDs. Omit cutouts. Never upload local target lists. Keep singletons, ordinary alerts and known-object matches for controls. Deduplicate by diaSourceId. Do not require a solar-system tag.
- [Lasair](https://lasair-lsst.readthedocs.io/en/main/quickstart.html) also retains singletons. Its introductory filter removes them, so omit that condition.

Near opposition Earth's reflex term is about 3548/r arcsec/day for r in AU. At 180–2000 AU this is 19.7–1.8 arcsec/day. Model projected observer motion rather than enforcing those speeds everywhere. For a pilot compare known moving sources against independent ephemerides, measure accidental links with scrambled dates and check predictions on withheld nights. Test distant sensitivity separately by injecting artificial tracks into the catalogue. Catalogue injections alone cannot measure losses upstream of alert issuance.

Local feasibility check only. Used five published DP2 positions of the doubtful ~198 AU lead. Fitted tangent-plane position, constant angular velocity and inverse distance against Earth's projected barycentric position (Astropy builtin, weights 1/sigma²). Approximate distance 197.1 AU. Leaving out each night in turn gave 189.5–199.0 AU and up to 6 arcsec held-out error. This checks the geometry of preselected points, not blind recovery or physical reality. No broker data downloaded, registration submitted or discovery search run.

### Live no-login Fink REST pilot, 14 December 2026

Selected 16 fields with JSON GET queries, one request at a time. Timings include connection setup when needed and response body transfer, excluding JSON parsing. Sizes are compressed body bytes. The local scripts and logs are in `data/fink_pilot/`. Run `.venv/bin/python -B data/fink_pilot/compare.py` to recheck saved responses offline. No pixel data or local target lists were used.

| Centre (deg) | Radius | Cone object rows | Seconds | Bytes |
|---|---:|---:|---:|---:|
| COSMOS 150.1, +2.2 | 5′ | 646 | 0.99 (repeats 0.62, 0.67) | 68,756 |
| COSMOS | 10′ | 2,598 | 2.18 | 276,411 |
| COSMOS | 15′ | 5,864 | 3.65 | 628,036 |
| 180, 0 | 30′ | 0 | 0.48 | 2 |
| 330, −12.4 | 15′ | 231 | 1.09 (repeat 0.51) | 22,745 |
| 330, −12.4 | 30′ | 925 | 2.31 | 91,427 |

The two populated widest cones had distinct source IDs, timestamps, visit IDs, positions, uncertainties, band and flux measurements throughout. Each larger cone contained all the objects of the smaller cones checked. All 925 southern rows had ssObjectId zero. The southern cone had 480 positive rows labelled nDiaSources=1, including 84 with reported S/N from 5 to below 6. Its 20 represented visits fell on June 25 and 29, July 6, 10 and 13, October 29 and November 14. That first 18-day span is useful for tests. These are dates represented in results, not a complete visit inventory. COSMOS had 4,389 positive rows labelled as singletons, 4,333 from December 2025 or January 2026. Fink includes early data here. Do not extrapolate that density to the public survey.

The [cone endpoint](https://doc.lsst.fink-broker.org/services/api/conesearch/) returns one row per object. For all 114 objects inside 2′ of the COSMOS centre, two /sources calls returned 951 distinct measurements in 5.28 s. Only 92 of 114 counts matched nDiaSources, and five of 86 nominal singletons had multiple measurements. In the southern field, /sources returned 158 measurements for 100 objects in 3.99 s, with 94 counts matching. Neither comparison proves completeness. A March–April COSMOS query with kind=across required f:firstDiaSourceMjdTaiFink and only 2 of 32 returned timestamps were inside the requested interval. Fetch histories and filter individual times locally. Do not discard objects based on association count alone.

Use REST for bounded follow-up and coverage tests. For broad linking prefer individual alert export and verify known-source recovery first. No blind linking, detector tuning or discovery run was attempted.

### Rubin catalogue prototype protocol, 14 December 2026

Exploratory software experiment only. No image detection, DECam validation, tuning on this field, or blind discovery. Use positive measurements in the 30′ southern cone with source histories already held for matching IDs. Fit on June 25–July 13 only. Require at least four separate early nights, then independently predict October 29 and November 14. Count clean recovery only when every assigned detection belongs to the same injected track. Report early, at least one late match, both late matches, distance errors and historical pointing error against synthetic truth. Report non-injected and mixed links. Run 100 whole-night shuffles of the background and report any untouched-background links as unverified.

Fixed seed 20261214. At 180, 250, 500, 1000 and 2000 AU inject 600 tracks each in small mixed batches, one supplied detection per night. Also test loss of one early and one late detection, and report three early nights as outside the algorithm's scope. Use bound two-body motion and projected observer positions with 0.12″ independent noise per axis. Restrict starts so the test measures linkage when positions are supplied. No assumption of actual chip coverage or detection probability. No flux selection on injected rows or magnitude/depth claim. This is a diagnostic, with no promotion decision.

### Rubin catalogue prototype results, 14 December 2026

The pilot uses 619 positive, unique source rows (85, 77, 83, 84, 70, 111, 109 by night) from south330wide.json plus the available south330hist.json histories. The histories cover only 100 objects. No new data were requested. The trials reused this sparse background, so they do not establish a survey false-alarm rate.

The [linker](../scripts/rubin_link.py) proposes four-night combinations using the projected Earth displacement between the outer two detections. It fits tangent-plane position, transverse velocity and inverse distance with a velocity prior. Uncertainty padding at the distance boundaries lets borderline orbits through. It checks the fifth early night where available, then uses the early covariance to gate each later night independently before a joint refit. Matches compete by night count then fit residual. There is no label, orbit or flux input from the simulator to the fit. The catalogue implementation requires explicit CPU selection.

The [simulator](../scripts/bench/rubin_pilot.py) integrates separate heliocentric two-body trajectories at actual visit times, using one representative visit per night and a geocentric observer. It places 20 tracks per batch, four at each distance. The first attempt stopped when 180 AU tracks left the cone. Final starts use a 5′ disc offset by half the expected reflex displacement, keeping the track inside the 30′ cone. Distance is defined at the starting epoch. This tests supplied astrometry with no light-time, topocentric offset, pixel response, flux limit or chip gaps. Velocities cover a range of bound directions and speeds, not a population model.

| AU | Early / 600 | At least one late / 600 | Both late / 600 | Four early plus one late, recovered / 600 | Median absolute distance error after late matches, full input | Ten-year error p90, full input |
|---:|---:|---:|---:|---:|---:|---:|
| 180 | 600 | 600 | 598 | 598 | 0.060% | 98″ |
| 250 | 600 | 600 | 600 | 598 | 0.097% | 92″ |
| 500 | 600 | 600 | 600 | 598 | 0.176% | 81″ |
| 1,000 | 600 | 600 | 600 | 600 | 0.389% | 88″ |
| 2,000 | 600 | 600 | 599 | 600 | 0.673% | 77″ |

All seven detections supplied gave 3,000 clean links with at least one later match and 2,997 with both. Median absolute fractional distance error improved from 1.475% to 0.168%. With one random early and one random late measurement removed, 2,998 linked early and 2,994 had a clean late match. Three links mixed unrelated measurements in that test. No link appeared on the unmodified background or in 100 permutations of whole nights reassigned to median observation times. These controls reuse the same sky and omit the population of unobserved contaminants.

The nominal ten-year forecast uses solar acceleration at the initial position and zero radial speed. Against integrated truth, median and 90th percentile offsets among clean recoveries were 38.5″ and 87.4″ with all detections supplied, rising to 139″ and 478″ with two removed. Maximum offsets were 497″ and 2,416″. A point prediction by itself is unsafe for selecting archival CCDs. The [local pointing exporter](../scripts/rubin_plan.py) includes a model spread from bound state draws with sampled radial velocity. Its spread has no calibrated coverage guarantee. The unmodified pilot produced an empty plan. No DECam images were queried or checked.

Additional [stress tests](../scripts/bench/rubin_stress.py) used the same linker and 3,000 fresh tracks per condition. With independent 70% per-night retention, 1,517 met the minimum cadence and 1,515 linked cleanly (50.5% overall, three mixed links). With all nights supplied and 0.25″ noise per axis, 2,769 linked cleanly (92.3%, two mixed links). These are imposed scenarios. Rubin's actual per-night retention is unknown. Three early detections cannot seed this version. Improving sparse-night recovery and measuring contamination against more complete alert histories are the priorities before any survey use.

Offline commands from project root, with the downloaded pilot files in place:

```sh
.venv/bin/python -B -m unittest scripts.test_rubin_link
.venv/bin/python -B -m scripts.bench.rubin_pilot --device cpu
.venv/bin/python -B -m scripts.bench.rubin_stress --device cpu
.venv/bin/python -B -m scripts.rubin_plan --device cpu --mjd-tai 57564.91
```

Local outputs are under `data/fink_pilot/simulation/` and `data/fink_pilot/pointings.json`. The example date is a synthetic forecast epoch. Pass repeated --mjd-tai options for known exposure epochs. Only the downloaded seven-night field is wired into this prototype. It has no production approval or DECam validation status.

### Three-night experiment protocol, 14 December 2026

Use the first 100 entries of the local known-body recall list and five additional distant designations queried through Fink. Verify positive SSO alerts within 1″ of JPL Horizons for X05 at TAI midpoints converted to UTC. Mix their astrometry into local cone rows, remove IDs from selection features, and use the first three distinct nights as seeds and the fourth, if available, as a holdout. One clean link requires exclusively the object's verified detections. Report all eligible targets, including misses. Check the default 180–2,000 AU band separately from a 25–180 AU comparison band for nearer objects. A known-object exercise using targeted cutouts cannot measure survey completeness.

Compare three and four nights on the same synthetic tracks with the existing 70% retention mask, fixed seed, and the same later-night rule. Also test exactly three early nights and randomize night assignments on the larger cone. No production run, tuning on these data or DECam validation.

### Three-night results, 14 December 2026

The [linker](../scripts/rubin_link.py) brackets three nights by the outer pair, predicts the middle observation using projected Earth motion, then checks the fit and extends it to other early nights. A sparse spatial index limits pair construction. The [pointing tool](../scripts/rubin_plan.py) defaults to three early nights and still requires a later match. Use `--min-nights 4` for the older rule. The library keeps four as its default for existing benchmarks. The nearer comparison band is opt-in only.

**Known bodies.** The [Fink SSO service](https://doc.lsst.fink-broker.org/services/api/solar_system/) returned 100 alerts for 14 of 105 queried designations. These are 100 entries in the local Huang recall table plus 2018 AG37, 2018 VG18, 2015 TG387, 2017 OF201 and 2023 KQ14. Some numeric and compound names required a provisional designation retry. Empty results do not mean a body was in the footprint. All 100 positions matched [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) within 0.272″. Two bodies had fewer than three nights. The remaining twelve were all at 36.4–89.8 AU, so none tests sensitivity beyond 180 AU. The default distant band accepted none of the twelve.

The 20 surrounding cone responses contained 21,101 rows before deduplication and date cuts. No known target source ID appeared in its corresponding cone queries. The test merges actual Fink SSO astrometry into the cone background and gives the linker only positions, times, observer vectors and opaque IDs. It uses targeted sky regions and dates chosen by the known observations. This tests association given detections, not blind retrieval. The fourth night is independent of the initial fit but its field is centred using known coverage.

| Known object | JPL AU | Three-night estimate in 25–180 AU comparison | Fourth night |
|---|---:|---:|---|
| Gonggong | 89.81 | 90.38 | matched |
| Ritona | 40.58 | missed | missed |
| 2016 NY210 | 45.18 | 45.40 | unavailable |
| 2014 OE394 | 46.21 | 47.59 | unavailable |
| 2008 OG19 | 39.45 | 39.37 | matched |
| 2011 OA60 | 36.40 | 36.54 | matched |
| 2014 JR80 | 40.36 | 41.01 | unavailable |
| 2003 QX113 | 60.86 | 61.10 | matched |
| 2010 OE153 | 39.60 | 39.99 | matched |
| 2022 QF261 | 59.24 | 59.28 | unavailable |
| 2014 LR28 | 46.29 | 46.38 | matched |
| 2014 MA70 | 41.36 | 41.46 | matched |

Median absolute fractional error was 0.40% among 11 recovered targets. There were 26 additional comparison seeds, none with a fourth match. The missed Ritona combinations all reached the fit. Their slow initial displacement set the velocity prior as if the object were at about 101 AU. The fitted distances were 41.0–41.3 AU but the penalized scores were 15.16–15.55 against a limit of 12. This post-run diagnosis did not change the cuts.

**Distant controls.** The 2°-radius cone at (330°, −12.4°) returned 23,729 rows. Ten shuffles of 14,985 positive rows from the seven pilot dates produced two three-night seeds and zero later matches. These reuse the same field and cannot establish a survey false-positive rate. No unshuffled wide discovery search was run.

**Paired simulation.** On the original pilot background with the same random 70% retention masks and 3,000 objects at 180–2,000 AU, three nights gave 2,316 clean later matches out of 2,321 eligible, versus 1,515 of 1,517 eligible with four nights. Total recovery rose from 50.5% to 77.2%. Mixed links with a later match rose from three to four. Equal cuts do not establish equal false-alarm rates. Exactly three early detections plus both late detections gave 2,996 clean recoveries with at least one later match (600, 600, 599, 600, 597 in increasing distance order), with one mixed later match. Synthetic tests assume the measurements reached the catalogue.

Run locally with the snapshots in place:

```sh
.venv/bin/python -B -m unittest scripts.test_rubin_link
.venv/bin/python -B -m scripts.bench.rubin_known --device cpu
.venv/bin/python -B -m scripts.bench.rubin_three --device cpu
.venv/bin/python -B -m scripts.rubin_plan --device cpu --min-nights 3 --mjd-tai 57564.91
```

Local results are `data/rubin_known/report.json` and `data/fink_pilot/simulation/three.json`. Public telemetry, Horizons output and one-off fetch scripts stay under `data/rubin_known/`. This is a catalogue experiment with no DECam validation or production approval.

### Fink historical export access, 14 December 2026

The [nightly merge](https://github.com/astrolabsoftware/fink-broker/blob/322b79f1356f4b152d438cb77c521bf06d478c84/bin/rubin/merge.py) appends nightly science rows. The [transfer job](https://github.com/astrolabsoftware/lsst.fink-portal.org/blob/41187988db5dbc7ce1447326d415ce8796d6777c/assets/spark_lsst_transfer.py#L491-L666) reads available partitions and sends selected rows to Kafka. I found no default object grouping, minimum detection count or requirement for an SSO association. Missing partitions, upstream alert losses and optional filters can still remove measurements. Use diaSourceId as an exact 64-bit key, sort by midpointMjdTai, and link across different diaObjectIds. Zero or absent ssObjectId alone does not establish motion or novelty.

The [official form](https://forms.gle/2td4jysT4e9pkf889) asks for name, email, institution and service. Select Data Transfer service. Fink sends credential instructions. After local registration with [fink-client](https://doc.lsst.fink-broker.org/services/fink_client/), use the [transfer portal](https://lsst.fink-portal.org/download). [Transfer instructions](https://doc.lsst.fink-broker.org/services/data_transfer/) specify up to seven days of Kafka retention for a submitted job. No registration or transfer was submitted.

[Draft pilot YAML](fink-gonggong.yml) follows the [portal configuration format](https://github.com/astrolabsoftware/lsst.fink-portal.org/blob/41187988db5dbc7ce1447326d415ce8796d6777c/apps/datatransfer.py#L998-L1013). Its sky and date cuts were checked locally on the existing REST snapshot. Compare source IDs per observing night against the following subsets. The square export may include additional detections.

| Visit date | Gonggong SSO alerts | Ordinary cone rows with ssObjectId zero |
|---|---:|---:|
| 2026-06-25 | 2 | 74 |
| 2026-06-29 | 2 | 87 |
| 2026-07-06 | 1 | 159 |
| 2026-07-10 | 2 | 131 |

All 15 requested fields were present in both REST samples. No end-to-end bulk test has yet been run. Even exact agreement on these 458 IDs checks two separate properties. To confirm the same unassociated mover on multiple nights, match a subsequently identified body to alerts originally lacking an SSO association via independent ephemerides. A [community report](https://www.rubin.community/t/independent-mvp-for-associating-unlinked-alerts-with-known-sso-orbits/12294) provides precedent for retrospective association.

### Three-night historical rehearsal protocol, 14 December 2026

Use the first three distinct positive Rubin visit nights of each eligible known target. Run the existing 25–180 AU comparison linker with no later inputs. Score its lowest-penalty clean triplet and, separately, a fit to all labelled observations on those same three nights. Keep rejected objects in the accounting. Withhold all later Rubin astrometry. Compare nominal positions and the pointing tool's model spread against JPL Horizons for W84 on the first day of each month of 2013–2025 at 04:00 UTC, restricted to altitude at least 30° and solar elongation at least 90°. These are sampled epochs, not a list of existing images. No parameter tuning or discovery.

### Three-night historical rehearsal results, 14 December 2026

The existing comparison linker returned clean triplets for 11 of 12 targets. Ritona failed as before. A separate diagnostic supplied every correctly labelled detection on the first three nights, including same-night repeats. It could fit all 12, including Ritona. Across the 591 W84 comparisons common to the 11 objects, the median error fell from 16.72′ to 13.91′ and the 90th percentile from 79.35′ to 68.95′. The correctly labelled fit is an optimistic test of the available information. It does not establish that an unknown target can be identified.

For Gonggong the five detections on 25 and 29 June and 6 July 2026 gave 89.82 AU. The median offset on seven later Rubin measurements was 2.79″ (maximum 3.31″). Across all 34 later measurements on eight objects, the all-measurement median was 3.31″ and the 90th percentile was 27.12″. The 12 JPL reference solutions list observations through 2025, before the Rubin measurements. All angular errors were cross-checked with Astropy SkyCoord.

| Year | W84 samples | Gonggong median | All 12 median | Pooled 90th percentile | Within 15′ |
|---|---:|---:|---:|---:|---:|
| 2025 | 47 | 0.15′ | 0.97′ | 5.56′ | 47 |
| 2020 | 50 | 2.94′ | 9.66′ | 49.10′ | 32 |
| 2016 | 50 | 6.55′ | 22.24′ | 102.83′ | 16 |
| 2013 | 46 | 9.94′ | 34.14′ | 149.79′ | 11 |

Across 641 W84 samples, the median miss was 11.56′ and the 90th percentile 57.86′. Repeated epochs for the same body are correlated. All positions fell inside the nominal 90% model spread, but this was very broad (Gonggong median radius 40.2′ in 2016). The forecast uses approximate solar acceleration, geocentric parallax and zero nominal radial speed. A fixed 15′ radius covers 0.196 square degrees. Expanding to the 2016 pooled 90th percentile costs about 9.2 square degrees per epoch. Prefer recent precovery first and refit before going farther back. None of these 36–90 AU comparisons measures recovery beyond 180 AU.

Reproduce offline with `.venv/bin/python -B -m scripts.bench.rubin_history --device cpu` and `.venv/bin/python -B -m scripts.bench.rubin_history_plot`. Raw W84 ephemerides, errors.csv, summary.json and history.png stay in `data/rubin_known/history/`. The explicit --fetch option requests missing monthly [Horizons](https://ssd.jpl.nasa.gov/horizons/) tables. No images or candidate positions were sent.

### Progressive archival replay protocol, 14 December 2026

Use every labelled positive measurement from the first three Rubin nights of each of the same 12 bodies. Reserve later Rubin positions. Keep an unchanged Rubin-only orbit as the direct comparator. Use the same 95% predictive ellipse for both strategies. Score before revealing each earlier position and update the progressive fit only after an in-ellipse match. Report misses without substituting true coordinates. Compare cumulative area over all visits and all steps back to 2016 against a single direct 2016 search. Equal nominal probabilities do not guarantee equal empirical coverage.

Use cached W84 Horizons positions, one eligible month per year chosen by a seeded draw, 2025 through 2013. Simulate one available centroid with independent 0.15″ noise per axis at each chosen date. Repeat with only 2025, 2022, 2019, 2016, 2013 available. Keep identical dates and noise across strategies, seed 20261214. These are hypothetical recoveries, not detections. If real W84 astrometry is available, run it separately using one measurement per observing night and report coverage. No real image access, detection completeness estimate, production run or post-result tuning.

Real astrometry addendum before fitting MPC measurements. Use 2013–2025 nondeprecated W84 optical observations, latest timestamp per local night, with a 0.15″ per-axis floor. For a separate Pan-STARRS check take the latest F51/F52 optical measurement per year, floor 0.20″. Use no other 2026 data. Also test the 2016 W84 sampled position after only 2017–2025 Pan-STARRS matches. Limit this cross-survey check to the subset with Pan-STARRS data. These reference positions may share underlying MPC measurements with Horizons. Retain misses at the same nominal 95% gate.

Additional sensitivity check after seeing the broad direct ellipses. Preserve the original analytic results. For the initial Rubin-only fit compare a second set of 95% ellipses using 512 bound draws from the local six-dimensional Gaussian propagated nonlinearly. Keep the same sampled initial footprint in both branches until the first successful match. Subsequent updates use the analytic model. Report changes and any misses without tuning the gate.

### Progressive replay results, 14 December 2026

The [orbit model](../scripts/rubin_orbit.py) fits barycentric 3D position and velocity, using topocentric station vectors, iterated light time, the Sun and the four giant planets with Astropy's builtin ephemerides. It integrates state derivatives with DOP853 and uses weighted least squares with a velocity prior scaled to the starting distance. The noise model adds a 0.02″ independent Rubin floor and a 0.03″ shared nightly term per axis. The [pointing CLI](../scripts/rubin_plan.py) now outputs local linearized 95% predictive semiaxes in arcseconds, area in square arcseconds and position angle east of north. The pilot CLI assumes 0.12″ Rubin errors. The known-body replay uses individual reported errors. The alternate calculation propagates 512 bound samples from the initial local Gaussian. This sensitivity check is not a full Bayesian orbit posterior. Long, curved uncertainty regions can be poorly represented by a single ellipse.

**Published measurements.** The [MPC observations API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/get-obs/) returned W84 astrometry for only three targets. Both strategies covered all 33 nightly positions. A hit means the reported position fell inside a prediction made before revealing that measurement. This assumes the correct counterpart can be distinguished and that the survey covered the object. It does not demonstrate recovery from pixels. No images were downloaded. All 34 withheld Rubin observations were inside the initial analytic ellipses. Median angular error was 1.97″.

| W84 object | Nights | Direct area for oldest date (deg²) | Cumulative progressive area (deg²) | Oldest error direct → progressive |
|---|---:|---:|---:|---:|
| Ritona | 22 | 1.226 | 0.197 | 674.39″ → 0.06″ |
| 2016 NY210 | 8 | 2.688 | 0.163 | 1,547.66″ → 0.04″ |
| 2022 QF261 | 3 | 0.100 | 0.023 | 507.33″ → 0.66″ |

The direct strategy pays once per object for its oldest position. The progressive strategy pays for all 33 visits. With analytic ellipses the cost dropped from 4.014 to 0.382 deg² (10.5×). With bound initial draws it fell from 2.261 to 0.193 deg² (11.7×). Absolute area estimates are sensitive to the model. If every date is wanted, direct analytic area sums to 28.292 deg² versus the same 0.382 deg² (74×). Epoch areas are added, not unioned. The first match dominates cost. The [chip estimate](../scripts/bench/rubin_area.py) uses a randomly translated, gapless, axis-aligned grid of 2048 by 4096 pixels at 0.263″ per pixel. For the oldest-date task this suggests 422 → 161 chips (analytic) or 242 → 102 (sampled). The estimate ignores actual pointings, gaps, rotation, file bundling and coverage, and does not measure bytes or transfer time.

**Gonggong and other Pan-STARRS checks.** Gonggong has no W84 entries in the downloaded observations. It passed 13/13 F51/F52 epochs. Its 2013 error was 936.3″ direct versus 0.61″ after 12 updates. Across 11 objects the progressive fit passed 123/124, missing 2003 QX113 on 2015-11-04. Direct passed 124/124. The separate test updating with real 2017–2025 Pan-STARRS observations then predicting one *simulated* 2016 W84 point per object passed 11/11. Its median miss fell from 947″ to 0.20″. These tests reuse measurements and are not independent.

**Simulated coverage.** With 12 known objects, annual updates passed 150/156 versus 156/156 direct, with two misses each for Gonggong, 2003 QX113 and 2014 MA70. Three-year steps passed 60/60 for both strategies. Through 2016 all 12 final points were inside the respective ellipses. Cumulative analytic areas were 37.29 deg² direct, 0.0311 annual, 0.0337 every third year. These scenarios supply recent matches by construction. The observed W84 sample began only in 2018, 2022 or 2021 and gives a more cautious estimate. No body here was beyond 180 AU, and the sample is too small for a calibrated survey coverage claim.

Offline reproduction with the local public astrometry caches:

```sh
.venv/bin/python -B -m unittest scripts.test_rubin_orbit scripts.test_rubin_link
.venv/bin/python -B -m scripts.bench.rubin_progressive --device cpu
.venv/bin/python -B -m scripts.bench.rubin_mpc_replay --device cpu
.venv/bin/python -B -m scripts.bench.rubin_mpc_replay --device cpu --sampled
.venv/bin/python -B -m scripts.bench.rubin_area
.venv/bin/python -B -m scripts.bench.rubin_progressive_plot
```

Results and public MPC records stay under `data/rubin_known/history/progressive/`. The separate `scripts.bench.rubin_mpc --fetch` module requests missing public astrometry only. No production search, promotion or image validation.

## Pan-STARRS single-exposure rehearsal, 14 December 2026

The [MAST cutout service](https://outerspace.stsci.edu/spaces/PANSTARRS/pages/298812251/PS1%2BImage%2BCutout%2BService)
returned 22 single-epoch warp FITS cutouts (5.8 MiB on disk, 256 × 256 pixels each).
Two visits each for 11 known objects, with no eligible F51 record for 2022 QF261.
Keep the files and diagnostic chart local in `data/rubin_known/history/progressive/ps1/`.
The manifest records the actual remote paths, requested centers and UTC timestamps.

**Selection matters.** Start with labeled detections from three Rubin nights.
Propagate back using accepted 2015–25 F51/F52 observations, latest per year.
Use published F51 timestamps to select 2010–14 visits with a known report, preferring
grizy labels and separate dates. Center on the propagated position. Only use the
older reported coordinates for scoring. This favors detectable objects and gives
the search the right nights. Published positions may derive from the same images.
No blind completeness or 180–2000 AU sensitivity follows from this sample.

- Three Rubin nights alone would place **0/22** reference positions in a 64″
  square centered on the nominal forecast. For Gonggong the offsets were 807″
  and 797″. This tests the center, not the entire orbital uncertainty region.
- Smooth at 1.7 pixels, require a local peak at least 5 robust background
  sigmas above sky and select the nearest in the nominal 95% prediction
  ellipse (0.25″ per-axis observation error). Refit after each acceptance,
  even a wrong one. Score against a 1″ radius. **16/22** correct within 1″,
  0.175″ median separation, five abstentions, one incorrect acceptance
  (612584, 5.69″). Only the 2014-09-02 visit for 612584 had a nonfinite
  reference pixel. It remains in the denominator as a missed visit.
  Six objects recovered twice and four once. Three
  selections in 528 offset trials on a ±20″ grid. Masks and overlapping
  windows limit this diagnostic. Gonggong measured 0.135″ and 0.177″
  from the references on September 12 and 2, 2014.
- Exploratory second pass through the same fields without anchor positions
  in the fit or ranking. For each peak inside the first Rubin-only 95% region,
  refit the orbit, require a bound fit, search the other visit within its new
  95% region and require a bound refit. Four unique pairs, three correct
  (Gonggong, Ritona, 523724), one incorrect (574441), five ambiguous objects
  and two with no pair. Require independent confirmation before trusting a
  linkage. The fields themselves still used assisted pointing.

### DECam forecasts

For Gonggong at 2013-08-01 04 UTC, comparison to the cached W84 Horizons
position gives 867″ error and 7,516,108 arcsec² nominal 95% area with Rubin
alone. With just Rubin and the two linked PS1 centroids the error was 0.219″
and area 6.74 arcsec². No published W84 measurements for Gonggong were in
the cache. The first eligible 2013 Horizons epoch for each object yielded
11/11 hits using the newer anchors alone and 10/11 after adding pixels.
The false update for 612584 missed by 6.99″. Horizons can share source data.

The following medians use the 22 real Ritona and eight 2016 NY210 W84
nights, withheld from all fits. Each row covered 30/30. These are correlated
checks on two objects, with no DECam pixel search.

| Fit | 95% area (arcsec²) | Error (arcsec) |
|---|---:|---:|
| Three Rubin nights | 10,236,020 | 608.884 |
| Rubin plus pixel positions selected with pointing assistance | 21.355 | 3.358 |
| Rubin plus newer published anchors | 0.691 | 0.049 |
| Rubin plus anchors and pixel positions | 0.620 | 0.126 |

The large gain depends on finding the correct field. Once the newer anchor
measurements were in hand, the median per-night area ratio was only 1.15
and median error grew. For unknown objects, test coverage of the full
uncertainty region and independent third visits before relying on a PS1 match.

Offline reproduction with the cache present follows below. The separate
`--fetch` option requests missing metadata and images and requires download
permission. The output `decam.csv` uses the initial fit in the pair columns
when no unique pair exists. Filter on `pairs == 1` to study accepted pairs.

```sh
.venv/bin/python -B -m scripts.bench.rubin_ps1 --device cpu
.venv/bin/python -B -m scripts.bench.rubin_ps1_plot
.venv/bin/python -B -m unittest scripts.test_image_cache scripts.test_ps1 scripts.test_rubin_link scripts.test_rubin_orbit
```
