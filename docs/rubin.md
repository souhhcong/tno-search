# Rubin alerts: linking distant objects and confirming them in DECam

A feasibility study, still open: can Rubin's public alerts find distant objects that DECam images then confirm? Moved here from `data.md` on 16 December 2026, unchanged. Code: `scripts/rubin_*.py`, `scripts/bench/rubin_*.py`, `fink_fields.py`, `decam_recent.py` (see [scripts/README.md](../scripts/README.md)).

## Public Rubin alerts for a distant-object search, 14 December 2026

[Public alerts began in February 2026](https://rubinobservatory.org/for-scientists/resources/early-science). The DP2 detections in Huang's release predate the stream. Rubin [detects at 5 sigma](https://prompt-products.lsst.io/processing/dia/index.html) on difference images and [filters artifacts and low-reliability detections](https://prompt-products.lsst.io/processing/filtering/index.html). Template availability limits coverage. A missing alert does not establish that a visited position was empty.

- [Fink REST](https://doc.lsst.fink-broker.org/services/api/conesearch/) supports unauthenticated object cone queries. Check small regions this way. Object counts are insufficient to measure per-visit completeness.
- [Fink Data Transfer](https://doc.lsst.fink-broker.org/services/data_transfer/) supports historical night ranges, SQL conditions and selected fields. Registration is needed to consume the Kafka topic. For a pilot use a public calibration field, a margin for motion and 1–2 months of data. Keep individual IDs as 64-bit integers, visit, midpoint MJD TAI, coordinates and uncertainties, band, flux and error, reliability, flags and association IDs. Omit cutouts. Never upload local target lists. Keep singletons, ordinary alerts and known-object matches for controls. Deduplicate by diaSourceId. Do not require a solar-system tag.
- [Lasair](https://lasair-lsst.readthedocs.io/en/main/quickstart.html) also retains singletons. Its introductory filter removes them, so omit that condition.

Near opposition Earth's reflex term is about 3548/r arcsec/day for r in AU. At 180–2000 AU this is 19.7–1.8 arcsec/day. Model projected observer motion rather than enforcing those speeds everywhere. For a pilot compare known moving sources against independent ephemerides, measure accidental links with scrambled dates and check predictions on withheld nights. Test distant sensitivity separately by injecting artificial tracks into the catalogue. Catalogue injections alone cannot measure losses upstream of alert issuance.

Local feasibility check only. Used five published DP2 positions of the doubtful ~198 AU lead. Fitted tangent-plane position, constant angular velocity and inverse distance against Earth's projected barycentric position (Astropy builtin, weights 1/sigma²). Approximate distance 197.1 AU. Leaving out each night in turn gave 189.5–199.0 AU and up to 6 arcsec held-out error. This checks the geometry of preselected points, not blind recovery or physical reality. No broker data downloaded, registration submitted or discovery search run.

### Live no-login Fink REST pilot, 14 December 2026

Selected 16 fields with JSON GET queries, one request at a time. Timings include connection setup when needed and response body transfer, excluding JSON parsing. Sizes are compressed body bytes. The local scripts and logs are in `data/rubin/fink_pilot/`. Run `.venv/bin/python -B data/rubin/fink_pilot/compare.py` to recheck saved responses offline. No pixel data or local target lists were used.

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

The [linker](../scripts/rubin/rubin_link.py) proposes four-night combinations using the projected Earth displacement between the outer two detections. It fits tangent-plane position, transverse velocity and inverse distance with a velocity prior. Uncertainty padding at the distance boundaries lets borderline orbits through. It checks the fifth early night where available, then uses the early covariance to gate each later night independently before a joint refit. Matches compete by night count then fit residual. There is no label, orbit or flux input from the simulator to the fit. The catalogue implementation requires explicit CPU selection.

The [simulator](../scripts/rubin/rubin_pilot.py) integrates separate heliocentric two-body trajectories at actual visit times, using one representative visit per night and a geocentric observer. It places 20 tracks per batch, four at each distance. The first attempt stopped when 180 AU tracks left the cone. Final starts use a 5′ disc offset by half the expected reflex displacement, keeping the track inside the 30′ cone. Distance is defined at the starting epoch. This tests supplied astrometry with no light-time, topocentric offset, pixel response, flux limit or chip gaps. Velocities cover a range of bound directions and speeds, not a population model.

| AU | Early / 600 | At least one late / 600 | Both late / 600 | Four early plus one late, recovered / 600 | Median absolute distance error after late matches, full input | Ten-year error p90, full input |
|---:|---:|---:|---:|---:|---:|---:|
| 180 | 600 | 600 | 598 | 598 | 0.060% | 98″ |
| 250 | 600 | 600 | 600 | 598 | 0.097% | 92″ |
| 500 | 600 | 600 | 600 | 598 | 0.176% | 81″ |
| 1,000 | 600 | 600 | 600 | 600 | 0.389% | 88″ |
| 2,000 | 600 | 600 | 599 | 600 | 0.673% | 77″ |

All seven detections supplied gave 3,000 clean links with at least one later match and 2,997 with both. Median absolute fractional distance error improved from 1.475% to 0.168%. With one random early and one random late measurement removed, 2,998 linked early and 2,994 had a clean late match. Three links mixed unrelated measurements in that test. No link appeared on the unmodified background or in 100 permutations of whole nights reassigned to median observation times. These controls reuse the same sky and omit the population of unobserved contaminants.

The nominal ten-year forecast uses solar acceleration at the initial position and zero radial speed. Against integrated truth, median and 90th percentile offsets among clean recoveries were 38.5″ and 87.4″ with all detections supplied, rising to 139″ and 478″ with two removed. Maximum offsets were 497″ and 2,416″. A point prediction by itself is unsafe for selecting archival CCDs. The [local pointing exporter](../scripts/rubin/rubin_plan.py) includes a model spread from bound state draws with sampled radial velocity. Its spread has no calibrated coverage guarantee. The unmodified pilot produced an empty plan. No DECam images were queried or checked.

Additional [stress tests](../scripts/rubin/rubin_stress.py) used the same linker and 3,000 fresh tracks per condition. With independent 70% per-night retention, 1,517 met the minimum cadence and 1,515 linked cleanly (50.5% overall, three mixed links). With all nights supplied and 0.25″ noise per axis, 2,769 linked cleanly (92.3%, two mixed links). These are imposed scenarios. Rubin's actual per-night retention is unknown. Three early detections cannot seed this version. Improving sparse-night recovery and measuring contamination against more complete alert histories are the priorities before any survey use.

Offline commands from project root, with the downloaded pilot files in place:

```sh
.venv/bin/python -B -m unittest scripts.rubin.test_rubin_link
.venv/bin/python -B -m scripts.rubin.rubin_pilot --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_stress --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_plan --device cpu --mjd-tai 57564.91
```

Local outputs are under `data/rubin/fink_pilot/simulation/` and `data/rubin/fink_pilot/pointings.json`. The example date is a synthetic forecast epoch. Pass repeated --mjd-tai options for known exposure epochs. Only the downloaded seven-night field is wired into this prototype. It has no production approval or DECam validation status.

### Three-night experiment protocol, 14 December 2026

Use the first 100 entries of the local known-body recall list and five additional distant designations queried through Fink. Verify positive SSO alerts within 1″ of JPL Horizons for X05 at TAI midpoints converted to UTC. Mix their astrometry into local cone rows, remove IDs from selection features, and use the first three distinct nights as seeds and the fourth, if available, as a holdout. One clean link requires exclusively the object's verified detections. Report all eligible targets, including misses. Check the default 180–2,000 AU band separately from a 25–180 AU comparison band for nearer objects. A known-object exercise using targeted cutouts cannot measure survey completeness.

Compare three and four nights on the same synthetic tracks with the existing 70% retention mask, fixed seed, and the same later-night rule. Also test exactly three early nights and randomize night assignments on the larger cone. No production run, tuning on these data or DECam validation.

### Three-night results, 14 December 2026

The [linker](../scripts/rubin/rubin_link.py) brackets three nights by the outer pair, predicts the middle observation using projected Earth motion, then checks the fit and extends it to other early nights. A sparse spatial index limits pair construction. The [pointing tool](../scripts/rubin/rubin_plan.py) defaults to three early nights and still requires a later match. Use `--min-nights 4` for the older rule. The library keeps four as its default for existing benchmarks. The nearer comparison band is opt-in only.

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
.venv/bin/python -B -m unittest scripts.rubin.test_rubin_link
.venv/bin/python -B -m scripts.rubin.rubin_known --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_three --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_plan --device cpu --min-nights 3 --mjd-tai 57564.91
```

Local results are `data/rubin/rubin_known/report.json` and `data/rubin/fink_pilot/simulation/three.json`. Public telemetry, Horizons output and one-off fetch scripts stay under `data/rubin/rubin_known/`. This is a catalogue experiment with no DECam validation or production approval.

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

Reproduce offline with `.venv/bin/python -B -m scripts.rubin.rubin_history --device cpu` and `.venv/bin/python -B -m scripts.rubin.rubin_history_plot`. Raw W84 ephemerides, errors.csv, summary.json and history.png stay in `data/rubin/rubin_known/history/`. The explicit --fetch option requests missing monthly [Horizons](https://ssd.jpl.nasa.gov/horizons/) tables. No images or candidate positions were sent.

### Progressive archival replay protocol, 14 December 2026

Use every labelled positive measurement from the first three Rubin nights of each of the same 12 bodies. Reserve later Rubin positions. Keep an unchanged Rubin-only orbit as the direct comparator. Use the same 95% predictive ellipse for both strategies. Score before revealing each earlier position and update the progressive fit only after an in-ellipse match. Report misses without substituting true coordinates. Compare cumulative area over all visits and all steps back to 2016 against a single direct 2016 search. Equal nominal probabilities do not guarantee equal empirical coverage.

Use cached W84 Horizons positions, one eligible month per year chosen by a seeded draw, 2025 through 2013. Simulate one available centroid with independent 0.15″ noise per axis at each chosen date. Repeat with only 2025, 2022, 2019, 2016, 2013 available. Keep identical dates and noise across strategies, seed 20261214. These are hypothetical recoveries, not detections. If real W84 astrometry is available, run it separately using one measurement per observing night and report coverage. No real image access, detection completeness estimate, production run or post-result tuning.

Real astrometry addendum before fitting MPC measurements. Use 2013–2025 nondeprecated W84 optical observations, latest timestamp per local night, with a 0.15″ per-axis floor. For a separate Pan-STARRS check take the latest F51/F52 optical measurement per year, floor 0.20″. Use no other 2026 data. Also test the 2016 W84 sampled position after only 2017–2025 Pan-STARRS matches. Limit this cross-survey check to the subset with Pan-STARRS data. These reference positions may share underlying MPC measurements with Horizons. Retain misses at the same nominal 95% gate.

Additional sensitivity check after seeing the broad direct ellipses. Preserve the original analytic results. For the initial Rubin-only fit compare a second set of 95% ellipses using 512 bound draws from the local six-dimensional Gaussian propagated nonlinearly. Keep the same sampled initial footprint in both branches until the first successful match. Subsequent updates use the analytic model. Report changes and any misses without tuning the gate.

### Progressive replay results, 14 December 2026

The [orbit model](../scripts/common/rubin_orbit.py) fits barycentric 3D position and velocity, using topocentric station vectors, iterated light time, the Sun and the four giant planets with Astropy's builtin ephemerides. It integrates state derivatives with DOP853 and uses weighted least squares with a velocity prior scaled to the starting distance. The noise model adds a 0.02″ independent Rubin floor and a 0.03″ shared nightly term per axis. The [pointing CLI](../scripts/rubin/rubin_plan.py) now outputs local linearized 95% predictive semiaxes in arcseconds, area in square arcseconds and position angle east of north. The pilot CLI assumes 0.12″ Rubin errors. The known-body replay uses individual reported errors. The alternate calculation propagates 512 bound samples from the initial local Gaussian. This sensitivity check is not a full Bayesian orbit posterior. Long, curved uncertainty regions can be poorly represented by a single ellipse.

**Published measurements.** The [MPC observations API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/get-obs/) returned W84 astrometry for only three targets. Both strategies covered all 33 nightly positions. A hit means the reported position fell inside a prediction made before revealing that measurement. This assumes the correct counterpart can be distinguished and that the survey covered the object. It does not demonstrate recovery from pixels. No images were downloaded. All 34 withheld Rubin observations were inside the initial analytic ellipses. Median angular error was 1.97″.

| W84 object | Nights | Direct area for oldest date (deg²) | Cumulative progressive area (deg²) | Oldest error direct → progressive |
|---|---:|---:|---:|---:|
| Ritona | 22 | 1.226 | 0.197 | 674.39″ → 0.06″ |
| 2016 NY210 | 8 | 2.688 | 0.163 | 1,547.66″ → 0.04″ |
| 2022 QF261 | 3 | 0.100 | 0.023 | 507.33″ → 0.66″ |

The direct strategy pays once per object for its oldest position. The progressive strategy pays for all 33 visits. With analytic ellipses the cost dropped from 4.014 to 0.382 deg² (10.5×). With bound initial draws it fell from 2.261 to 0.193 deg² (11.7×). Absolute area estimates are sensitive to the model. If every date is wanted, direct analytic area sums to 28.292 deg² versus the same 0.382 deg² (74×). Epoch areas are added, not unioned. The first match dominates cost. The [chip estimate](../scripts/rubin/rubin_area.py) uses a randomly translated, gapless, axis-aligned grid of 2048 by 4096 pixels at 0.263″ per pixel. For the oldest-date task this suggests 422 → 161 chips (analytic) or 242 → 102 (sampled). The estimate ignores actual pointings, gaps, rotation, file bundling and coverage, and does not measure bytes or transfer time.

**Gonggong and other Pan-STARRS checks.** Gonggong has no W84 entries in the downloaded observations. It passed 13/13 F51/F52 epochs. Its 2013 error was 936.3″ direct versus 0.61″ after 12 updates. Across 11 objects the progressive fit passed 123/124, missing 2003 QX113 on 2015-11-04. Direct passed 124/124. The separate test updating with real 2017–2025 Pan-STARRS observations then predicting one *simulated* 2016 W84 point per object passed 11/11. Its median miss fell from 947″ to 0.20″. These tests reuse measurements and are not independent.

**Simulated coverage.** With 12 known objects, annual updates passed 150/156 versus 156/156 direct, with two misses each for Gonggong, 2003 QX113 and 2014 MA70. Three-year steps passed 60/60 for both strategies. Through 2016 all 12 final points were inside the respective ellipses. Cumulative analytic areas were 37.29 deg² direct, 0.0311 annual, 0.0337 every third year. These scenarios supply recent matches by construction. The observed W84 sample began only in 2018, 2022 or 2021 and gives a more cautious estimate. No body here was beyond 180 AU, and the sample is too small for a calibrated survey coverage claim.

Offline reproduction with the local public astrometry caches:

```sh
.venv/bin/python -B -m unittest scripts.common.test_rubin_orbit scripts.rubin.test_rubin_link
.venv/bin/python -B -m scripts.rubin.rubin_progressive --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_mpc_replay --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_mpc_replay --device cpu --sampled
.venv/bin/python -B -m scripts.rubin.rubin_area
.venv/bin/python -B -m scripts.rubin.rubin_progressive_plot
```

Results and public MPC records stay under `data/rubin/rubin_known/history/progressive/`. The separate `scripts.rubin.rubin_mpc --fetch` module requests missing public astrometry only. No production search, promotion or image validation.

## Pan-STARRS single-exposure rehearsal, 14 December 2026

The [MAST cutout service](https://outerspace.stsci.edu/spaces/PANSTARRS/pages/298812251/PS1%2BImage%2BCutout%2BService)
returned 22 single-epoch warp FITS cutouts (5.8 MiB on disk, 256 × 256 pixels each).
Two visits each for 11 known objects, with no eligible F51 record for 2022 QF261.
Keep the files and diagnostic chart local in `data/rubin/rubin_known/history/progressive/ps1/`.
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
.venv/bin/python -B -m scripts.rubin.rubin_ps1 --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_ps1_plot
.venv/bin/python -B -m unittest scripts.common.test_image_cache scripts.rubin.test_ps1 scripts.rubin.test_rubin_link scripts.common.test_rubin_orbit
```

## Rubin orbit, then a targeted look in DECam (stage 1), 15 December 2026

The question here is whether a distant object that Rubin alerts on can be confirmed in DECam images. It uses the tuning tile only: E1 `t-04+02` with the 1,200 gravity fakes of `v18_bench.py` (`kbo` colours, 180–2000 AU, r 23–26). No new maps or images were used. [`rubin_decam.py`](../scripts/rubin/rubin_decam.py) does the following for each fake:

1. Simulates Rubin positions in 2026 from the fake's true state, two visits per night. The error per axis is 0.1″ at r 24.5 and shrinks for brighter fakes.
2. Fits an orbit with `rubin_orbit.py`.
3. Predicts where the 2016 images show the fake.
4. Accepts the brightest saved `v17_tier1_v2` peak within 2″ of the truth, if it lies inside the 99.9% region (with 0.8″ added for v17's position error) and passes a cutoff. The cutoff is set so that chance peaks inside that region, counted from the 31 control runs, number at most 0.01 per object.

Only position is used. For near fakes v17 trades distance against motion and can be 2″/day off in motion while its position is right.

Rubin cadences:
- **3 nights:** the minimum, within two weeks.
- **1 season:** 11 nights over four months around the 2026 opposition.
- **2 seasons:** the same again in 2027.

Linking errors, false alerts and missed Rubin nights are not simulated. Each fake is assumed to be on every Rubin night.

| Rubin cadence | Region at 2016, median (90th pct.) | Chance peaks inside at the blind cutoff | r ≤ 24.5 (Rubin sees it), of 603 | r 24.5–25.5, of 386 | r 25.5–26, of 211 |
|---|---|---|---|---|---|
| blind `v17` (cutoff 7.72, 5 per deg²) | n/a | n/a | 590 | 288 | 17 |
| 3 nights | 3.9 million arcsec², about 7 CCDs (15 million) | 1.6 per object | 589 | 268 | 12 |
| 1 season | 3,300 arcsec² (24,000) | 0.0014 per object | 590 | 288 | 18 |
| 2 seasons | 74 arcsec² (290) | 0.00003 per object | 592 | 303 | 25 |

- **Rubin's objects are bright in our stacks.** The five-season DECam stack on this tile reaches about 1 mag below a single Rubin visit, so blind v17 already finds 590 of the 603 fakes Rubin could see. The 13 it misses have no saved v17 peak at all, though they lie on 9–21 nights. Targeting cannot recover those from the v17 lists.
- **With one Rubin season, a match in DECam is almost never chance.** The region is small: one CCD per exposure covers it.
- **With three nights, the region is larger than the tile.** Chance peaks are common there, and the cutoff (8.39) sits at the highest control peak, so its chance rate is not measured. Bright objects still pass. The orbit fit's covariance did contain every true position.
- **This is a lower bound.** v17 saves no peak below about 5.85, and the cutoffs never reached that floor. A forced stack along the predicted orbit (stage 2) could go deeper, which matters for fainter fakes and for the 13 missing peaks.
- **This tile is unusually deep.** It has five seasons, and a fake sits on a median of 22 nights. Most of the DECam archive has far fewer exposures per field, so the recovery fraction there is untested.

**Recent DECam images first.** A Rubin orbit predicts recent DECam images much better than old ones. `rubin_decam.py areas` measures the median 95% region for the 153 fakes with r ≤ 24.5 (every fourth fake), including 0.1″ of measurement error:

| Rubin cadence | Oct 2025 | Jul 2025 | Oct 2024 | Oct 2019 | Nov 2016 | Oct 2013 |
|---|---|---|---|---|---|---|
| 3 nights | 4,200 arcsec² (271″ half-length) | 6,400 | 18,000 | 341,000 | 800,000 (2,711″) | 1,615,000 |
| 1 season | 2 (1.6″) | 4 | 10 | 234 | 674 (24″) | 1,417 |

- **Three nights are enough for 2025.** The region one year back is about 190× smaller than in 2016, a thin strip about 540″ long. Earth is in about the same place a year earlier, so the poorly known distance hardly matters.
- **This suggests searching the nearest DECam season first.** A match there shrinks the region for every older season, as in the progressive replay above.
- **The tuning tile has only 2013–2019 images,** so no recent image has been searched yet.

**What DECam took in 2024–2025, checked 15 December 2026.** [`decam_recent.py`](../scripts/common/decam_recent.py) asked the NOIRLab archive for exposure records only, with no images. It counted calibrated g, r, i and z exposures of at least 30 s, treating each as a 3 deg² disc and ignoring CCD gaps:

- **82,133 exposures** (37,744 in 2024 and 44,389 in 2025). All of 2024 and 39,526 of 2025 are public today. The median time from exposure to release is 180 days.
- **Area within Rubin's main survey band (Dec −70° to +5°, 21,180 deg²) seen in 2024–2025:**

  | Exposures | ≥1 night | ≥2 nights | ≥3 nights | ≥5 nights | ≥4 exposures |
  |---|---|---|---|---|---|
  | All | 11,818 deg² (56%) | 7,799 (37%) | 5,034 (24%) | 2,385 (11%) | 6,223 (29%) |
  | Public now | 11,628 | 7,418 | 4,782 | 2,276 | 5,880 |

- **One recent exposure is shallow.** The archive's median listed depth for one exposure is r 23.24, g 23.58, i 23.35 and z 22.38. I have not checked how the archive defines this depth. On those figures, one exposure confirms only Rubin objects brighter than about r 23.2. Four stacked exposures reach roughly 24.0, still short of Rubin's 24.5.
- **So recent images help about half of Rubin's sky, mostly for bright objects.** Where 2024–2025 images exist, the strip they need is thin. Rubin objects near its limit still need the deeper 2013–2019 stacks, searched over the larger region that one Rubin season leaves.
- **The programmes with the most exposures were 2024B-763968 (13,012), 2019A-0305 (8,224) and 2025A-729671 (8,033).** Records are in `data/common/decam_recent/`.


**Faint real alerts, 15 December 2026.** The only real alerts held locally are the 619 positive alerts of the 30′ southern field (RA 330°, Dec −12.4°, on the ecliptic, seven nights in 2026). 397 of them have S/N below 10. The median magnitude of all 619 is 23.1, mostly in i. `rubin_link.link` was run on the faint ones and on all of them, needing 3 and then 4 of the five early nights at 180–2000 AU. **It found no links in any of the four runs.** The field is about 0.8 deg², where an object beyond 180 AU is unlikely, so this says nothing about the method's sensitivity.

DECam 2024–2025 coverage within 1° of that field is 3 r exposures on 3 nights in 2024, none in g, r, i or z in 2025, and 23 medium-band exposures. A real test needs alerts from far more sky. Either run many more Fink REST cone queries, or use the Fink bulk export, which needs the user to register.

**Faint alerts along the ecliptic, 15 December 2026.** [`fink_fields.py`](../scripts/rubin/fink_fields.py) asked Fink's public cone search for 2° cones every 3.5° along the ecliptic from RA 270° to 60°, one request at a time (42 MB gzipped, in `data/rubin/fink_fields/`).
- **Where the alerts are:** 25 cones from RA 280.5° to 4.5° hold alerts, about 300 deg². Cones at RA 270–277° and 8–57° returned none. Each cone has 2–12 Rubin nights, mostly late June to mid-July and late October to mid-November 2026.
- **What was kept:** one row per Rubin object, keeping objects with at most two detections (a mover beyond 180 AU makes one new object per night). That leaves 314,889 detections, 223,031 of them faint (S/N below 10). Overlapping cones count some twice.
- **How they were linked:** the linker ran over windows of up to six nights within 20 days, with later nights up to 150 days out, needing 3 or 4 nights at 180–2000 AU. Controls were 10 whole-night shuffles per cone.
- **Check on simulated objects:** on the real 30′ field, with each night kept with probability 0.7, the windowed search linked 161 of the 162 simulated objects that kept at least three early nights, with one mixed link.

| Alerts | Links, 3 nights | Links, 4 nights | Chance links per run, 3 nights (controls) | 4 nights |
|---|---|---|---|---|
| Faint (S/N < 10) | 1 | 0 | 1.2 | 0 |
| All | 3 | 0 | 4.1 | 0 |

**No link needing four nights, and the three-night counts match chance.** [`rubin_backsearch.py`](../scripts/rubin/rubin_backsearch.py) fitted each link with `rubin_orbit` and listed the 2024–2025 DECam exposures whose field holds the predicted position:

- **Faint link, cone `ecl294.5`, 534 AU, bound, χ² 5.8:** r 23.86 (S/N 5.7) on 9 July, r 23.18 (S/N 5.3) on 13 July and i 23.90 (S/N 5.5) on 14 July 2026. The two r detections differ by 0.7 mag at about S/N 5.5, which is suspicious. Two public 90 s exposures on 23 May 2025 (r and z) hold it, where the 95% region is 1,141″ × 19″.
- **Link of all alerts, cone `ecl294.5`, 623 AU, χ² 32.6:** r 23.52, 20.48 and 22.42. A 3 mag spread means it mixes unrelated sources.
- **Link of all alerts, cone `ecl322.5`, 145 AU, χ² 20.5:** z 22.70, i 23.03 and i 22.40. The fit is poor.

Lessons:
- Three-night links of faint alerts are dominated by chance at this alert density.
- Brightness consistency between nights should be a cut.
- Even a three-night link gives a thin 2025 strip that a few public DECam exposures cover.

`backsearch.json` and `links.json` in `data/rubin/fink_fields/` hold the details.

**The faint 534 AU link checked in DECam images, 15 December 2026.** [`rubin_check.py`](../scripts/rubin/rubin_check.py) refitted the link and drew 2,048 bound orbits from its fit. On 23 May 2025 they land on one CCD per exposure: S21 of the r exposure and S8 of the z exposure. The linear 95% ellipse is 1,141″ × 19″, but bound orbits fill only about 296″ × 84″: they stop sharply at the ends of the strip. Only those two CCDs were downloaded (image, mask and weight, 22 MB, in `data/rubin/rubin_check/link0/`).

> **Correction, same day.** The first pass searched only pixels within one FWHM of an orbit sample, 4,114 arcsec². The samples are about 2″ apart, so that was a quarter of the region, and its "rejected" verdict was wrong. The region is now the convex hull of the samples widened by one FWHM (14,860 arcsec²), and fakes are spread over all of it. A fitted ellipse is no good either: it overshoots the ends of the strip.

- **Depth in r** (90 s, 0.83″ seeing): 600 real-star fakes spread over the region were found at S/N ≥ 4 in 100% of cases at r 23.0–23.5, 31% at 23.5–24.0 and 5% at 24.0–24.5. 16.8% fell on an existing source, where a real object would look static. In z only part of the region lands on S8, and z reaches only 21.8 (5σ), so z barely constrains it.
- **What is there:** 222 sources at S/N ≥ 4 in the r region.
- **Static template from August 2021:** program 2021A-0062 took about 150 VR exposures of 120 s on 9–11 August 2021 that cover this sky (public since 2022). `rubin_check.py template` stacked 16 from the night of 9 August, one CCD (S23) each, 108 MB, aligned within 1 pixel, to about r 24.4 (5σ, VR scaled to the r zero point). Four years earlier a bound orbit at 534 AU is hundreds of arcseconds away, so a source in the stack is static. DELVE DR2 was too shallow here (one r epoch), and Legacy Survey DR10 does not cover the field.
- **208 of the 222 are in the 2021 stack.** The 14 outside it lie on or beside saturated stars and are r 21.6 or brighter. Two faint ones (r 23.87 and 23.93, S/N 4.4 and 4.2) are in the stack at S/N 4.6 and 5.0, and the cutouts show clear sources there (`template_weak.png`).
- **The one source missing from the 2021 stack** is r 22.38 at S/N 15, star-shaped, at 293.17602, −20.52678. SkyBoT lists the Hungaria asteroid 2023 UC49 (V 22.3) 0.2″ away at that moment. It is 7.6σ brighter than the Rubin mean (23.45 ± 0.14), so it is not the link either way.
- **Verdict for 2025: not rejected.** Every source in the region is explained. But a real object near the Rubin brightness would have been missed about 45% of the time, counting the 17% of the region under static sources. So the check goes on to earlier epochs.

**Going back in time** (`rubin_check.py history` lists every public DECam exposure, any year, whose field holds the region at its epoch; `history.json`):

| Night | Band | Exposures | Region length | Can it test the link? |
|---|---|---|---|---|
| 2025-05-23 | r, z | 1 + 1 | 296″ | partly (above) |
| 2023-07-14 to 21 | g | 6 | 870″ | no: archive depths 20.6–23.9, and the object should be g ≈ 24.2–24.5 |
| 2022-08-15 | i | 2 | 1,160″ | weakly: depth 23.5, 86% of the region covered |
| 2021-08-08 to 11 | VR | 148 (134 on the 9th) | 1,450″ | yes: one night stacks well past r 24.5 |
| 2021, 2019 | i, z, g | 1–2 per night | 1,450–2,050″ | no: single 90 s exposures |
| 2016-05-17 | r, g | 3 + 3 | 2,910″ | weakly: 61 s r |

**9 August 2021.** The orbits agree on the motion across the night (1.58″ westward) to 0.004″, so one shifted stack covers the whole region (275,100 arcsec², 1,450″ long). [`rubin_epoch.py`](../scripts/rubin/rubin_epoch.py) stacked the 40 best-seeing exposures of that night (seeing 0.77–0.91″) along the motion, on CCDs S22 and S23. The static template is 9 exposures from 8, 10 and 11 August (3.6–5.2 px seeing): three from 8 August have no zero point and two were blurrier than 6 px. Downloads came to 216 CCD files (about 700 MB, in `data/rubin/rubin_check/link0/decam_2021-08/`).
- **Depth:** the night stack reaches r 24.84 (5σ, VR on the r zero point), the template only 23.69. 600 moving fakes with real star shapes were found at S/N ≥ 5 in 100% of cases down to r 24.25 and 95% at 24.25–24.5. But 24% landed where the template shows a source (S/N ≥ 3 within 1.3″) and would be taken for static: 71–78% survive at r 22.5–23.75, 57–66% at 23.75–24.5. 0 negative peaks at S/N ≤ −5.
- **Motion test:** between the first and second half of the night, a static source shifts by −2.19, +0.40 px in the moving stack, while the object stays put. The share of static sources (template S/N ≥ 5) that look like movers by this test: about 50% at stack S/N 5–8, 10% at 10–15, 4% at 15–30, 1.6% above 30. The object at r 23.2–23.9 would sit at S/N 12–18.
- **Result:** 5,019 peaks at S/N ≥ 5 in the region. 366 are not in the template, and 10 of those also pass the motion test (`epoch_2021-08-09_survivors.png`). Three, at S/N 18.3, 8.5 and 6.2, sit on the rim of masked saturated stars where the template is empty. The other seven, r 24.7–25.0, show a faint source at the same spot in the template (S/N 1.9–2.9, just under the cut). **No moving object.**
- **Odds of having missed it:** at the Rubin brightness a real object would have been found and kept about 70% of the time in 2021 (76% survive the template, times about 93% for the motion test), against about 55% in 2025. If the two are independent, the chance of missing it both times is about 0.45 × 0.3 ≈ 13%. Most of what is left is the 24% of the 2021 region where the shallow template marks a source. Subtracting the template instead of vetoing on it would recover much of that with the files already on disk.
- **Older epochs left:** single 61–90 s exposures in i, z, g and r (2021-07, 2021-04, 2019, 2016), over regions 1,450–2,910″ long. Each would detect the object less than half the time, and these epochs have no templates of their own.

**Is the region right? 15 December 2026.** [`rubin_coverage.py`](../scripts/rubin/rubin_coverage.py) simulated 500 objects on random bound orbits (250–1500 AU) through the link's first position. It computed their true positions on the link's three Rubin times with `common.orbits.integrate_gravity` (the integrator checked against real KBOs, not the fitting code), added each detection's own error plus 0.03″ per night, and ran the same fit and sampling. Then it checked the true positions on the searched DECam dates against the searched regions.

| | 23 May 2025 | 9 August 2021 |
|---|---|---|
| Truth in the searched region (hull of 2,048 samples, widened by one FWHM) | 99.7% | 99.7% |
| Same, hull of 1,024 samples (as the 2021 search used) | 98.4% | 98.4% |
| Fits at 400–700 AU, like this link: hull of 1,024 or 2,048 samples | 121 of 121 | 121 of 121 |
| Linear 95% ellipse | 98.7% | 98.7% |

- **The region is right**, and the 2021 search lost nothing by using 1,024 samples at this distance. `rubin_epoch.py` now uses 2,048.
- **The fit's distance is good to 5%** (fitted over true: 0.955–1.055 for 90% of objects): the bound limit and the velocity prior fix it even from five days of Rubin data.
- **The link fits worse than real objects do:** only 6% of the simulated objects got a fit χ² of 5.8 or more, as the link did. That is another sign it is chance.
- **Pipeline gap:** 24% of simulated objects got no region at all, because fewer than 2.5% of draws from their fit were bound and `sample_directions` gave up. This happens at all speeds (18% of objects below half the escape speed). It did not affect this link, but a pipeline would lose those objects. It needs more draws or a sampler that does not rely on the Gaussian fit.

```sh
.venv/bin/python -B -m scripts.rubin.rubin_check plan --link 0 && .venv/bin/python -B -m scripts.rubin.rubin_check fetch --link 0
.venv/bin/python -B -m scripts.rubin.rubin_check search --link 0   # then: template --link 0 --night 2021-08-09, history --link 0
.venv/bin/python -B -m scripts.rubin.rubin_epoch --link 0 --night 2021-08-09 --tmpl 2021-08-08,2021-08-10,2021-08-11
.venv/bin/python -B -m scripts.rubin.rubin_decam fit --device cpu     # 3,600 fits in about 1 min on 8 cores
.venv/bin/python -B -m scripts.rubin.rubin_decam report               # writes data/rubin/rubin_decam/report_fits.json
.venv/bin/python -B -m scripts.rubin.rubin_decam areas --device cpu   # region size at each DECam date
.venv/bin/python -B scripts/common/decam_recent.py fetch && .venv/bin/python -B scripts/common/decam_recent.py report   # 2024-2025 coverage
.venv/bin/python -B -m scripts.rubin.fink_fields fetch && .venv/bin/python -B -m scripts.rubin.fink_fields link --device cpu   # ecliptic alerts, links, controls
.venv/bin/python -B -m scripts.rubin.rubin_backsearch test --device cpu   # links to DECam exposures, simulated movers
```
