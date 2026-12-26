# Other surveys and archives

What other teams searched, and which public images (HSC, Euclid and others) cover our fields. Moved here from `data.md` on 16 December 2026, unchanged. For the HSC-SSP search itself see [hsc-deep-plan.md](hsc-deep-plan.md). For each archive's current status and access see [observatories.md](observatories.md); it is newer than the status notes below.

## Huang et al. archive search, checked 14 December 2026

The local [release](https://huggingface.co/datasets/huangzs/decam-tno-candidates/tree/8a4843a7ce89b6bf69aca327899eda2b490d9e92) is in `data/surveys/decam-tno-candidates/` (7,174 tracked files, Git integrity checked). It has tables and evidence only. A shallow Git clone worked after per-file HF requests hit HTTP 429. Run `.venv/bin/python -B data/surveys/huang_distance_audit.py` locally to repeat the distance checks.

### How they moved the images

The [transfer log](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/download/fill/README.md) describes a NERSC mirror and 154.4 TB of gaps. They subtracted existing holdings from a manifest, split the remaining work among sites, and used [whole-file retrieval](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/download/fill/fetch.py) from NOIRLab via /api/retrieve/{md5}/ for calibrated science, weight and mask files. They checked sizes and hashes, with FITS data checks for stale hashes. Completed files survive restarts. The [pipeline](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/conveyor/PIPELINE.md) used Globus and rsync to relay files and a 200 GB Mac buffer. Their controller shared 5–10 streams per device, backed off on limits and increased slowly. One simultaneous reading was 105 MB/s at NERSC, 47 at Lonestar6 and 51 on the Mac. The reported 640 MB/s was between clusters. These are their measurements.

Our scripts/common/ccd_download.py already switches between streams and selected HDUs. scripts/common/cross_archive.py notes about 30 s staging for selected HDUs. Before changing policy, measure time to first byte, downloaded bytes, retries and total time per usable CCD on identical E1 tuning requests. Compare the current policy with one shared whole-exposure stream for dense requests. Keep sparse requests separate. No new image transfers or local throughput tests were made.

### What the search covered

The [small-field solver](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/rsi-loop/planet-search/rsi/REFERENCE_SOLVER.md) used night stacks and pixel scores. The [archive detector](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/detect/archive5/tacc/detect.py) extracted single-exposure peaks. The [gen067 linker](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/programs/decam-big-tno/r2/gen067/finder.py#L5131-L5149) schedules 110–1,200 AU between the 38% and 42% deadlines of its pass budget. Unused time can carry over and late passes can be skipped. 263 candidate records mention gen067, including combined runs. Logs proving completed coverage or sensitivity above 180 AU are unavailable in the release.

Of 510 DECam rows, 499 have full elements. Using r = a(1−e²)/(1+e cos ν) at each listed epoch gives a maximum of 64.24 AU. The 13 with a > 180 AU have r ≤ 60.40 AU. Seven partial ellipses have aphelia below 180 AU. Three remaining records have field labels around 32–40 AU and one reports 44.43 AU in prose. Independently, propagating the 494 available fitted Cartesian states with solar gravity to 9,747 distinct (body, W84 time) pairs gives a maximum near 66.5 AU. This approximates the published fits and does not independently verify detections. The separate Rubin table has one of 346 fits beyond 180 AU, flagged doubtful by the authors. No evidence here establishes completeness for faint objects in our distance range.

## Subaru HSC coverage of our fields, 15 December 2026

SMOKA (smoka.nao.ac.jp) refused connections from this Mac on ports 80 and 443 on 15 December 2026, so the raw-frame archive was not searched. The HSC Legacy Archive (HSCLA2020, `hscla.mtk.nao.ac.jp/datasearch/`, login needed) was searched instead. It lists PI-programme exposures through 2020 and **leaves out the HSC-SSP survey**, so SXDS/XMM-LSS coverage from SSP comes on top of these numbers.

Query: per-CCD rows of `la2020.frame`, binned on each field's tile grid (1/6°, the 135 tile cells of `data/common/field_runs/e1/layout.json`). A tile counts as covered when at least one CCD centre falls in its cell. "g–z" means HSC-G, R, R2, I, I2 or Z; narrow bands are left out. A season runs from July to June and is named by its starting year.

| Field | Tiles touched | ≥3 g–z nights | ≥2 seasons | ≥3 seasons | Seasons |
|---|---|---|---|---|---|
| C1 | 107 | 66 | 66 | 66 | 2014, 2016, 2017, 2018 |
| C2 | 73 | 39 | 43 | 42 | 2014, 2016, 2017, 2018 |
| C3 | 135 | 125 | 125 | 125 | 2014, 2016, 2017, 2018 |
| S1 | 103 | 47 | 7 | 0 | 2016, 2017 |
| S2 | 115 | 76 | 73 | 47 | 2014, 2016, 2018, 2020 |
| X1 | 134 | 93 | 118 | 83 | 2014, 2015, 2016, 2020 |
| X2 | 56 | 52 | 13 | 4 | 2014, 2015, 2016, 2020 |
| X3 | 128 | 111 | 60 | 15 | 2015, 2016, 2020 |
| E1 | 0 | 0 | 0 | 0 | none (Dec −43 peaks at about 27° altitude from Maunakea) |

E2 was not queried.

HSC nights in the same season as our DECam images (MJD 57680–57724, 18 October to 1 December 2016):

- **27–30 September 2016, HSC-G, 90 s, seeing 0.43–1.0″:** four nights in a row over S1, S2, X1 and X3, plus one visit over X2. These are about three weeks before our DECam window and are the most useful set for extending a DECam arc.
- S2: HSC-Z on 5–8 August 2016, HSC-R on 26 November and 25 December 2016.
- S1: one HSC-R visit on 25 December 2016.
- C1–C3: NB0921 on 3 January 2017 and three short HSC-Z visits on 22 January 2017.
- X1–X3: NB0973 (1200 s, CHORUS) on 27 and 29 January 2017.

Single-exposure depth for HSC-G at 90 s was not measured here. The `maglimit` column is empty for these frames.

**Single-night signal, HSC against DECam at X3 `t-05+03` (15 December 2026).** Both are estimated the same way, from header or archive values only: a sky-limited, Gaussian-PSF S/N for an object of r = 25.55 (the X3 detections). DECam uses `MAGZERO`, `AVSIG` and `FWHM` from the 2016 CCD headers, with median KBO colours r − i = 0.28 and r − z = 0.16. HSC uses the archive's `zeropt` and `sigma_sky`, and g − r = 0.6–0.9.

| | Per exposure | Per night |
|---|---|---|
| DECam 2016 (14 nights, r 400 s, i 360 s, z 330 s, seeing 1.05–1.61″) | r 400 s: S/N 0.9–1.6 (5σ r 23.5–24.5); z 330 s: 0.3–0.7 | median **1.34**, range 0.50–2.38; all 14 nights together 5.7 |
| HSC 30 Sep 2016 (2 × g 90 s, seeing 0.91–0.93″) | 1.3–1.9 (5σ g 24.98–25.16) | **1.9–2.7** |

One 90 s HSC exposure gives about as much signal as DECam's best 400 s r exposure, and the HSC night beats every DECam night on this tile. Only one HSC night covers this spot, though, while DECam has 14 in 2016 alone, so DECam carries far more total signal. The detections' measured nightly S/N in the search (about 2–4 on their best nights) is above these expectations. That is what selection near the cutoff does, whether or not they are real.

## Public data with the strongest single-night signal, 15 December 2026

Scale: S/N on one night (or one visit) for an object of r = 25.55, the brightness of the X3 detections. Only the DECam and HSC-PI rows come from our own header and archive numbers. The rest are scaled from published depths and are estimates.

| Data | Our fields | Years | Public? | Single-night S/N (r = 25.55) |
|---|---|---|---|---|
| Euclid VIS, Deep Field Fornax (Q1 March 2025, DR1-Foundation 12 Nov 2026) | C1–C3 (EDF-Fornax contains CDF-S) | 2024– | yes, no login | **~11–12 per visit** (5σ point source I_E 26.2 at Wide depth; I_E ≈ r − 0.2 to −0.3). Planned cadence 7 visits in 7 days every 6 months; the DR1 visit count was not checked. Space PSF 0.16″, observer at L2 |
| HSC-SSP Deep / UltraDeep (PDR3) | X1–X3 (XMM-LSS, SXDS) | 2014–2020 | yes, free SSP account (not the HSCLA one) | **~6–9 per night** if about four 150–300 s r visits a night (scaled from our measured HSC depth; visit counts not checked) |
| HSC PI programs (HSCLA, SMOKA) | C, S, X, not E1 | 2014–2020 | yes | 1.9–2.7 (two 90 s g on 30 Sep 2016 at X3) |
| DECam DES SN (what we use) | all | 2013–2018 | yes | median 1.3, best 2.4 (X3 `t-05+03`, 2016) |
| VST VOICE r | C (CDFS); ELAIS-S1 only u band | 2011–2015 | ESO archive | ~1.5 per 30 min epoch (from the 26.1 stack over ~30 epochs) |
| Rubin DP1 (ECDFS 854 visits, also XMM-LSS, ELAIS-S1 deep drilling) | C, later X and E | 2024– | **no**: data-rights holders only | — |

Not covered: E1 (ELAIS-S1). No public dataset deeper than DECam was found there. Euclid Wide DR1 coverage of ELAIS-S1 was not checked; the HEALPix coverage file would answer it.

Sources: [Euclid Q1](https://euclid.caltech.edu/page/euclid-q1-data-release), [DR1 timeline](https://www.cosmos.esa.int/web/euclid/dr1-timeline), [DR1 expected coverage](https://www.cosmos.esa.int/web/euclid/euclid-dr1-expected-coverage), [Euclid in a nutshell / depth](https://arxiv.org/pdf/2211.09668), [Euclid SSO pipeline](https://oro.open.ac.uk/102961), [HSC-SSP PDR3](https://hsc-release.mtk.nao.ac.jp/doc/?p=2089), [VOICE](https://pos.sissa.it/275/026), [Rubin DP1](https://arxiv.org/pdf/2603.23786).

### Earlier moving-object work with HSC and Euclid, checked 15 December 2026

None of these work the way we do: a shift-and-stack search over many nights and seasons, beyond 180 AU, in the SSP Deep and UltraDeep fields over X1–X3 or the Euclid deep fields over C1–C3.

- **HSC-SSP, catalogue linking:** [Chen et al. 2018](https://arxiv.org/abs/1705.01722) searched SSP data release 1 (2014–2015) by linking single-visit detections, after a machine-learning cut of stationary and false sources ([Lin et al. 2018](https://arxiv.org/abs/1704.06413v1)). It found 400 known and 43 new small bodies; candidates with a > 20 AU were checked by eye. The authors note that SSP's cadence was not designed for moving objects.
- **HSC-SSP, citizen science ([COIAS](https://subarutelescope.org/en/news/topics/2024/05/09/3400.html), from July 2023):** volunteers mark moving sources in SSP images, and reports go to the MPC. By May 2024 there were 144 provisional TNO designations ([ASJ P318a](https://www.asj.or.jp/nenkai/archive/2024b/pdf/P318a.pdf)), and by April 2025 over 5,000 designations of all kinds ([Subaru, 2025](https://subarutelescope.org/en/news/topics/2025/04/23/3547.html)). This is single-visit detection, so it only finds objects bright in one visit. Which SSP fields COIAS uses was not checked.
- **HSC-SSP colours:** [Terai et al. 2018](https://arxiv.org/pdf/1704.05941) measured colours of known TNOs in SSP. It is photometry, not a search.
- **HSC PI, Planet Nine search:** [More, Brown, Batygin, Yoshida et al. (ASI 2023 abstract)](https://astron-soc.in/asi2023/abstractdetails/ASI2023_588) imaged over 200 deg² near the predicted aphelion region on consecutive nights (21 nights, about 40% lost to weather). Difference imaging with the Rubin pipelines, linking, and over 90% recovery of injected objects to a median depth above 24. No paper with the result was found. Their 2022 slides say ZTF, Pan-STARRS, DES and HSC together rule out about 84% of the Planet Nine parameter space.
- **HSC PI, shift-and-stack:** [New Horizons Subaru TNO survey (Porter et al. 2024)](https://arxiv.org/abs/2407.21142) used KBMOD, found 239 TNOs to r ≈ 26.5, and reports an excess beyond about 70 AU. Its field is along the New Horizons direction, not ours.
- **Unreviewed linkages:** some amateur projects link Subaru (MPC code T09) single-night tracklets into TNO orbits ([Zenodo](https://zenodo.org/records/25110819), [subaru-64](https://github.com/sandover/subaru-64)). None is confirmed.
- **Euclid:** only a method so far. [Nucita et al. 2025](https://arxiv.org/abs/2501.05023) covers objects moving 0.1–10″/hr, KBOs included, and was tested on simulated images. An [EPSC-DPS 2025 abstract](https://meetingorganizer.copernicus.org/EPSC-DPS2025/EPSC-DPS2025-1399.html) reports asteroid streaks. No Euclid TNO search or discovery was found.
