# HSC-SSP search in Planet X2's band

**Stopped by user request on 16 December 2026.** Four bright-mode cells were searched with zero real candidates. The final section lists incomplete work. Do not resume without a new request. The original plan follows. A separate draft covers [other distant objects in DEEP2-3](hsc-deep2-3-search-plan.md).

"Planet X2" is the planet of Lykawka, Bernardinelli & Horner (2026, [arXiv:2611.39197](https://arxiv.org/abs/2611.39197)), not the DES field X2. The paper gives orbits, not a sky position. The band below is our own calculation (as on the status site): q = 200 AU, a = 350–500 AU, tilt 1–15° equally likely, any orbit direction, so the planet is within 15° of the ecliptic.

## Which SSP Deep fields are in the band

| Field | Ecliptic latitude | Chance Planet X2 is in it* |
|---|---|---|
| **DEEP2-3** (RA 352.3, Dec 0.0) | +3.1° | 0.09% |
| **COSMOS** incl. UltraDeep (RA 150.1, Dec +2.2) | −9.4° | 0.05% |
| XMM-LSS incl. UD-SXDS (over our DES X1–X3) | −17.9° | 0 (outside the band) |
| ELAIS-N1 | +72.2° | 0 |

\* About 6.8 deg² each. Density from the band model: 0.019% per deg² on the ecliptic.

**So SSP Deep has about a 0.14% chance of containing Planet X2.** The SSP Deep field over our DES X candidates (XMM-LSS) is outside the band. The search below is worth doing for distant objects in general, with Planet X2 a long shot.

## What Planet X2 would look like

- **Brightness:** 2 Earth masses, 1.2–1.8 Earth radii, albedo 0.1–0.5: V ≈ 17.6–20.2 at 200 AU, 20.6–23.2 at 400 AU, 23.6–26.2 at 800 AU. Most of its orbit (it spends most time near aphelion, 500–800 AU) is V ≈ 22–25.
- **Motion:** about 17″/day at 200 AU, 9″/day at 400 AU, 4″/day at 800 AU near opposition, mostly parallax.
- **Consequence:** at V ≤ 24.5 it is a ≥5σ source in a single SSP visit (5σ per visit: g 26.0, r 25.6, i 25.0, z 24.3). No stacking is needed for most of its orbit; stacking only matters at the far end (V 24.5–26).

## Two searches, cheapest first

### A. Bright mode (Planet X2 at V ≤ 24.5): per-visit catalogues

The archive stores per-CCD source catalogues next to the images (`output/SRC-<visit>-<ccd>.fits`, about 0.8 MB against 55 MB for the image, about 70× smaller).

1. For each visit, keep sources ≥ 5σ that have no counterpart in the PDR3 coadd catalogue within 1″ (transients and movers), dropping flagged ones (edge, saturated, cosmic-ray, bad pixels).
2. Link these across nights with our `track()` model (distance 180–2000 AU, linear motion), requiring the same object in at least 3 nights over at least 2 seasons.
3. Fakes: inject Planet X2-like sources at the catalogue level for completeness, then confirm on the CORR images of any surviving linkage.

Data: about 80 MB per visit in catalogues; a few hundred to a few thousand visits per field (inventory query running). Feasible on this Mac, catalogues reduced to non-static detections as they arrive.

### B. Faint mode (all distant objects, V 24.5–27): shift-and-stack on images

The method of the frozen X-candidate test, extended to a blind search:

1. Per CCD: subtract the flux-scaled, PSF-matched PDR3 coadd, build matched-filter ψ/φ maps (`ssp_test.prepare_frame`).
2. Per tile and night: sum into nightly maps on the v17 grid, so `linker` can run on them.
3. Search 180–2000 AU over all nights and seasons, as v17 does on DECam.

Data: about 4 GB per deg² per visit, so roughly 2–5 TB per field. At 2 MB/s that is 2–4 weeks per field, and this Mac holds 28 GB. It needs a cloud worker with large scratch disk pulling directly from the archive, keeping only maps and results. The HSC password would have to be stored there by you, not by Claude.

Code still needed: an HSC nightly-map builder (the DECam pipeline hard-codes 0.263″ pixels), and an HSC fake injector with `orbit_mode="gravity"` and `color_mode="kbo"` (and fixing the too-blue g band in `orbits.band_mean_mag`).

## Original proposed steps (historical)

1. **Finish the frozen X-candidate test.** It also shows whether the HSC difference pipeline recovers injected objects at the expected S/N on real data.
2. **Inventory** (original query in `data/planet_x2/hsc/ssp/x2band_dud_visits.sql`): visits, nights, seasons and bands per field; pick a pilot tile in UD-COSMOS with the most nights.
3. **Tune** mode A on the pilot tile with ≥600 injected objects (gravity orbits, KBO colours). Fix the cutoffs at a matched false-alarm rate.
4. **Validate** on a fresh DEEP2-3 tile with criteria written down first.
5. **Run** mode A on all of COSMOS and DEEP2-3 (needs a yes). Any linkage is checked on its CORR images and against unused nights, like the X-candidate test.
6. Mode B only if mode A works and you want the faint end: tune, validate, evaluate on HSC tiles first, as for any new detector version.

## Better odds for Planet X2

Inside the band, SSP Wide covers far more sky than Deep: hundreds of deg² of the spring and fall equatorial fields (to be measured from the frame table). Wide has only about 4–6 visits per band per field, but at V ≤ 24.5 Planet X2 is visible in each one, so mode A works there too and could reach a several-percent chance rather than 0.14%. Earlier SSP moving-object work (Chen et al. 2018) linked detections within one night, where a 0.2–0.7″/hr object hardly moves; a slow-mover search across nights has not been done on SSP as far as we found ([surveys.md](surveys.md)).

## Bright-mode search: build log (night of 15–16 December 2026)

You asked for mode A on Deep and on Wide, run through the night. What happened:

- **Code:** [scripts/planet_x2/ssp_bright.py](../scripts/planet_x2/ssp_bright.py) (`plan`, `fetch`, `search`, `selftest`, `pilot`).
  - It fetches only the source table of each SRC file with HTTP range requests (about 2 MB of the 7 MB file) and keeps S/N ≥ 5 sources, each CCD's footprint and its depth.
  - Search steps: a static veto (any source again within 1″ on a night ≥ 20 days away), same-night tracklets (≥ 2 visits, ≤ 1.3″/hr), linking on ≥ 3 nights in ≥ 3 epochs (nights within 7 days are one epoch) after the barycentric transform on a 1/d grid (180–2000 AU), then a refit of distance and linear motion with a χ² test.
  - Every run repeats the linking with the observer mirrored through the barycentre (a control that real bodies cannot pass) and with injected bodies on gravity orbits with KBO colours.
- **Self-test (synthetic sky, 200 bodies, 6 nights in 5 epochs):** 31 of 33 findable bodies found, the 2 misses at 193 and 221 AU; 0 mixed links passing; 0 mirror links passing.
  - Two bugs were found and fixed on the way: the distance refit stopped early (rms 0.9″ instead of 0.04″), and 3-night links that used two nights a day apart joined different bodies. Hence the epoch rule.
  - Distant bodies orbit the barycentre, not the Sun; using the Sun added up to 0.05″ at 250 AU.
- **Archive problems tonight:**
  - **Catalogue queries:** every database job sat in "waiting" for over an hour (the frame inventory and the X-test veto lists). An earlier full-table query of mine on `pdr3_wide.summary` (a box rather than an indexed cone) may still be running on the server; stopping the client does not seem to cancel it.
  - **Files:** each file request has 6–40 s of server latency before data flows, so one CCD's table takes about 10–30 s. At one stream that is 3–8 visits an hour.
- **Pilot (tuning set):** 1,149 CCDs of 27 visits around the X regions (ecliptic latitude −18°, outside Planet X2's band, so tuning there does not touch the search area).
  - Sources within 60″ of the four X detections' predicted positions are dropped at download, so the frozen X test stays blind.
- **Fixes to the downloader:** the archive ignores HTTP Range headers. The downloader now reads each file's header, works out where the source table ends, and drops the connection there: about 1.9 MB per Deep CCD instead of 10.7 MB, and identical to the full file. One CCD still takes 10–20 s, almost all of it server delay.
- **Depth rule:** the UltraDeep night in the pilot had 27,000 sources that the shallower nights cannot see. A source is now kept only if at least two other epochs covered its position with a 5σ limit at least 0.5 mag fainter than it; such sources can be neither checked as static nor linked. This cut the pilot from 6,900 tracklets to 349, and 1,700 with 600 injected bodies.
- **Blind tuning on the pilot** (real links withheld; `data/planet_x2/hsc/ssp/bright/results/pilot_north_*_blind.json`):
  - **Injected bodies:** found 228 of 260 findable, and 234 of 271 with a second seed, so 86–88%. Most misses are 3-epoch links over 5 years that fail χ²/dof ≤ 1.5 only narrowly.
  - **Mirrored control:** 0 of 13,323 and 0 of 13,901 links pass; the lowest control χ²/dof is 2.3.
  - **Astrometry:** real per-detection scatter is 0.010″.
  - The cut stays at 1.5, the value set on the synthetic sky before any real data.
- **Frozen:** `data/planet_x2/hsc/ssp/bright/freeze.json` holds the settings, the code checksum and the procedure. It was written before any in-band cell was searched.
- **Inventory:** 1.95 million broad-band CCD frames in 19,611 visits within 15.5° of the ecliptic, in 1,205 one-degree cells with ≥ 3 nights in ≥ 3 epochs.
  - About 1,000 deg² is seen in ≥ 3 epochs. By our band model, that is about a 9% chance of holding Planet X2.
  - The query had to be split by RA: one large query came back cut off at 84,000 rows.
- **What one connection can reach:**

| Download time | Cells, best first | Planet X2 chance covered |
|---|---|---|
| 4 h | 3 | 0.04% |
| 1 day | 17 | 0.16% |
| 1 week | 103 | 0.74% |
| 1 month | 222 | 1.9% |

  The time goes on server delay per file, not on bandwidth, so parallel connections would scale almost linearly. **Running several at once needs your decision**: you chose one stream on 15 December.
- **Running now:**
  - `fetch --cells 40 --dir cells` downloads cells in order, starting with `-3_190` (RA 190.7°, Dec −2.5°, 1.9° from the ecliptic).
  - `run_cells.sh` searches each cell as soon as it is complete, with 600 injected bodies and the mirrored control → `data/planet_x2/hsc/ssp/bright/search_cells.log`.
- **First in-band cell, `-3_190`:** 0 candidates and 0 mirrored-control passes. However, only 2 of its 600 simulated objects could be found (both were). The search needs two visits of the same spot on one night, in each of three epochs. In SSP Wide that happens on only 0.25% of this cell, because the dithers rarely overlap the same spot twice in a night.
- **The real reach is smaller:** across the whole band, only about **660 deg²** is seen in ≥ 3 epochs with two visits on a night: 636 deg² in Wide and 28 deg² in Deep/UltraDeep. By our band model that is about a **5.9%** chance of holding Planet X2, not the 9% quoted above. The cells are now downloaded in that order (`plan_pairs.json`; the change is recorded in `freeze.json`):

| Download time, one connection | Cells | Planet X2 chance covered |
|---|---|---|
| 1 day | 5 | 0.06% |
| 1 week | 21 | 0.27% |
| 1 month | 76 | 1.0% |

  Pair coverage was estimated from CCD centres (each CCD approximated as a 0.096° × 0.195° box), so these figures are approximate.
- **Four connections (16 December, on your yes):** `fetch --part i --parts 4` takes every 4th cell of `plan_pairs.json`. Measured over about 10 minutes, each connection took 9.7–13.4 s per CCD, against 13.7 s for the single connection overnight, so the archive does not slow down. Three streams with complete visits gave about 970 CCDs/h together, against 263 CCDs/h before: about **3.7×**. The fourth stream was still on its first large visit and is not counted. At this rate (with 1.3 CCDs fetched per planned CCD for the cell margins), one week covers about 1.1% of the Planet X2 chance, one month about 3.5%, and all 1,205 cells about 5.9% in roughly 106 days.

### Sanity check with known Kuiper-belt objects, 16 December 2026

I asked IMCCE SkyBoT for known outer Solar System objects within 0.75° of the two searched cells (`-3_190` and `-2_358`), on each observing night, as seen from Mauna Kea (code 568). The positions were then carried to each exposure's time with SkyBoT's motion rates. Scripts: `skybot_q.py` and `known_match.py` in the session scratchpad.

- **Matching:** five known objects with well-measured orbits fall on our downloaded CCDs: 2013 RE124, 2012 DZ98, 2003 FC128, 2003 FK127 and 2000 QE226.
  - All 11 of their exposures have a catalogue source 0.10–0.24″ from the predicted position, at the expected magnitudes (V 22.9–23.2, S/N 10–74).
  - So the time stamps, positions and catalogues are consistent with known orbits.
  - Two objects with very uncertain orbits (52″ and 347″) matched only loosely, at 3–4″, which may be chance.
  - 2026 EC137 had no catalogue match. SkyBoT gives it no position uncertainty, and it is probably a short-arc 2026 discovery.
- **Filters:** 10 of the 11 detections survive the static veto and the depth rule. The one lost (2000 QE226, one y-band exposure) lies within 1″ of a source that is seen on other nights, so it was lost to blending, as allowed for in the simulated objects.
- **Linker:** none of these objects could test the linker. Each was seen in at most 2 epochs (nights ≥ 7 days apart), so none meets the search's 3-epoch rule at any distance. The ones at 30–45 AU also move faster than the tracklet cut of 1.3″/hr.

So the catalogue end of the pipeline is checked on real objects, and the linking end only on simulated ones.

### How realistic are the injected objects? (interim, 16 December 2026)

Compared with real known objects (the Horizons stand-ins, 47 frames so far) and with real sources in the downloaded cells:

| Property | Injected objects | Real objects / real catalogue |
|---|---|---|
| Detected when ≥ 1 mag above the frame's 5σ limit | about 93.5% (3% random loss + 3.4% of the sky within 1.5″ of a source) | 31 of 35 (89%) |
| Dropped by catalogue flags | never flagged; the 3% random loss stands in | 0 of 37 real detections flagged (real faint sources in general are 15–34% flagged at S/N 5–8, mostly artefacts) |
| Position error | 0.6 × seeing / (S/N): median 0.017″ at the stand-ins' S/N; fits add 0.05″ in quadrature | 0.047″ median (90%: 0.081″) from Horizons, including ephemeris error |
| Colours, relative to r (from MPC H, rough to about ±0.3 mag) | g − r ≈ 0.7, r − i ≈ 0.3, i − z ≈ 0.1, z − y = 0.05 | g − r ≈ 0.6, r − i ≈ 0.5, r − z ≈ 0.6, z − y ≈ 0.1 (3–19 frames per band) |

Not modelled:
- **The limit as a fuzzy edge:** injected objects are kept whenever measured S/N ≥ 5, a sharp cutoff. Real objects within 1 mag of the limit were found in 6 of 12 frames, but 12 frames are too few to measure the slope.
- **Brightness changes:** rotation light curves are not included.
- **Orbits:** isotropic orbit directions, not a planet-like near-ecliptic orbit.

The full stand-in test (link χ² of real objects, with the distance floor lowered) follows when their catalogues finish downloading.

### Other public data in the band (16 December 2026)

`scripts/planet_x2/band_map.py` → `data/planet_x2/band_coverage/band_map.png` and `band_coverage.json`.
- **Exact coverage:** HSC and DECam, from exposure records. DECam uses 859,251 NOIRLab archive records for 2012–2023 plus `data/common/decam_recent` for 2024–2025, public ones only. The test is the same as HSC bright mode: ≥ 3 epochs, each with two exposures on one night. Each DECam exposure is counted as a 3 deg² disc, ignoring chip gaps.
- **Approximate outlines:** KiDS, Stripe 82, Pan-STARRS1/ZTF and Rubin. OSSOS blocks are from Bannister et al. 2018, Table 1.
- **"Bright enough":** the share of Planet X2's time when its V is brighter than one exposure's limit. This uses our size and albedo model: V is 21.1–23.5 half the time, median 22.6, and fainter than 24.5 only 5% of the time.

| Data | Chance it is there | Depth per exposure | Bright enough | Both |
|---|---|---|---|---|
| HSC-SSP, bright mode | 5.9% | 25.3 | 99% | 5.9% |
| **DECam public, same rule** | **72%** | 23.1 (median listed) | 64% | **46%** |
| CFHT OSSOS | 2.4% | 24.1–25.2 | 96% | 2.3% |
| KiDS | 6.0% | 24.9 | 98% | (too few epochs) |
| Pan-STARRS1 (Planet Nine search limit) | 98% | 21.5 | 30% | 29% |
| ZTF | 98% | 20.5 | 19% | 19% |
| Rubin LSST (not public) | 94% | 24.5 | 95% | 89% |

**What this means:** the public DECam archive covers far more of Planet X2's chance than HSC-SSP does. That holds even per exposure, before any stacking.

**Caveats:**
- **DECam depth:** the 23.1 is the archive's listed depth, whose definition I have not checked.
- **Same-night pairs:** these include exposures in different filters minutes apart.
- **Pan-STARRS1 and ZTF:** their rows are upper bounds on what those searches excluded. They looked for Planet Nine's distances and motions, at 50% completeness at their limits, not for Planet X2.

### Published searches that could exclude part of Planet X2's sky (16 December 2026)

**No published search targets Planet X2.**
- The paper (arXiv:2611.39197) gives no sky exclusion. It cites Lykawka & Mukai 2008 and Lykawka & Ito 2023 for an Earth-class body "may remain undetected beyond ~100 au".
- **Planet Nine searches:** each excludes only the bright, near part of Planet X2's orbit, and only where the search's distance and rate cuts include 200–500 AU. Those cuts are not yet checked for any of them.

| Study | Sky | Limit | What it could exclude for Planet X2 |
|---|---|---|---|
| Pan-STARRS1 (Brown, Holman & Batygin 2024, arXiv:2401.17977) | Dec > −30° | V ≈ 21.5 | with ZTF and DES, 78% of Planet Nine's space. For Planet X2 at most ~29% (in footprint × V < 21.5) |
| ZTF (Brown & Batygin 2022, arXiv:2110.13117) | northern sky | V ≈ 20.5 | 56% of Planet Nine's space. For Planet X2 at most ~19%, mostly inside Pan-STARRS1's |
| DES (Belyakov, Bernardinelli & Brown 2022, arXiv:2203.07642) | DES footprint, mostly off the ecliptic | r ≈ 23.8 | 87% recovery inside the footprint. A small part of the band |
| Palomar Distant Solar System Survey (Schwamb et al. 2010, arXiv:1007.2954) | ~12,000 deg² | R ≈ 21.3 | inside Pan-STARRS1's sky and shallower; adds little |
| Sheppard & Trujillo surveys (2016, arXiv:1608.08772; 2019, AJ 157, 139) | ~2,130 deg² | r ≳ 24 | deep, but no published efficiency for a planet |
| OSSOS (Bannister et al. 2018) | 164 deg² | 24.1–25.2 | deep enough. Its lowest rate is unchecked, so 400 AU may be too slow for it |
| WISE W1 (Meisner et al. 2017, 2018) | 3π sky | W1 < 16.7 | **nothing:** a 2 M⊕ rocky planet in reflected light is ~W1 21 |
| IRAS / AKARI (Sedgwick & Serjeant 2022; Phan et al. 2025; Chen et al. 2025) | all sky | far-infrared | **nothing:** built for Neptune-mass planets at ≥ 700 AU |
| TESS shift-stacking (Rice & Laughlin 2020) | two sectors in the galactic plane | — | no published limit |
| INPOP19a ephemeris (Fienga et al. 2020, A&A 640, A6) | near the ecliptic (25° per Gomes et al. 2023) | 5 M⊕ not within 500 AU, 10 M⊕ not within 650 AU | see note 1 |
| Gomes et al. 2023 (arXiv:2212.09594) | all sky | forecast | **nothing now:** a forecast with future data ("Earth mass detectable over 90% of the sky to 260 AU") |

**Note 1, the ephemeris limit:**
- **Scaling to Planet X2:** if the limit scales with the tidal strength M/d³, 2 M⊕ is excluded within ~370–380 AU. Planet X2 spends ~27–28% of its time that close; 18% within 300 AU, 12% within 250 AU.
- **Not verified:** the scaling is my extrapolation, and so is applying the limit to every direction in the band. The A&A and HAL pages refused automated reads, so I have not read the paper's sky maps. Its trial orbits follow Planet Nine's.
- **Model sensitivity:** Folkner et al. showed the 2016 Cassini version was sensitive to the dynamical model.

**Summary:**
- Every possible exclusion removes the same part of Planet X2's orbit: when it is near perihelion, close and bright. They overlap rather than add up.
- **Nothing excludes it at 400–700 AU.** There V is 23–25 and it moves 0.2–0.4″/hr, and no published search covers that at scale.
- **Rough total:** superseded by the checked cuts below: about 12–15% from the optical searches, and about 28% if the ephemeris limit holds.

#### Checked cuts (16 December 2026)

Read from the papers' arXiv full texts. Computed by `scripts/planet_x2/x2_exclusion.py` with our band and brightness model.

| Search | Distance | Motion | Detections | Depth (50%) | Sky actually searched |
|---|---|---|---|---|---|
| ZTF (Brown & Batygin 2022) | linking grid 1/r from 0 to 1/200 AU, so ≥ 200 AU | speed limits per 3°×3° brick taken from the Planet Nine population; numbers not given | 7 over ~3 years | V 20.57 | Dec > −30°; 95% of its population within ±12° of Planet Nine's orbit (i 16°, Ω 97°); fails at high ecliptic latitude |
| Pan-STARRS1 (Brown, Holman & Batygin 2024) | "a range" set by the Planet Nine population; no limits given | linking limited to motions and distances of that population | 9 on distinct nights over 5 years | V 21.0 median outside the plane (21.5 is the three-survey combination) | Dec > −30°, the swath with 99% of the population at each longitude; southern galactic plane almost unusable |
| OSSOS (Bannister et al. 2018) | stated limit ~300 AU from the 0.5″/hr floor | 0.5–15″/hr | triplets over ~2 h | 24.1–25.2 | 8 blocks, 164 deg² |

**What this excludes for Planet X2:**
- **The swath:** ZTF and Pan-STARRS1 searched only a swath along Planet Nine's predicted orbit. It holds 47–62% of Planet X2's sky chance (±12° to ±15°), not the 98% assumed above.
- **ZTF and Pan-STARRS1, optical:** together about **12% (±12° swath) to 15% (±15°)**, all of it when Planet X2 is within ~300 AU and brighter than V 21.
  - This is an **upper bound**. Their linking kept only Planet Nine-like motions, and a Planet X2 on a different orbital plane moves in a different direction, so it may have been dropped.
  - Neither paper gives efficiency against distance or rate.
- **OSSOS:** a planet inside 296 AU (17.5% of its time) in 2.4% of the chance, about **0.4%**.
- **With the ephemeris limit:** if 2 M⊕ is excluded within ~375 AU in every direction (unverified, see note 1), the total is about **28%**. The optical exclusions then add almost nothing, since a planet brighter than V 21 is nearly always inside 375 AU.
- **Both 56% and 78%** are shares of those papers' own synthetic Planet Nine populations, not of all possible planets.

### Expected DECam search depth, field by field (16 December 2026)

`scripts/planet_x2/decam_stack_depth.py` → `data/planet_x2/band_coverage/decam_stack_depth.{png,json}` and `decam_stack_depth_points.csv`. A field is a 3 deg² disc; 16,031 grid points cover the band.

**Depth model:**
- **Per exposure:** the 5σ depth is the archive's listed `depth` where present (30% of exposures). Otherwise it is the filter's median listed depth, scaled by 1.25 log₁₀(t/90 s): g 23.45, r 23.52, i 23.38, z 22.75, Y 22.34 at 90 s.
- **Conversion to V:** with the known-KBO colour offsets measured on HSC.
- **Night stack:** signal-to-noise adds in quadrature within each night.

**Calibration:** on the 8 Evaluation 3 tiles, `v17_tier1_v2`'s measured 50% depth (new fakes) equals the **median night's stack depth**, at 0.01 ± 0.25 mag.
- These tiles have 9–27 nights and 1–5 seasons.
- **Rejected predictors:** the stack of all exposures overpredicts by 1.2–2.0 mag, and the best season's stack by 1.2 ± 0.2 mag.
- **Five-season tiles:** they beat the rule by 0.24–0.44 mag, so cross-season linking adds a few tenths at most.
- **Extrapolation:** fields with mostly one or two exposures a night are outside the calibration.

| Fields | Area | Planet X2 chance there | Median depth (10–90%) | Median nights | Findable | New beyond earlier searches |
|---|---|---|---|---|---|---|
| ≥ 3 nights | 9,662 deg² | 89% | V 23.52 (23.29–23.84) | 18 | 67% | **57%** |
| ≥ 9 nights (calibrated range) | 8,874 deg² | 81% | V 23.51 | 18 | 61% | 52% |
| ≥ 3 epochs with same-night pairs | 7,662 deg² | 72% | V 23.54 (23.32–23.85) | 19 | 55% | 47% |

- **Findable:** Planet X2 is in the field and brighter than the field's depth.
- **New beyond earlier searches:** the same, minus V < 21.0 inside the Pan-STARRS1/ZTF Planet Nine swath (`scripts/planet_x2/x2_exclusion.py`).

**Results:**
- **Depth spread:** depth is uniform. Usable fields hold 31% of the chance at V 23.0–23.5 and 38% at 23.5–24.0; only 2% lies deeper than 24.
- **Single exposures:** most archive nights are one or two exposures of 60–90 s, so a field's depth is about one exposure's depth in V.
- **Correction:** the earlier guess of "stacked to ~24" was too deep by about 0.5 mag. The covered area is larger than assumed (89% of the chance with ≥ 3 nights), so the totals barely change.

### Next DECam fields to search for Planet X2 (16 December 2026)

`scripts/planet_x2/next_fields.py` → `data/planet_x2/band_coverage/next_fields.{csv,json,png}`. It uses public exposure records only and reads no images. The band is our model, not the paper's.

**The set:** 82 fields of 3 deg², listed in `next_fields.csv` with the best Planet X2 chance per GB first.
- **Chance:** together they hold **3.1%** of the chance that Planet X2 is there, findable and missed by earlier searches.
- **Data:** about **4.5 TB** inside the fields. With the 0.3° margin a search needs for motion, it is about 9.3 TB, more than Drive holds ([fetching with Colab](data.md#new-fields-straight-to-drive-with-colab)).
- **Names:** ecliptic longitude and latitude, so `f246+01` is λ 246°, β +1°.

**First 10:** 0.37% of the chance in 231 GB.

| # | Field | RA, Dec | β | b | Depth V (without VR) | Nights (seasons) | Exposures a night | GB | Main programmes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | f246+01 | 244.86, −20.23 | +1.2 | +20.9 | 24.49 (23.15) | 13 (3) | 3 | 19 | 2013B-0536, 2020B-0907, DELVE |
| 2 | f217−01 | 213.77, −14.98 | −1.4 | +43.3 | 24.40 (23.39) | 24 (6) | 2 | 30 | 2013B-0536, 2024A-155979, 2019A-0272 |
| 3 | f246−01 | 244.21, −22.26 | −0.9 | +20.0 | 24.14 (22.77) | 12 (3) | 3 | 27 | 2013B-0536, 2020B-0907, 2018A-0059 |
| 4 | f183−01 | 182.52, −1.82 | −0.7 | +59.4 | 23.97 (23.90) | 25 (5) | 2 | 21 | DECaLS, 2021A-0148, 2016A-0189 |
| 5 | f345−01 | 347.07, −6.93 | −1.3 | −58.3 | 23.93 (23.93) | 19 (3) | 2 | 20 | 2019B-1010, DECaLS, 2025A-729671 |
| 6 | f157−02 | 158.32, +7.32 | −1.7 | +51.7 | 23.61 (23.61) | 28 (3) | 2 | 21 | DECaLS, 2017A-0298, 2021A-0275 |
| 7 | f199−02 | 197.21, −8.94 | −1.5 | +53.7 | 23.99 (23.69) | 17 (4) | 2 | 20 | 2013A-0724, 2013B-0536, DECaLS |
| 8 | f240−05 | 236.85, −24.76 | −4.7 | +23.0 | 24.51 (23.54) | 15 (3) | 4 | 19 | 2013B-0536, 2019A-0060, 2014A-0035 |
| 9 | f245−03 | 243.03, −23.67 | −2.5 | +19.8 | 24.25 (24.00) | 14 (4) | 3.5 | 29 | 2013B-0536, 2018A-0059, 2025A-593334 |
| 10 | f225+01 | 222.81, −15.20 | +1.2 | +38.7 | 24.30 (23.56) | 23 (4) | 2 | 25 | 2013B-0536, 2014A-0283, DELVE |

Depth, nights and exposures a night are medians over the field.

**How the fields were chosen:**
- **VR included:** the depth section above left out the wide VR filter.
  - VR adds 35,790 exposures in the band, mostly from the 40 s programme 2013B-0536 and from DEEP (2019A-0337).
  - VR's colour offset to V is assumed equal to r's. It has not been measured.
  - In the calibrated regime, VR raises the findable share from 13.1% to 18.5%.
- **Calibrated regime only:** ≥ 9 nights in seasons of ≥ 3 nights, with a median of ≥ 2 exposures a night. Seasons are split at gaps over 120 days.
  - The calibration tiles had 9–27 nights of 3–4 exposures.
  - This regime covers 2,362 deg² and holds 23% of Planet X2's chance. Of that, 18.5% is findable and 15.6% is new.
- **Depth:** the calibrated rule, the median night's stack, over those nights. The per-point code reproduces `decam_stack_depth_points.csv` exactly (`next_fields.py --check`).
- **Earlier searches removed:**
  - The Pan-STARRS1/ZTF swath, to V 21.0.
  - DES's own search, to V 23.76 (r 23.8) wherever DES has ≥ 7 nights. This removes 6.1% of the chance and touches one field.
- **Galactic plane left out:** |b| < 15°. The detector was tuned and calibrated only at |b| > 40°.
- **Order:** greedy on new chance per GB. Each field holds ≥ 60% of the best field's chance and overlaps earlier picks by ≤ 10%.
- **GB:** overlapping exposures in the usable seasons, weighted by overlap, at 62 CCDs × 5.5 MB (image and mask as stored here).

**What this means:**
- **Each field is a long shot:** 0.030–0.051% each. The chance per field differs by less than 2×, so data volume sets the order.
- **Whole calibrated sky:** outside the plane it holds 12.8% of the chance and needs about 29 TB.
- **The 57% above:** most of it lies in fields with one exposure a night, which is outside the calibration, as noted there. Requiring two or more exposures a night leaves 15.6%.

**Before any search:**
- **The detector is untested on these fields:** they mix programmes, filters and cadences unlike the DES SN fields; VR is a median 34% of each field's exposures. A claim needs the usual validation with ≥ 600 raw-image fakes per tile.
- **Denser stars:** 12 of the 82 fields lie at |b| 15–25°. That includes 4 of the first 10 (1, 3, 8 and 9), on the Scorpius side at l ≈ 350–360°.
- **Searches by the data's own teams:** 15 fields include DEEP images, which DEEP searched for TNOs. DEEP has not published its completeness for a slow object at 200–800 AU, so nothing is removed for it.
- **Approval:** downloads and a production run need approval ([rules](../AGENTS.md)).

### HSC bright-mode run stopped (16 December 2026, 11:45)

Paused at 11:40, then stopped on the user's request.

- **Searched:** 4 cells (−3_190, −2_358, −3_183, −2_359), with 0 real candidates.
- **Downloaded, not searched:**
  - −1_11, complete, 44 visits. Its search was killed partway, so it must run again from the start.
  - −1_10, 0_4 and 2_171, partly downloaded (24, 34 and 54 visits).
- **Files:** saves are atomic (`.part.npz` → `.npz`), and no partial files were left.
- **Resuming:** re-run the four `fetch --part i --parts 4` streams, which skip visits already saved, and `run_cells.sh`.
- **Stand-in test:** `known_test.py` was stopped before finishing its first object, so it has no result.

### DECam short stacking windows for Planet X2 (16 December 2026)

Run `.venv/bin/python -B scripts/planet_x2/x2_cadence.py`. Exploratory metadata forecast only.
The cached public inventory has 238,731 grizY and VR pointings in and around the band
(13 September 2012 to 30 December 2025). For 200,000 random X2 orbits (seed 1, the
band and brightness priors above), propagate from January 2019 with two-body motion
and Earth's position. Match each exposure midpoint within 0.98° of the pointing.
Count each orbit once per test. The distance at the reference date selects the window.

| Distance (AU) | Span | Prior mass | ≥7 exposures on ≥3 nights | Two such windows, starts >120 days apart |
|---|---:|---:|---:|---:|
| 200–300 | 4 days | 18.0% | 29.4% | 10.9% |
| 300–400 | 8 days | 13.4% | 35.8% | 15.5% |
| 400–500 | 16 days | 17.9% | 43.0% | 20.4% |
| 500–800 | 28 days | 50.7% | 47.6% | 25.5% |
| All | | 100% | 41.9% | 20.6% |

The last two columns are conditional on distance. Overall, 68.9% have at least
three nights in a window, 29.9% five and 9.1% seven. Seven exposures irrespective
of night count cover 53.2%.

For one ≥7-exposure, ≥3-night window, requiring a midpoint within 30° of opposition
leaves 34.0%. Requiring expected stack S/N ≥8 after an assumed 10% loss leaves 31.4%.
Excluding |b| <15° leaves 28.3%. Applying the approximate DES and PS1/ZTF cuts
above leaves 46,248/200,000 (23.1%). Requiring two such qualifying windows with
midpoints >120 days apart leaves 18,066/200,000 (9.0%). Both percentages use the
full prior as denominator. Separation alone does not establish an orbit.

These thresholds are planning choices. The stack assumes independent noise and
fixed colours with the exposure depths above. Chip gaps, masks, source confusion,
variable seeing, motion mismatch and the search false-alarm threshold need image
tests. The three-motion approximation has not been validated on these cadences.
The earlier 15.6% uses a different depth rule and overlaps this sample.

### Plan: first x2_shortstack run on a real field (draft, 16 December 2026)

Not started. Nothing has been fetched or restored for it. Steps 1–2 need no approval. Steps 3 and 5 do.

- **Field:** f217−01 (rank 2), not f246+01 (rank 1).
  - The Colab worker `px2fetch` is already putting f217−01 on Drive. At 23:00 its 2014, 2015, 2016, 2019 and 2021 chunks were there, and 2022–2025 were still to come.
  - f217−01 lies at b = +43°, inside the |b| > 40° range the detector was tuned on. f246+01 lies at b = +21°, with denser stars.
  - f246+01 would be a new fetch: about 48 GB kept on Drive and roughly 4× that streamed from the archive.
- **1. Pick the window from records only (done 16 December, no pixels read).**
  - Rules from `x2_cadence.py`: ≥ 7 exposures on ≥ 3 nights within the distance band's span, midpoint within 30° of opposition. Windows were ranked by stack depth from the inventory's `m5V`.
  - **Chosen window: 22 April – 3 May 2014.** It is the whole Drive chunk `s2014_1`: 186 VR exposures on 8 nights, 17.7 GB, already on Drive. Its midpoint is about 2° from opposition.
    - 22–26 April: 150 exposures of 40 s from 2013B-0536, 35 a night except 10 on the 26th.
    - 29 April, 30 April and 3 May: 36 exposures of 300 s from 2014A-0283, 12 a night.
    - Pointings are dithered across the field. 2.74 deg² of the 0.98° field has ≥ 20 exposures on ≥ 3 nights. A point gets about 25–35 exposures on 6–8 nights. The best point reaches 54.
  - **Stack depth in V, from the records:** 26.4 for 22 April – 3 May (11 days, used for 400–800 AU), 26.3 for 22–30 April (8 days, 300–400 AU) and 25.9 for 22–26 April (4 days, 200–300 AU). This treats VR like r for colour, which has not been measured.
  - **Earlier searches of these images:** 2013B-0536 is probably the Sheppard & Trujillo VR survey (not checked). It searched single exposures to r ≳ 24, so it covers only the bright end of X2.
  - **Runner-up:** no window had more nights. With DEEP (2019A-0337) included, no point inside the field got ≥ 7 DEEP exposures on ≥ 3 nights.
- **2. Generalise the prototype on retired E1 and synthetic data only.** Scan and map builder done on 16 December, exact against the saved E1 runs ([details](../scripts/x2_shortstack/README.md#general-field-code-for-f21701)). Driver written 17 December: `field_layout.py` (tiles from headers), `field_validate.py` (windows, fakes, shuffled-night controls, scoring). Its E1 smoke test recovered 62 of 150 fakes and 42 of 48 brighter than r 24, as the original E1 code did.
  - Turn `e1_inputs.py` and `full_tile.py` into a field-agnostic builder (window, CCDs, registration, same-band medians, matched filter, clip).
  - Lift the Metal kernel's 15 = 5 × 3 exposure layout, or run on the CPU by explicit choice.
  - Fix the clip, ±5 or ±3.5, now. ±3.5 gained 19 and lost 0 on E1, but that is development data.
- **3. Restore the window's CCDs to this Mac (approved and done 16 December: all 6,030 files, 16.4 GB).**
  - Set up the read-only `tnodrive_ro` rclone remote; Google will ask for consent in your browser.
  - Point `image_cache.py` at it and run `colab_fetch.py import`.
  - Restore only the chosen window's chunk, a few GB, pinned through the cache.
- **4. Freeze, then validate on f217−01.** Frozen 17 December as [f217_validation_1](../scripts/x2_shortstack/plans/f217_validation_1.json): tiles t−04−02 and t+03−01 drawn from the 99 with enough coverage; pass if ≥ 80% of fakes are recovered at 400–800 AU with r ≤ 24.5 and at 200–400 AU with r ≤ 24.0. **Passed** 85.5% and 85.3%; 50% completeness near r 25.1 ([results](validation.md#x2_shortstack-validation-1-f21701-t-04-02-and-t03-01-17-december-2026--passed)).
- **5. Evaluate on fresh fields (17 December). Failed.** f199−02 (April 2015 VR) and f183−01 (March 2016 i/z/VR), with limits scaled by record depth. f199−02 recovered 72.6% (P1) and 70.4% (P2) against 80% needed. f183−01 stopped on a tile with a single z exposure. Not eligible for production ([results](validation.md#x2_shortstack-evaluation-1-f19902-and-f18301-17-december-2026--failed)).
- **6. v2 built (17 December, exploratory on retired tiles).** It uses an other-nights template and takes depth from image headers. Next: freeze and validate on fresh f217−01 tiles (no download), then evaluate on fresh fields (needs a download approval) ([details](tuning.md#x2_shortstack-v2-on-retired-tiles-17-december-2026--exploratory)).
  - 4 seeds × 150 raw-image fakes with empirical stars, KBO colours, gravity and light time, drawn from the X2 band.
  - Night-shuffle and reversed-motion controls, cut at 5 false alarms per deg².
  - Freeze the pass criteria before the run. Report losses.
  - Peaks on the unplanted field are leads only.
- **5. Evaluate before any discovery claim (needs approval).** Use separate fresh fields, for example f183−01 and f199−02, which need fetching. Only an evaluated, passing version may run as production.
