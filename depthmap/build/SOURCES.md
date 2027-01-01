# Where the survey data comes from

`data/surveys.json.gz` holds each survey's outline and efficiency curves, `data/surveys.npz` the same on the map grid.
Both are made by `build/build_surveys.py` from the sources below. Each survey's paper is in its `ref` and `url`.

| Surveys | Source of outlines and efficiencies |
|---|---|
| ossos, cfeps, hilat, ma, deep, dees, tjl01, mkct, abm02, pet06, gla01, fh08, hst, jwst, des, pdsss | [SurveyCharacterizations](https://github.com/ijiraq/SurveyCharacterizations) and the survey papers |
| lido, nh | tables in the papers |
| ztf, ps1 | limits fitted to the [Planet Nine reference population, version 3](https://data.caltech.edu/records/8fjad-x7y61) |
| ogle, lsq | outlines read off Figure 1 of Sheppard et al. 2011 and Figure 6 of Rabinowitz et al. 2012 |
| css, sss | outlines from the text of Brown et al. 2015, so only approximate |
| sd-* (unverified) | tables of eight [SkyDex](https://skydex.org) posts, commit 8981085c of [macrogrants/skydex](https://github.com/macrogrants/skydex), read by `build/skydex.py` |

## Licence

SurveyCharacterizations is published under the European Union Public Licence (EUPL) v1.2, which also covers works
derived from it. `data/surveys.json.gz` and `data/surveys.npz` are such works: they may be copied and changed under the
same licence, whose text is in [`data/LICENCE.txt`](../data/LICENCE.txt).
The Planet Nine reference population is CC0. The code is under the MIT licence of this repository.
SkyDex posts are under CC BY 4.0; each author is named in `ref` and each post linked in `url`.
Changes made: outlines converted to ICRS polygons, circles and pixels; efficiencies resampled in r at five distances.
Please cite the survey papers, not this map, when you use a survey's numbers.

## What to be careful with

- Magnitudes in other bands are moved to r with typical TNO colours (`app/curves.py`), good to about 0.2 mag.
- PDSSS uses the efficiency refitted to objects known today (0.30 a pointing); its paper gives 0.66.
- The shape of the LiDO curves is assumed; the paper gives their 40% limits.
- ZTF and Pan-STARRS1 count only for bodies beyond about 200 au.
- SkyDex surveys are unverified: depths come from the posts' own injected objects, and three Subaru fields and Roman are drawn as circles. They count only on request.

## Adding searches from SkyDex

`.venv/bin/python -B depthmap/build/find_skydex.py` downloads the text of all SkyDex posts and writes `build/skydex_review.md`: the posts about TNOs that name an area and are not on the map yet.

- A post is ready when it has the lines asked for on the Contribute page. Open it, check it, then run the script with `--add POST` and rebuild with `--refresh-fields` as below.
- For other posts, read the fields and depth by hand and add them to `build/fields.py`.
- `--skip POST "why"` hides a post from later lists.

Both choices are kept in `build/skydex_decisions.json`. Added posts are unverified and count only on request.

## Updating the additional fields

From the repository root, run `.venv/bin/python -B depthmap/build/build_surveys.py --refresh-fields` to regenerate the field entries and overlays from the bundled tables while retaining the original survey grids. The full build with a SOURCES directory also includes these entries. Neither command needs images of the sky.

The depth map shows the strongest available recovery at each magnitude in overlapping discovery fields. These measurements describe sensitivity to a moving source. They do not establish the probability of a secure orbit. Only the original multi-night DEEP entry affects the discovery probability for DEEP. SkyDex entries still require opt-in.

| Input | Source and interpretation |
|---|---|
| spacewatch.csv | [Larsen et al. 2007](https://doi.org/10.1086/511155), Tables 1 and 4, [VizieR data](https://doi.org/10.26093/cds/vizier.51331247). Rebuild with `.venv/bin/python -B depthmap/build/spacewatch.py FILE.tsv` using the [3,930 rows](https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/AJ/133/1247&-out.max=10000). Seven pairs have zero area. Use the wrapped midpoint and adjust the overlap dimensions to the reported common area. The 7,790.65 deg² sum includes repeats. The union is about 3,243 deg². Approximate Table 4 at bin centres, counting a place once. |
| discovery.csv | [Fraser et al.](https://arxiv.org/pdf/0802.2285#page=34) Tables 3–5, [Fraser & Kavelaars](https://arxiv.org/pdf/0810.2296#page=6) Eq. 1, [Fuentes et al.](https://arxiv.org/pdf/0809.4166#page=3) Eq. 1 and [Fraser, Brown & Schwamb](https://arxiv.org/pdf/1008.1058#page=21) Fig. 4. Rectangular camera approximations, native band, peak, half-peak magnitude and tanh width. Use all 35 Subaru Table 1 centres and the fitted 24.778. The prose says 34 fields but the table and Fig. 2 give 35. Exclude confirmation visits in the 2008 paper. |
| deep_nights.csv | [Napier et al., DEEP V](https://arxiv.org/pdf/2309.09478#page=4), Table 1 and Eq. 5, matched within 0.005° to the DECam footprints already used for B1. The slow-motion cut is near 150 au, so only 45 and 80 au are shown. |
| cneos.csv | [Socas-Navarro](https://arxiv.org/pdf/2504.05473v2#page=4), Fig. 1 boundaries and Table 4 limits. The plotted squares are in RA and Dec. Interpolate paired image source-count sensitivity using a logistic curve. |
| scl2241.csv | Nikhil Vinay Sharma, [SkyDex SCL-2241](https://skydex.org/thirteen-archival-cfht-megacam-kbos-scl2241-full-mosaic), combined 32-CCD completeness by distance in diagnostics.json. Use reported efficiencies directly, including mask losses. |
| GO 7700 | @lbillings-pixel, [SkyDex tile 2](https://skydex.org/jwst-7700-deep-tno-stack), completeness.json and edge_loss.json. Mean diagnostic positions by module approximate the two centres. Average the bright bins, multiply by 0.5775 for detector retention and use the existing F150W2 colour. The point API reports r50 as a lower bound when the grid ends. The two new SkyDex sources use the same CC BY 4.0 terms as the earlier posts. |
| xmm_lss.csv, xmm_lss_outline.csv | @lbillings-pixel, [SkyDex Roman XMM-LSS](https://skydex.org/roman-1400-xmm-lss-tnos). planted.csv at 30–150 au with three or more epochs covered, counted by the post's rule: 6 detections, 3 epochs, chi-square below 4.5, and 4 epochs or 8 detections. The outline is the hull of detections.csv, 9.67 deg² against 9.5 stated. The planting was in source lists, so it does not test detection in the images. |
| xmm_lss_edge.csv, xmm_lss_edge_planted.csv | @lbillings-pixel, [follow-up on the edge of the field](https://skydex.org/roman-1400-xmm-lss-tnos#followup-edge-of-field), 31 December 2026. Zone A of its zone.csv (0.69 deg²) as HEALPix nside 2048 ring pixels at least half inside it, without the part already in xmm_lss_outline.csv. Depth from its planted.csv at 30–150 au in steps of 0.5 mag; zero from AB 27.25 is assumed. Planted in the source lists. Zone B1 (0.19 deg², shallower F213 images) is left out. |
| COSMOS 2014 | David Jiménez Alba, [SkyDex](https://skydex.org/decam-subaru-hsc-extreme-tnos-farfarout-null), efficiency table in section 4.2 of REPORT.md and patch positions from inputs/pillar1_cosmos_v4.json, [release v1.0.0](https://github.com/Belzedar94/decam-subaru-hsc-extreme-tnos-farfarout-null). The 160–270 au tests fall between the map's distances and are not shown. |
| WBL 360 | Nikhil Vinay Sharma, SkyDex [first 8 chips](https://skydex.org/two-new-archival-cfht-megacam-tnos-wbl360-shift-and-stack) and [24 chips](https://skydex.org/cfht-wbl360c-faint-shift-and-stack-tno-and-24ccd-census). Field centre and completeness by distance from diagnostics.json. The chip layout reproduces the chip of every position in pixels.csv. |
| andromeda.csv | Vedant Badoni, [SkyDex Andromeda](https://skydex.org/andromeda-cfht-37-distant-candidates). Mean position of each field in images.csv, drawn 0.96° wide as in the post's own test. |
| roman_1400.csv | Gioele Cerati, [SkyDex Roman XMM-LSS stack](https://skydex.org/gct-roman-xmm-lss-tnos). Outline of the sky seen in all three F146 passes of 23–27 December 2026, from the [MAST](https://mast.stsci.edu/) image listing by `roman_fields.py`: 9.72 deg² with small gaps, against 8.14 searched. Depth as stated: 27.31 (50%), 26.87 (95% of the bright rate), 89% at best. All 130 objects of the post are inside. Its later 0.24 deg² at the edge is not counted. |
| roman_1054.csv | Gioele Cerati, [SkyDex Roman Galactic bulge](https://skydex.org/gct-roman-bulge-tnos). The 108 detector outlines of 29–30 September 2026, made the same way: 1.61 deg² against 1.6 stated. Only the 50% depth, F146 25.6, is from the post; the rest of the curve and the distances are assumed. All 29 objects of the post are inside. One night, so it sets a depth and does not count as found. |
| hits.csv | Field centres from [Förster et al. 2016](https://arxiv.org/abs/1609.03567), Table 7. Efficiency for g > 21 from [Whidden et al. 2019](https://arxiv.org/abs/1901.02492), Section 4.1. The slowest motion searched, 1 arcsec/h, is about 135 au at opposition, so only 45 and 80 au are shown. |
| Keck pencil beam (cb99 in discovery.csv) | [Chiang & Brown 1999](https://arxiv.org/abs/astro-ph/9905292), Eq. 1. A square of the 0.009 deg² searched for the faintest objects; the field's real shape is a rectangle. |
| roman_1020.csv | @pmcao, Anna Cao and Alex Cao, [SkyDex Roman](https://skydex.org/roman-eight-distant-mover-candidates). The seven fields of stares.csv that the post calls new. Centres dated September, 24 October and 29 November are moved by +0.073°, -0.092° and +0.085° in Dec, the offsets between stares.csv and the field centres of roman-1020-kbo-candidates on the same dates. Circles of 0.41° at 70% fill keep the 2.6 deg² of the post while covering any detector angle. The planting was in source lists. |
| searched.csv, hsc_ssp.csv, outlines.json | Written by `archive_fields.py` from the files in the next section. |
| JWST GO 7700 tiles 1 and 3 | @lbillings-pixel, [SkyDex](https://skydex.org/jwst-7700-tiles-t1-t3), "all" completeness bins in results.json. Bins brighter than 29 are averaged. |
| arrokoth.csv | [Buie et al., Table 7](https://content.cld.iop.org/journals/2632-3338/5/9/196/revision1/psjad676dt7_mrt.txt). Average each pair of KBO1- visits, excluding guide-star failures and bright moon. Use 78 approximate 0.045° squares. |
| coverage.npz | Regenerate with `.venv/bin/python -B depthmap/build/coverage.py FOLDER` and then refresh the fields. Requires Poppler, matplotlib, Pillow and scipy. The folder contains [orbit.pdf](https://arxiv.org/pdf/2611.14330v6), [ps1.pdf](https://arxiv.org/pdf/2506.02144v1) and [tess.pdf](https://arxiv.org/pdf/2611.18452v1). Only derived binary masks are stored. |

OrbitSift uses the main connected interior of the blue outline in Fig. 1 intersected with observed sky. It covers about 25,850 deg² of the reported 27,114 deg². The contour omits small patches. The Holman overlay estimates input exposure coverage from Fig. 1, with no claim of successful linking. TESS uses the ecliptic CCD polygons in Fig. 3a, including the pieces across longitude zero. These overlays and the HST search apply to the footprint view across all distances. No numeric depth or probability is inferred from them.

## Fields from journal tables and observing logs

`.venv/bin/python -B depthmap/build/archive_fields.py FOLDER` reads these files. None needs a login.

| File in FOLDER | Source | Check against the paper |
|---|---|---|
| sheppard2019.txt | [Sheppard et al. 2019](https://content.cld.iop.org/journals/1538-3881/157/4/139/revision1/ajab0895t1_mrt.txt), Table 1 | 1,019 of about 1,050 deg² |
| decam_nights.json | [NOIRLab archive](https://astroarchive.noirlab.edu/) raw DECam exposures on the nights of [Sheppard & Trujillo 2016](https://arxiv.org/abs/1608.08772), Table 1, keyed `night\|limit\|area` | 941 of 958 deg² on the nights used. The two shared nights of November 2012 are left out. |
| patrol.txt | [Sheppard et al. 2000](https://content.cld.iop.org/journals/1538-3881/120/5/2687/revision1/datafile3.txt) | 1,428 of 1,428 deg² |
| larsen2001.txt | [Larsen et al. 2001](https://content.cld.iop.org/journals/1538-3881/121/1/562/revision1/datafile1.txt) | The listed position is the start of a scan: MPC observations of five of the survey's objects lie 1.3–7.0° east of it. |
| ngvs.json | Squares in Fig. 1 of [Chen et al. 2013](https://arxiv.org/abs/1308.6041), and NGVS field centres from [CADC](https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/) | 76 filled squares for 76 deg² |
| HSC_YEAR.txt | [SMOKA observing logs](https://smoka.nao.ac.jp/status/obslog/HSC_2016.txt) | 75 fields of [Pike et al.](https://arxiv.org/abs/2001.10144); 13 of [FOSSIL I](https://arxiv.org/abs/2107.06685) and 16 of [FOSSIL II](https://arxiv.org/abs/2508.02162) |
| classy.csv | CADC, CFHT programmes 22BP34 to 25AP34 | |
| essence.tex | [Miknaitis et al. 2007](https://arxiv.org/abs/astro-ph/0701043), Table 1 | 32 fields |
| deep.tex | [Trujillo et al. 2024](https://arxiv.org/abs/2310.19864), observing summary | |
| newhorizons.tex | [Buie et al. 2024](https://arxiv.org/abs/2403.04927), Table 1 | |
| tess18.json, tess19.json, jwst.json | [MAST](https://mast.stsci.edu/) outlines of the TESS sectors and JWST programme 7700 | |
| highlat.csv | [SkyDex](https://skydex.org/high-latitude-nsc-decam-parallax-null), survey/fields.csv | 4,048 of 4,049 deg² |
| nscp9.csv | [Zenodo 25166951](https://zenodo.org/records/25166951), results/units.csv | 71 areas |

The Hyper Suprime-Cam regions keep only places with six exposures of 100 s or more in g, r or i during one dark run, because the efficiency in [Chen et al. 2018](https://arxiv.org/abs/1705.01722) is for six images. That is 131 deg² of sky. The paper's 221 deg² fits a minimum of two or three exposures.

An outline goes on the map without a depth when its source gives no measured share of objects found, or only a limit for single images.

## Objects that move

"Already found" is about the objects that are at a place today (1 January 2027). `motion.py` draws 64 orbits through every map
pixel at each distance, moves them back to the date of each search and looks up the chance of finding them there and then.

- **Orbits at 45 au** (now at 38 to 50 au): semi-major axes 39.3 to 48 au, eccentricities from a normal distribution of width 0.12,
  inclinations from two Rayleigh distributions, 40% of width 2.6° and 60% of width 14°.
- **Orbits farther out**: perihelia spread evenly from 33 au to the distance itself, many more small orbits than large ones, inclinations
  from a Rayleigh distribution of width 16°.
- These are simple stand-ins for the real populations. Nodes and perihelia are spread evenly, so resonances and any clustering are ignored.
- **Dates**: that of each field where the survey gives one, to 0.2 years. Surveys with only a range of years are spread over up to four
  dates in it. DES counts at the middle of its seasons, because it linked objects over all of them.
- Positions are as seen from the Sun. The Earth's motion shifts an object at 45 au by up to 1.3°, but surveys mostly look opposite the
  Sun, where the shift is smallest.
- An object that was found counts as found for good, even if it has been lost since.

Run `.venv/bin/python -B build/motion.py` in `depthmap/` after every change to the surveys. A test fails if the table is older than they are.
