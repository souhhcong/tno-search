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
| COSMOS 2014 | David Jiménez Alba, [SkyDex](https://skydex.org/decam-subaru-hsc-extreme-tnos-farfarout-null), efficiency table in section 4.2 of REPORT.md and patch positions from inputs/pillar1_cosmos_v4.json, [release v1.0.0](https://github.com/Belzedar94/decam-subaru-hsc-extreme-tnos-farfarout-null). The 160–270 au tests fall between the map's distances and are not shown. |
| WBL 360 | Nikhil Vinay Sharma, SkyDex [first 8 chips](https://skydex.org/two-new-archival-cfht-megacam-tnos-wbl360-shift-and-stack) and [24 chips](https://skydex.org/cfht-wbl360c-faint-shift-and-stack-tno-and-24ccd-census). Field centre and completeness by distance from diagnostics.json. The chip layout reproduces the chip of every position in pixels.csv. |
| andromeda.csv | Vedant Badoni, [SkyDex Andromeda](https://skydex.org/andromeda-cfht-37-distant-candidates). Mean position of each field in images.csv, drawn 0.96° wide as in the post's own test. |
| arrokoth.csv | [Buie et al., Table 7](https://content.cld.iop.org/journals/2632-3338/5/9/196/revision1/psjad676dt7_mrt.txt). Average each pair of KBO1- visits, excluding guide-star failures and bright moon. Use 78 approximate 0.045° squares. |
| coverage.npz | Regenerate with `.venv/bin/python -B depthmap/build/coverage.py FOLDER` and then refresh the fields. Requires Poppler, matplotlib, Pillow and scipy. The folder contains [orbit.pdf](https://arxiv.org/pdf/2611.14330v6), [ps1.pdf](https://arxiv.org/pdf/2506.02144v1) and [tess.pdf](https://arxiv.org/pdf/2611.18452v1). Only derived binary masks are stored. |

OrbitSift uses the main connected interior of the blue outline in Fig. 1 intersected with observed sky. It covers about 25,850 deg² of the reported 27,114 deg². The contour omits small patches. The Holman overlay estimates input exposure coverage from Fig. 1, with no claim of successful linking. TESS uses the ecliptic CCD polygons in Fig. 3a, including the pieces across longitude zero. These overlays and the HST search apply to the footprint view across all distances. No numeric depth or probability is inferred from them.
