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
derived from it. The two files in `data/` are such works: they may be copied and changed under the same licence.
SkyDex posts are under CC BY 4.0; each author is named in `ref` and each post linked in `url`.
Changes made: outlines converted to ICRS polygons, circles and pixels; efficiencies resampled in r at five distances.
Please cite the survey papers, not this map, when you use a survey's numbers.

## What to be careful with

- Magnitudes in other bands are moved to r with typical TNO colours (`app/curves.py`), good to about 0.2 mag.
- PDSSS uses the efficiency refitted to objects known today (0.30 a pointing); its paper gives 0.66.
- The shape of the LiDO curves is assumed; the paper gives their 40% limits.
- ZTF and Pan-STARRS1 count only for bodies beyond about 200 au.
- SkyDex surveys are unverified: depths come from the posts' own injected objects, and three Subaru fields and Roman are drawn as circles. They count only on request.
