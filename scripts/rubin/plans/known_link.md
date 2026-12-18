# Two-night DECam linking of known TNOs — protocol (frozen 18 December 2026)

Frozen before any candidate list, link or control was computed. **Exploratory**: these objects already guided the
orbit fix ([run 2](known_decam_2.md)). Code: [`known_link.py`](../known_link.py), outputs in
`data/rubin/known_decam/link/`. No downloads: only CCDs both `known_decam` runs fetched.

## Why two nights, and why not the COSMOS screen

Run 2 showed that one DECam night cannot pick a known TNO out of a region larger than about 3,000–10,000 arcsec².
The COSMOS screen combines ≥ 3 nights along a dense bank of orbits. Here no object has three visible nights on disk,
and run 2 regions (median 85,900 arcsec², up to 3.8 × 10⁷) are far too large for a dense path bank. This test links
candidates across two nights through orbit refits instead.

## Sample

Objects with search CCDs on disk for at least two nights (either run; search and template CCDs per night merged).
Orbits: run 2 (`rubin_backsearch.fit(scaled=True)` on the first three Rubin nights). Regions: the same 2,048 bound
draws and seeds as run 2, evaluated at each search exposure.

## Method (blind to truth)

1. **Candidates per night**: run 1/2's pixel screen unchanged (matched-filter S/N ≥ 5 peaks in the region, the
   other same-night exposure not below z 3 within 1″, no template z ≥ 3 within 1.3″). Peaks within 1″ across the
   night's exposures are merged, keeping the highest S/N.
2. **Anchor**: for every pair of nights, each candidate on the newer night is added to the Rubin detections (0.2″ per
   axis, site W84) and the orbit refitted with the prior scaled to the fitted distance. Kept if bound and the added
   χ² ≤ 11.83 (2 dof, 99.73%).
3. **Target**: on the older night, a candidate inside the anchored fit's linear 95% ellipse (0.2″ added) is added and
   the orbit refitted. A **link** is a pair that is bound with total added χ² ≤ 16.25 (4 dof, 99.73%).
4. **The object's answer** is its lowest-χ² link over all night pairs.
5. **Chance controls**: steps 3–4 repeated with the older night's candidates shifted by (+90″, 0), (−90″, 0),
   (0, +90″) and (0, −90″). Each shift gives one control trial per night pair.

## Scoring (Horizons, after linking)

A candidate is the object if it lies within max(1″, Horizons 3σ) of the Horizons position at its exposure.
Eligible objects are visible (truth S/N ≥ 5) on at least two nights.

**Criterion (exploratory):** the lowest-χ² link is correct on both nights for ≥ 80% of eligible objects.

Also reported: any correct link, false links per object, control links per trial, nights where the true object was
among the kept candidates, candidate counts and region areas.

## Hashes at freeze

```
933e461b4c44fe8dc0a9c72d4d2a2d3f89278de3d3472c39fbcbaf966449ae2e  scripts/rubin/known_link.py  (after one speed-only change made before linking: ellipses computed once per exposure)
05ef88f01243752b60048a960c4a892a88847b6e67076976d90b7b06ccddfcc2  scripts/rubin/known_decam.py
d78e93a8c5bd409452ab1bcc1f10b38d3f5659d95990c5c0889768c811d88f8c  scripts/rubin/rubin_backsearch.py
```
