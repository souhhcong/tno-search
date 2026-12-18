# Known TNOs from Rubin alerts into DECam pixels, run 2: prior scaled to the fitted distance (frozen 18 December 2026)

Frozen after run 2's selection (which uses no truth and no pixels) and before any run 2 truth, prediction score
or pixel was looked at. **Exploratory**: the same 97 objects guided this fix in run 1
([protocol](known_decam.md)), so this measures the fix, not an independent test. Code:
[`known_decam.py --run 2`](../known_decam.py), outputs in `data/rubin/known_decam/v2/`.

## The one change

`rubin_backsearch.fit(..., scaled=True)`: each of the four starts (200, 400, 800, 1600 AU) is refitted with the
velocity prior scaled to its own fitted distance until that distance changes by < 0.1%, then the lowest χ² is kept.
`rubin_orbit.py` is unchanged. Everything else is run 1's protocol: sample rule, exposure and template rules,
2,048 bound draws and their seeds, region definitions, pixel screen, match radius, criteria (prediction ≥ 90% of
exposures inside the bound region; recovery ≥ 80% of visible pixel-set objects).

Run 2 selection: 97 objects, 97 bound three-night fits, 77 with public 2024–25 exposures (2,198 exposures),
56 pixel-set objects over 89 nights (projected 2.12 GB if nothing were on disk).

## Transfers

Within the user's 18 December approval (Horizons positions for these objects and NOIRLab DECam CCDs, 3 GB in total,
shared with run 1, which used 2.49 GB). Missing Horizons epochs and archive metadata are fetched. CCD choice: run 1's
rule, whole objects in the same seeded order, counting bytes already transferred plus CCDs not yet on disk, up to
2.9 GB in total. CCDs already on disk are reused.

## Also reported (diagnostics, not scoring)

The rank of the true object among all kept candidates on each night, and comparisons with run 1 on the objects
both runs tested.

## Hashes at freeze

```
05ef88f01243752b60048a960c4a892a88847b6e67076976d90b7b06ccddfcc2  scripts/rubin/known_decam.py
d78e93a8c5bd409452ab1bcc1f10b38d3f5659d95990c5c0889768c811d88f8c  scripts/rubin/rubin_backsearch.py
b8f037e632e618e8c1903425c46bf9231fcad683e29224190a51b3805d66212e  scripts/common/rubin_orbit.py
d8f66addf2cc0c6e871cbbb3545cc5083cc2da6b150d25822c66c6461234f4b0  data/rubin/known_decam/v2/plan.json
```
