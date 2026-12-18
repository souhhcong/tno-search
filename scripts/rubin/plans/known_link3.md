# Three-or-more-night DECam linking of known TNOs — protocol (frozen 18 December 2026)

Frozen after the night plan, and before any metadata, CCD or pixel of the extra nights was fetched. **Exploratory**:
these objects already guided the orbit fix and the screen. Code: [`known_link3.py`](../known_link3.py). Outputs:
`data/rubin/known_decam/link3/` (and `link3_soft/`). Approved transfer: 2 GB on top of the first 3 GB (total 5 GB).

## Objects and nights

The 22 known TNOs with at least three deep DECam nights in the run-2 plan. For each, up to two deep nights not already
on disk, those with the smallest run-2 predicted region first; per night the two deepest exposures and one template,
by known_decam's rules (`plan.json` below). CCDs: known_decam's coverage rule (≥ 0.5% of the bound draws). If the
projected total passes 4.9 GB, whole objects are dropped in a seeded order (seed 20261220). Linking uses every night
on disk for these objects: the earlier ones plus the extra ones.

## Method (blind to truth)

1. Candidates per night: known_link's screen. Primary: the original template veto. The softer veto
   ([protocol](known_link_soft.md)) failed its chance guard (0.53 control links per trial, limit 0.47), so it is
   reported only as secondary.
2. Two-night links as in known_link: anchor on a newer night (added χ² ≤ 11.83), partner inside the 95% ellipse on
   an older night (≤ 16.25 for both).
3. Extension: through the object's other nights in time order, the lowest-χ² candidate inside the current orbit's 95%
   ellipse is added if the refit stays bound with total added χ² ≤ the 99.73% point of χ² with 2n dof (n DECam points).
4. The object's answer is the track with the most nights, then the lowest added χ².
5. Chance controls: for each anchor night and each shift (±90″ in RA or Dec), every other night's candidates are
   shifted and steps 2–3 rerun.

## Scoring (Horizons, after linking)

A point is correct within max(1″, Horizons 3σ). Eligible: visible (truth S/N ≥ 5) on at least two nights.

**Criteria (exploratory), primary screen:**
1. The answer is correct on all its nights for ≥ 80% of eligible objects.
2. Chance: control tracks of three or more nights ≤ 0.05 per trial.

Also reported: among objects visible on ≥ 3 nights, answers correct with ≥ 3 nights; wrong tracks of ≥ 3 nights
per object; per-object changes against two-night linking; the same numbers for the soft screen.

## Hashes at freeze

```
b3eef397cc1b9445efa966fa4b30cef5d05945062ee76a8eef0f0b0ea6cb2c88  scripts/rubin/known_link3.py  (speed-only change before any link was scored: anchor refits and their ellipses cached across the controls; first freeze d268b7e7…)
47cbb2626d2b6e426953700d4caf1195efa423a7d6b26a43fccbe7d875cb20f1  scripts/rubin/known_link.py
05ef88f01243752b60048a960c4a892a88847b6e67076976d90b7b06ccddfcc2  scripts/rubin/known_decam.py
d78e93a8c5bd409452ab1bcc1f10b38d3f5659d95990c5c0889768c811d88f8c  scripts/rubin/rubin_backsearch.py
b2cf7c5bdaf02fe1e752dbd5cbef0582c9d72fd90605a3647f95e594d2bd563e  data/rubin/known_decam/link3/plan.json
```
