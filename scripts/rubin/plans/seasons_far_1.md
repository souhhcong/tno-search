# Rubin alerts linked across two seasons at 130–2,000 AU

Written on 23 December 2026, before any joint link beyond 130 AU was looked at. Exploratory: every link is a lead. The
same alerts were searched at these distances within one season, without a find. survey_3 is separate and unchanged, and
its reserved nights (from 18 December 2026) are not read.

## Method

As [`seasons_1`](seasons_1.md), with these changes (`--band far`):

- **Tracks** come from both settings of the season linker, 25–180 AU and 180–2,000 AU.
- **Kept distance** of the joint orbit: 130–2,000 AU.
- **Injected objects:** 500 bound ones each at 140, 200, 400 and 1,000 AU, r 22.5–24.5, at the real visits.

There is no test on known objects, because Rubin's alerts hold none this far in both seasons.

## How to read the result

- **Strong link:** at least three nights in each season and steady brightness (p ≥ 0.001).
- **The method works** if at least 90% of the injected objects with three nights in each season are found, at every
  distance.
- **Chance:** real links are compared with 10 slid skies of the same patches, by number of nights.
- **Weaker links** are looked at only if their class (such as 4+2) appears less than once per slid sky over all patches.
- Whatever stands out is fitted with the full orbit, then compared with the MPC catalogue and Skydex. If nothing
  matches, it needs a check of its alert images and independent images before it is called a detection.
