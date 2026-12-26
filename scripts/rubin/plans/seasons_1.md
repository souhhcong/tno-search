# Rubin alerts linked across two seasons

Written on 23 December 2026, after the method was built on COSMOS and before any real link of another patch was looked
at. Exploratory: every link is a lead. survey_3 is separate and unchanged, and its reserved nights (from 18 December
2026) are not read.

## Method

- **Input:** the historical Fink export (`data/rubin/survey_link/input.parquet`), with the same candidates as `near_1`:
  positive, unflagged, on one night only, not tied to a known object.
- **Asteroids** are removed: a detection that lies on a steady line with two others of its night, at 10–200″ per hour.
- **Tracks:** three nights or more within 20 days, 25–180 AU, in either season (before or after August 2026).
- **Joining:** each track is followed into the other season. One bound orbit must fit the track and at least two nights
  there, with χ² probability of at least 0.001 and a distance of 25–130 AU. Each detection is used once.
- **Runner:** [`season_search.py`](../season_search.py), on the GPU ([`season_gpu.py`](../season_gpu.py)).

## Controls

- **Injected objects:** 500 bound ones each at 35, 45, 60 and 90 AU, r 22.5–24.5, at the real visits of both seasons.
- **Known objects:** real alerts of distant objects that Rubin itself recognised, put back among the candidates.
- **Slid nights:** 10 skies per patch. The tracks stay and each night of the other season moves by its own 1–5′.

## How to read the result

- **Strong link:** at least three nights in each season and steady brightness (p ≥ 0.001).
- **The method works** if at least 90% of the injected objects with three nights in each season are found, at every
  distance, and at least 80% of the known ones.
- **Chance:** strong links are compared with the slid skies of the same patches.
- Links with two nights in one season are only worth a look when many nights support the other season. SHCG001 is one
  (4+2), and COSMOS gives about one such link per slid sky.
- A strong link is compared with the MPC catalogue and Skydex, by one orbit through both. If nothing matches, it needs
  a check of its alert images and independent images before it is called a detection.
