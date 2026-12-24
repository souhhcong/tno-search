# Rubin alerts at 25–130 AU: the 183 patches never searched there

Written on 23 December 2026, before any run. Exploratory: this sky was used to develop the far search, but no link at
25–130 AU was ever formed in these patches. Every link is a lead. survey_3 is separate and unchanged, and its reserved
nights (from 18 December 2026) are not read.

## Method

- **Input:** the historical Fink export (`data/rubin/survey_link/input.parquet`). Same candidates as before: positive,
  unflagged, on one night only, not tied to a known object.
- **Sky:** the 183 patches with candidates that are not among the 72 of the known-TNO check of 17 December.
- **Linker:** exactly the settings that found the 41 AU object in COSMOS: 25–180 AU band, repeats of a night merged,
  0.14″ positions, four nights or more, every early night within 20 days and later nights within the linker's window.
- **Runner:** [`near_search.py`](../near_search.py). Metal only.

## Controls

- **Fakes:** 600 bound objects each at 40, 60 and 100 AU, r 22.5–24.5, at the real visits.
- **Slid nights:** 10 per patch. Each night keeps its date and moves by its own random 1–5′.

## How to read the result

- **Kept link:** four nights or more, fitted distance 25–130 AU, steady brightness (p ≥ 0.001).
- **The method works** if at least 90% of eligible fakes are recovered cleanly at each distance, with at most 2% mixed.
- **Chance:** kept links are compared with the slid skies, in the same patches and with the same number of nights.
- Kept links are compared with the MPC catalogue on this Mac ([`known_catalogue.py`](../known_catalogue.py)). One that
  matches nothing then needs a bound orbit, a check of its alert images, Skydex and the MPC's unlinked detections, and
  independent images before it is called a detection.
