# Rubin alerts at 130–180 AU: exploratory search

Written on 23 December 2026, before any run. Exploratory: all of this sky has been used for development, so nothing
here can validate a method or confirm an object. Every link is a lead. survey_3 is separate and unchanged.

## Method

- **Input:** the historical Fink export (`data/rubin/survey_link/input.parquet`), all three old splits together.
  Same candidates as before: positive, unflagged, on one night only, not tied to a known object.
- **Linker:** the frozen survey_3 linker, unmodified. Lengths are multiplied by s = 180/130 and times by s^1.5.
  By Kepler's third law a bound object at 130 AU then looks exactly like one at 180 AU, so the 180–2,000 AU search
  covers 130–1,444 AU. Fitted distances are divided by s again.
- **Settings:** as survey_3. Repeats of a night merged at 34″/day (an object at 130 AU moves at most 31″/day),
  0.14″ positions, every early night within 20 days, up to six later nights within 150 days, per-band brightness
  rule with p ≥ 0.001.
- **Runner:** [`inner_search.py`](../inner_search.py). Metal only.

## Controls

- **Fakes:** 600 bound objects each at 130, 150 and 180 AU, r 22.5–24.5, TNO colours, at the real visits.
- **Shuffled nights:** 20 per patch.
- **Negative detections:** the same search on sign-flipped alerts.

- **Slid nights (added after the first results):** 10 per patch. Each night keeps its date and slides by its own random
  1–5′. Shuffles undercount chance links in deep fields ([why](../../../docs/rubin.md#search-at-130180-au-23-december-2026)).

## How to read the result

Links with a fitted distance under 200 AU count as the inner band. Farther ones were already searched.

- **Four nights within 20 days is the result.** The method works if at least 90% of eligible fakes are recovered
  cleanly at each distance, with at most 2% mixed links, and shuffles and negatives each keep at most
  0.5 links per 1,000 deg². These are survey_3's limits.
- **Three nights is diagnostic.** Earlier searches gave hundreds of chance links there. They are only compared with
  the shuffles and negatives.
- Each surviving four-night link is checked for a nearby known object, a bound orbit on its own position errors, and
  steady brightness across bands. Archival DECam images come after that, and need approval if they must be downloaded.
