# Rubin recover_1: link loosely, keep only links that reappear (DRAFT, not frozen)

Drafted 18 December 2026. Nothing here is frozen, run or approved beyond the existing survey_3 export approval.
The development evidence is in [docs/rubin.md](../../../docs/rubin.md) ("Do the COSMOS leads reappear…" and
"Recovery of all links").

## Why

The current method relies on strict linking to reject chance links, then on DECam to confirm. DECam stops near
r 23.5, so most links could not be confirmed. The development data show a stronger filter, which also uses only
Rubin:

- **Recovery works when the data exist.** 77 known TNOs were cut to three alerts within 20 days, like a link.
  The forward check recovered every one that had alerts on two or more other nights (31 of 31). The other 46 had
  0–1 other alert nights in the whole export.
- **Chance links do not pass.** None of 76 bound development links passed, 61 positive and 15 negative.
  Neither did any of the four COSMOS leads.

So the plan is to keep the existing linker as a loose candidate generator and decide on recovery alone.

## Data and splits

- **Development:** the historical export to 17 December 2026. All of its sky is development since the user
  retired the survey_2 evaluation sky on 18 December. It can be used freely for tuning. It is never evidence.
- **Validation and evaluation:** the new monthly exports already approved for survey_3 (18 December 2026 to
  31 March 2027, 1 GB cap). Use survey_3's input lock: the earliest prefix of completed months with at least
  15 eligible known TNOs per side. Use survey_3's cell split (seed 2026121803, equal halves), so the two plans
  share one manifest and neither redraws the sky.
- **Links** are formed only from new-export alerts on one side of the split.
- **Recovery pool:** all positive alerts, historical and new, on any side, except the link's own nights.
  Recovery can therefore reach back into season 1, which more than doubles the arc. The pool is a fixed input,
  not a search target, so reading it does not spend the other side.

## Method

1. **Link:** the survey_3 merged-night linker as run in `retired_348.py`. Rates 34″/day, 0.14″, all anchored
   subsets within 20 days, per-band brightness rule at p ≥ 0.001. Keep three-night results (`min3`).
   Deduplicate across patches as in survey_3.
2. **Triage** (`retired_leads.py` rules): drop a link with an ssObjectId ≠ 0 alert within 10″ and 0.5 day of a
   member. Fit with `rubin_backsearch.fit(scaled=True)`. Keep bound fits.
3. **Recover** (`cosmos_forward.check`): predict into every pool visit whose cells hold the nominal position.
   The region is the hull of 2,048 bound draws, widened by 1″. An alert is consistent if adding it keeps the
   refit bound within χ² 11.83. Greedy joint refit with a per-step gate at 99.73% for 2n dof.
   **Pass: the joint refit holds alerts from two or more new nights.**
4. **Report a pass as a lead,** not a detection. Then run the AGENTS.md checks: crossmatch (MPC, SkyBoT, Fink),
   stamps (needs a new stamp-download yes), DECam archival if r ≤ 23.5, and later Rubin nights.

## Controls, run with every split

- **Chance, negatives:** negative-flux links through steps 1–3, searched against the positive pool.
- **Chance, shifted pool:** each positive link rerun with the pool's alert positions offset by (±0.2°, 0) and
  (0, ±0.2°). Four trials per link. A pass here is a chance pass.
- **Sensitivity, known TNOs:** every eligible known TNO on the side, cut to three alerts as in `known_threes`.
  Eligible means its own alerts fall on two or more other nights inside covering pool visits.
- **Sensitivity, injections:** 600 catalogue injections at 180, 250, 500 and 1000 AU, inserted in every
  covering visit, and in the pool as well as the linking table. The eligibility rule is the same as for known TNOs.

## Criteria (all must pass on validation, then on evaluation; integer counts, unrounded rates)

| Criterion | Requirement (provisional, to be set from development before freezing) |
|---|---|
| Known-TNO sensitivity | ≥ 90% of eligible known TNOs pass, with a nonempty denominator |
| Injection sensitivity | ≥ 80% of eligible injections pass at each distance |
| Chance, shifted pool | ≤ 0.01 passes per positive link (mean over the four shifts) |
| Chance, negatives | ≤ 1 passing negative link |
| Completion | every patch finishes every step; a crash fails the attempt, with no retries |

A lead counts only if it passes on a split whose criteria all pass. Validation runs once and evaluation once,
only after validation passes. Leads stay local.

## To do before freezing

1. **Seeding.** Decide between greedy and all-seeds joint refit once the running diagnostic finishes. If any
   chance link passes with all seeds, keep greedy.
2. **Shifted-pool chance rate on development:** all 76 bound links, four shifts.
3. **Injection recovery on development:** shows whether 500–1000 AU three-night arcs still pass. Their arcs
   are much shorter, so the bound-draw regions may be too wide. If they fail, the plan only covers ~150–300 AU,
   and says so.
4. **A runner** (`recover_1.py`) that reuses survey_3's lock, split and linker and calls `cosmos_forward.check`.
   Freeze it with hashes like survey_3.
5. **User choices:** run alongside survey_3 on the same data, or instead of it. Both are frozen before the data
   arrive, but two methods on one dataset are two attempts, and both get reported.

## Expectations

- **Sky:** recovery needs revisits. In the historical export only about 100 deg² outside the old development
  fields had 15 or more alert nights, mostly the deep-drilling fields. Wide fields give a known TNO 3–4 alert
  nights a year, so most wide-field links cannot pass or fail. They will be reported as untestable.
- **Depth:** about r 24.
- **Overlap with Rubin's own pipeline:** Rubin's solar-system processing links many of these objects itself.
  They then carry an ssObjectId and are excluded. The likely yield is zero to a few leads. A zero result with
  passing controls is still a useful measured limit.
