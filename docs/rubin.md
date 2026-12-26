# Rubin alerts: linking distant objects and confirming them in DECam

A feasibility study, still open: can Rubin's public alerts find distant objects that DECam images then confirm? Moved here from `data.md` on 16 December 2026, unchanged. Code: `scripts/rubin_*.py`, `scripts/bench/rubin_*.py`, `fink_fields.py`, `decam_recent.py` (see [scripts/README.md](../scripts/README.md)).

## Precovery of 2026 EB130, 24 December 2026

**Found, on nine nights from May 2013 to May 2025 (last bullets below). The 2013, 2016 and 2021 nights were predicted before their images were downloaded.** Not submitted anywhere. The first searches, on fewer images, had not found it. 2026 EB130 is a public Rubin object at about 41 AU with 28 positions,
all from 12–25 March 2026. Code, rule and results are local in `data/rubin/eb130/`.

- **Records:** our alert export has nothing in this part of the sky. None of the MPC's unlinked detections was tied to it.
- **VST images:** 15 public r exposures of 300 s from 10 May, 4 June and 2 July 2024 each cover 49–75% of the possible places. A place on one night
  fixes the others to about 1″ × 0.2″. The best link scores 6.3 against a limit of 17.7, and 326 of 1,000 shifted searches do as well.
- **What it could see:** the search finds 46% of planted objects at r 23.4, 19% at 23.7 and 1% at 24.0, over the whole strip. Rubin measured i 23.4, so
  r is probably near 23.7. Objects were planted in the nightly maps, not in the raw images.
- **The rule changed four times before the test**, each time after seeing only depths, planted objects and shifted controls. All versions are kept.
- **With DECam added: still not found.** Seven CCDs of three 40 s r exposures from 20 May 2025 (36 MB) reach r 23.5 and leave 90% of the strip on
  clean sky. The joint search finds 56% of planted objects at r 23.4, 36% at 23.7 and 9% at 24.0. The best real link scores 10.8 against a limit of
  45.7 for seeds of its night, and 251 of 1,000 shifted searches do as well. Its joint rule changed once, after a design run and before the test.
- **Not used:** shallower DECam exposures of 2023 and January 2024, and the VST g exposures of the same nights. The archive query for 2014, 2017 and 2019 failed.
- **No other telescope helps** (archive listings, 24 December 2026). Subaru HSC has 236 public exposures near the path since 2015 and CFHT MegaCam 317 since late 2018;
  none covers more than 6% of the strip. ESO's smaller cameras, Hubble and Webb miss it (8,656 exposures). Gemini's archive refused the query.
- **GPU search of all eight images, January 2023 to May 2025: no lead** (24 December 2026). 30 more DECam detectors (182 MB: two 90 s i exposures of 5 January 2023, one z of 22 December 2023, one r of 8 January 2024)
  joined the VST and May 2025 maps. `gpu_search.py` (local, Metal) adds the light along each of 94 million bound orbits (a grid of 272 million, less those that miss the March 2026 arc or are unbound) in 0.05-0.1 s, with no need for a clear spot on any one night. Rule, code and images were frozen first
  (`rule_gpu.md`, `rule_gpu.sha256`); the one departure is 1,800 slid searches as controls, not the 2,000 written down.
  - Best alignment: rank 6.7 against a limit of 7.9; 96 of 1,800 slid searches were as good. **It was wrongly called chance here at first:** the January 2023 light had been measured at a catalogued source 0.6-0.9 arcsec to one side, not at the object's own place. It is the orbit found below.
  - Planted objects found: 92% at r 23.4, 79% at 23.7, 47% at 24.0, 14% at 24.3 (joint search before: 56%, 36%, 9%, 1%). They were planted in the processed maps, with assumed colours r-i 0.31 and r-z 0.45, and assume the March 2026 arc has 0.1 arcsec errors.
- **Unbound orbits searched too: no lead** (24 December 2026; `unbound/`, rule frozen first in `unbound/rule_unbound.md`, one run). Same images and scoring, for the unbound orbits the March 2026 arc allows (98 million tested).
  Best rank 6.0 against a limit of 7.5; 111 of 1,000 slid searches were as good. Planted objects found: 71% at r 23.4, 47% at 23.7, 26% at 24.0, 9% at 24.3, lower than for bound orbits because these places have usable sky on a median of 3 nights, not 5.
- **Unused public VST images of the same field exist** (listings of all years and bands, 24 December 2026; `wide_match.py`, `vst_more.py`). The first VST list held only the r images of 2024. Not downloaded:
  g and r on 15 February and 15 March 2023 (20 exposures of 5 minutes, 4.6 GB; about 49% and 26% of likely bound orbits), and g on the three 2024 nights already used (15 exposures, 3.3 GB).
  CFHT since 2012 covers at most 13% of the path in one night, public Subaru HSC 6%, and VST before 2020 mostly under 20%.
- **Fifteen images: a lead above the limit fixed beforehand** (24 December 2026; `all/`, rule frozen first in `all/rule_all.md`, one run). 35 more VST exposures (7.8 GB, trimmed to 2.5 GB). Bound and unbound orbits together.
  Rank 11.0 against a limit of 10.6; 4 of 500 slid searches were as good. Planted objects found, bound orbits: 95% at r 23.4, 87% at 23.7, 71% at 24.0, 45% at 24.3.
- **Checks of the lead, all after the frozen run:**
  - The three nights of the earlier search (January 2024, June 2024, May 2025) predict 16 March 2023, which they had not used, to 0.5 x 0.2 arcsec. The strongest light near it, S/N 6.4 in r, is 0.8 arcsec away (1.8 sigma); about 1 chance in 2,000.
  - It is there in all five r exposures of that night (S/N 1.4-3.7 each) and best when followed at the predicted motion. Nothing is at that place on other nights. g shows it at S/N 3-4.
  - 5 January 2023, masked in the search: S/N 4.4 at the predicted place, 4.6 expected. The source beside it may add some light.
  - 4 June 2024: S/N 2.0-2.9 in each usable exposure, nothing there on other nights.
  - One bound orbit fits all five nights and March 2026: chi2 33.3 for 66 numbers. Each night is predicted by the others to 0.1-1.2 arcsec, within 2.3 sigma. No distant object in the local MPC catalogue follows it.
  - Orbit: a 46.7 AU, e 0.20, inclination 9.1 degrees, q 37.4 AU, an ordinary one, unlike the published a near 2,350 AU. Brightness about r 24.1, g 25.2: redder and fainter in r than assumed.
  - Still open: the light on each night but one is under S/N 5, and the January 2024 light is about 0.9 mag brighter than the rest (2.5 sigma).
- **Blind test on 4 March 2021: FOUND** (24 December 2026; `y21/`). Rule and prediction were hashed before the download, the program before the one look. Two DECam i exposures of 90 s, 29 minutes apart, 10.8 MB.
  - T (combined S/N) 5.65, 1.24 arcsec from the predicted place (chi2 5.3, limit 9), i 23.22 against 23.39 expected. S/N 4.4 and 3.6 in the single exposures.
  - 1 of 2,000 control places was as high; the rule passes 0.4% of controls and 90% of planted objects.
  - Checked afterwards: it moves 1.52 arcsec between the exposures, 1.46 predicted. Added as a fixed source it falls to S/N 2.7. No Legacy Survey source within 6 arcsec of either predicted place.
  - One bound orbit fits all six nights and March 2026: chi2 38.0 for 68 numbers. a 46.729 +- 0.005 AU, e 0.20, q 37.4 AU; formal error in January 2027 0.12 arcsec.
  - `fit_observations` failed to converge from its usual start with this night added; starting from the five-night orbit works.
  - A third exposure, 30 April 2021, has the object between detectors.
- **Older images, 2013-2020: listed** (24 December 2026; the first line below was then downloaded, the rest not; `old/table.csv`, from headers and archive listings; none on this Mac or Drive). The six-night orbit predicts them to 3 arcsec (2013) - 0.9 arcsec (2018).
  - Best: DECam VR 28 March 2016 (5 x 40 s, one detector, 27 MB, expected S/N 10) and DECam r 7 and 9 May 2013 (3 exposures, 16 MB, expected 8.6 on the first night, a catalogued r 23.2 source 2-3 arcsec away).
  - Good but whole files only: CFHT r 25 February 2015 (912 MB, about 8), VST i 5 May 2015 (1.37 GB, about 7) and 20 June 2016 (1.30 GB, about 8). Their depths are assumed, not measured.
  - DECam depths come from sky level and sharpness in the headers; the same formula matches the two 2021 detectors to 0.02 mag.
- **Blind tests on May 2013 and March 2016: FOUND in both** (24 December 2026; `y13/`). Rule and predictions were hashed before the download, the program before the looks. Eight DECam detectors, 43 MB.
  - 7 and 9 May 2013, r: combined S/N 14.3 (6.4, 7.4, 10.4 in the three exposures), 1.7 arcsec from the predicted place (chi2 3.7, limit 9), r 23.66 against 23.90 expected. 1 of 1,899 control places as high.
  - The light moves 33 arcsec between the two nights as predicted. Each night's place is empty on the other night (S/N 0.1 and 0.2, where the object would give 8).
  - 28 March 2016, VR: S/N 6.9 (1.9-3.7 in each of five exposures), 1.1 arcsec away (chi2 6.1), 4 of 1,979 controls as high. Motion within that night is too small to test.
  - The rule would find 57% (2013) and 68% (2016) of planted objects; it passes 0.1% and 0.5% of controls.
  - With 2016 added, 7 May 2013 is predicted to 0.27 x 0.13 arcsec and found 0.19 away.
  - One bound orbit fits nine older nights and March 2026: chi2 45.8 for 74 numbers. a 46.727 +- 0.004 AU, e 0.2004, q 37.36 AU; formal error in January 2027 0.09 arcsec.
  - The header depths were off for these images: 0.2 mag too deep in 2016, 0.9 mag too shallow for 9 May 2013.
- **The local Rubin alerts cannot confirm or refute it.** They hold nothing between 9 March and 4 April 2026, so none of the 28 March positions is in them, and on every other night the nearest alert is at least 15.9 degrees from its path (`alerts_cover.py`).
  The MPC file of unlinked detections (to 22 December 2026) has 15 Rubin entries in its part of the sky since January 2026, none on its path (`itf_rubin.py`).
- **When to try again:** once Rubin reports positions from another season. A longer arc shrinks the strip, and the saved maps can be searched again.

## Search at 130–180 AU, 23 December 2026

**No objects found.** [`inner_search.py`](../scripts/rubin/inner_search.py) searched all 1,173.6 deg² of historical
sky under an [exploratory plan](../scripts/rubin/plans/inner_1.md) written before the run. It gave no four-night link
at 130–180 AU. The three-night links look like chance. Results are local in `data/rubin/survey_link/inner_dev/`.

The frozen survey_3 linker ran unmodified on rescaled nights: lengths × 180/130 and times × (180/130)^1.5, which
keeps orbits bound and makes an object at 130 AU look like one at 180 AU.

| Fakes with four nights in 20 days | 130 AU | 150 AU | 180 AU |
|---|---:|---:|---:|
| Recovered | 134 of 135 | 161 of 162 | 141 of 141 |

3 of 439 fake links were mixed. **Most fakes never became eligible:** only 438 of 1,800 (24%), at r 22.5–24.5, had
four nights in 20 days. So the empty result covers only objects this cadence and depth could show.
None of the 438 is lost if Rubin ties detections within 1″ on different nights into one object.

| Kept links under 200 AU, overlaps counted twice | Real | Slid nights, mean (range) | Shuffled nights, mean (range) |
|---|---:|---:|---:|
| Four nights | 0 | 0.8 (0–2) | 0.2 (0–1) |
| Three nights, all | 1,361 | 1,290 (1,250–1,335) | 673 (412–1,208) |
| Three nights, COSMOS area | 995 | 962 (917–1,006) | 486 |
| Three nights, elsewhere | 366 | 328 (306–345) | 187 |

The negative alerts gave no four-night link and 190 three-night links.

**Shuffled nights undercount chance links.** Shuffling deals crowded nights out to other dates, but in deep fields they
come in runs. The slid control keeps every date and moves each night's positions by its own random 1–5′. It was added
after the first results, when 25 three-night links in COSMOS patch 1768 had a later fourth night against 2.3 per
shuffle. Sliding gives 34 (25–44), so they are chance. Two consequences:
- **The four-night chance rate is 0.17 per 1,000 deg² shuffled but 0.68 slid,** above survey_3's limit of 0.5.
  6 of the 8 slid links are in COSMOS.
- **Earlier comparisons with shuffles are doubtful,** such as the three-night excess in the retired sky below.
  survey_3 is frozen with shuffles, so its chance criterion is easier to pass than intended.

**Three-night links outside COSMOS.** The small excess (366 against 328) is mostly near RA 187°/Dec +10° and in the
deep fields. Of the 277 distinct links, 12 also have steady brightness across bands, reliability ≥ 0.5, χ² ≤ 8 and no
u band. The same cuts leave 21.4 (12–35) per slid sky, so none is a lead. These cuts were chosen after seeing the links.

## Search at 25–130 AU in the other 183 patches, 23 December 2026

**The search finds real objects, but none is ours.** [`near_search.py`](../scripts/rubin/near_search.py) linked the 183
patches that the known-TNO check had left out, with the settings that found the 41 AU object
([plan](../scripts/rubin/plans/near_1.md), written before the run). Alerts end on 17 December 2026. Results are local in
`data/rubin/survey_link/near_dev/`.

| 84 kept links of four nights or more | Count |
|---|---:|
| In the MPC catalogue | 53 |
| Not there, but the same alerts are in a Skydex entry | 8 |
| Left over, look like chance | 23 |

- **Fakes:** 174 of 177 eligible ones recovered (48 of 48 at 40 AU, 67 of 69 at 60, 59 of 60 at 100). 9 of 236 fake links were
  mixed (3.8%), above the plan's limit of 2%.
- **The eight in Skydex** are XMM35B, XMM38A, XMM40D, XMM41C, ELS25A, AQR40A and VRG52A (all from 9–10 December) and NVST1081.
  Rubin has also sent VRG52A's detections to the MPC, where they are unlinked.
- **One catalogue match is likely, not proven:** 2015 TQ454 stays 28″ from its link, steady to 0.8″, but no joint orbit was fitted.
- **The leftovers match chance.** 23 real ones against 17.4 per slid sky (11–25), nearly all in the same crowded patches.
- **One leftover is real, and already on Skydex as NVST7803** (Nikhil Vinay Sharma, 20 December 2026, from December 2026 alerts).
  Ours is the same body a season earlier: seven alerts on five nights in January 2026. One bound orbit fits both seasons.
  None of 140 copies moved 1–60′ away fits. Ten more alerts, on 15 and 19 December 2025, lie within 0.8″ of that orbit,
  against 0.01 on average for displaced paths. The 2025–26 alerts alone predict December 2026 within their errors.
  The Skydex entry did not have the earlier season; our [follow-up](https://github.com/macrogrants/skydex/pull/3238) adds it, with the
  images of the ten December 2025 alerts still unchecked. The first check missed the match because it compared positions, not orbits.
- **Lesson:** others search the same alerts within days. Compare alert positions with the position files in Skydex before any
  other check.

## Duplicates on Skydex, 24 December 2026

**No unnoticed duplicate among the distant objects that can be compared.** Skydex's own check compares names and one sky position per
entry (within 2° for moving objects, whatever the dates), so it cannot match an object across years.
[`skydex_duplicates.py`](../scripts/rubin/skydex_duplicates.py) uses the orbits instead, on a local copy (commit `0432e3c9`).

| Step | Pairs found | In each of 3 shifted skies |
|---|---:|---:|
| One orbit through both sets of positions | 16 | 0 |
| Same orbit plane, ellipse and size, for entries that publish orbits only | 22 more | 0 |

- **All 38 are already known on Skydex:** 23 are named in the entries or their follow-ups, 13 are two names inside one entry, 2 are the same name.
- **Known pairs:** 16 of the 18 cross-identifications in the GCT catalogue that can be tested are found. The other two have arcs too
  short for an orbit. Close starting distances for the fit were added after five of the 16 were missed, so this is not a blind test.
- **Not covered:** 152 of the 348 moving-object entries have no position file. Objects seen only on one or two nights are found
  only if another object's orbit reaches them.

## Links across two seasons, 23 December 2026

**Nothing new.** All 141 patches with alerts in both seasons are searched, and every link that stands out from chance is a
known object: 39 in the MPC catalogue, plus NVST7803, SHCG001 and 2025 NK497, which are on Skydex. The search makes tracks
of three nights or more in one season, then follows each into the other season with one bound orbit. [Rules](../scripts/rubin/plans/seasons_1.md), code
[`season_search.py`](../scripts/rubin/season_search.py), all heavy steps on the GPU.

- **Strong links** (three nights or more in each season): 13, against 0.1 per slid sky. Eleven are MPC objects, one is
  NVST7803 and one is the poor fit described below.
- **Links with two nights in one season:** outside the deep fields these are nearly all real too. 28 match an MPC object
  by one orbit through the link and the object's own arc. The 21 unmatched 3+2 links outside the central COSMOS patch all
  lie in crowded deep fields, where the slid skies give about 30.
- **Depth is the limit, not the linking.** Of injected objects at r 23.75–24.0, 25% are seen on enough nights, and 4% at
  24.25–24.5 (81% and 22% in the deep fields). Rubin alerts need 5σ in one visit, about r 23.8 (24.0 in deep fields).
- **COSMOS gives back six known objects:** 2026 AB27, 2026 DS78, 2026 DP64 and 2026 BD15, which were not used to build the
  search, and NVST7803 and SHCG001, which were. BD15 needed only three nights in one season and four in the other; one
  orbit through the link and its MPC arc gives χ² 7.0.
- **One link is left over**, 3+3 nights at 51 AU. The full orbit fits it badly (χ² 20.8 for 6), so it is most likely chance.
- **Injected objects:** 418 of 419 found at 35–90 AU in nine patches. With three nights in each season, 339 of 340.
- **Known objects:** 17 of 18 distant objects that Rubin recognised are found from their real alerts. All 18 have only
  two nights in one of the seasons.
- **Chance:** links with three nights or more in each season appear 0.1 times per slid sky in COSMOS. Links of 4+2 nights
  appear 1.3 times, and SHCG001 is one of those. A 3+2 link means nothing: 60 real against 60 slid.
- **Asteroids:** COSMOS has up to 19,000 alerts per square degree and night, mostly asteroids. Removing those that move
  within the night cuts them by 60%, and none of the 25 alerts of SHCG001 and NVST7803 are lost. Asking for repeats
  instead had lost both objects, since each is often seen once in dozens of visits.
- **Time:** COSMOS takes 48 s and is the slowest patch measured. Most take 1–2 s.
- **Limits:** the crowding limit was raised after seeing where the two known objects were lost, so COSMOS is not an
  independent test. The injected objects have Rubin's quoted position errors.

## Links across two seasons at 130–2,000 AU, 23 December 2026

**No link at all**, not even one of 3+2 nights, in the same 141 patches. [Rules](../scripts/rubin/plans/seasons_far_1.md),
`season_search.py --band far`.

- **It was a real test:** 119,000 tracks were followed. The 127 COSMOS tracks beyond 130 AU had about 36 possible partners
  each, and no orbit fitted. The slid skies give no link either, so even five nights would have stood out.
- **Injected objects:** all 243 with three nights in each season are found, at 140, 200, 400 and 1,000 AU.
- **What it covers:** the 409 deg² seen on three nights or more in both seasons. There, 82–88% of injected objects at r 22.5–23.5 are
  seen on enough nights, 47% at 23.5–24 and 10% at 24–24.5. Searching one season for four nights in 20 days covers about
  49% overall, this search 57%, and the two together 62%.
- **Size:** r 23.5 means a body about 600–1,400 km across at 130 AU, and 1,400–3,400 km at 200 AU (albedo 0.6 to 0.1).
- **Limit:** no real object this far is in the alerts to test on. Rubin ties detections within 1″ on different nights into
  one source, which costs 1.7% of detections at 1,000 AU and fewer nearer, and no injected object.

## Links at 40–80 AU against the MPC catalogue, 23 December 2026

**The linker finds real TNOs that Rubin's alerts do not name.** The known-TNO check of 17 December linked every alert at
25–180 AU in 72 patches. Links of unnamed alerts were never followed up. Of those with four or more nights and steady
brightness, 36 lie at 40–80 AU and none at 80–130 AU. That is not a search: it covered 72 of 255 patches, without fakes.

[`known_catalogue.py`](../scripts/rubin/known_catalogue.py) compares them with the MPC orbit catalogue of 23 December
(MPCORB, 9,566 objects with a ≥ 20 AU). The comparison runs locally. All 15 links that Rubin does name matched the right
object within 0.6″.

| Unnamed links | Count | Already in the catalogue | Not in it, look real | Probably chance |
|---|---:|---:|---:|---:|
| Outside COSMOS patch 1768 | 28 | 28 | 0 | 0 |
| COSMOS patch 1768 | 8 | 3 (two objects) | 2 | 3 |

- **The 28 are nearly all 2025 discoveries** seen in one season. For each, one orbit fits both the link and the object's
  own arc (χ² 0.1–5.6). 22 wrong pairings gave over 70,000 and one gave no fit. One needed this test, because an 18-day arc left
  the catalogue position 30′ off.
- **The two unmatched COSMOS links** have 13 and 28 detections on five and four nights along one path. Parallel paths have
  none. They move at the predicted rate within a night. No catalogue object within 4° shares an orbit with either.
  Details are local in `data/rubin/survey_link/inner_dev/unmatched_cosmos.txt`.
- **The 46 AU object was already reported.** It is NVST6004 in the
  [Skydex entry](https://skydex.org/three-live-rubin-cosmos-tnos-dec-2026) of 19 December by Nikhil Vinay Sharma, which
  lists the same four alerts. The entry adds the night of 19 December, after our data ends. Our orbit predicted those ten
  detections to 0.18″ (median; worst 0.43″). So the object is real, but not our discovery. Only the published
  detections of this one object were read from that night, which is reserved for survey_3.
- **The 41 AU object is confirmed in DECam images** (below). Nothing in Skydex matches it
  (commit `d02e355`: 344 orbits beyond 20 AU, 3,908 dated positions near COSMOS). Skydex positions that are only in
  images or unusual table layouts were not compared.
- **No other report found, 23 December.** None of the 1.6 million MPC orbits fits, nor any orbit or listed position in the
  Huang et al. release. The MPC's file of unlinked detections (`data/rubin/mpc/itf.txt.gz`, 23 December) has nothing on
  either path. One group lay near the 46 AU path but moves eight times too fast. Of 47,982 Rubin rows it has near COSMOS,
  97% are also in our alerts. It holds few or none from the two objects' nights, so Rubin may still have unlisted reports.
- **Rubin's own linking could not have found them from these alerts.** It needs
  [tracklets on three nights within 14 days](https://prompt-products.lsst.io/processing/moving/ss_linking.html).
  Neither has that. Both known COSMOS objects do.
- **DECam images:** the 41 AU lead has 114 public archive exposures. The 46 AU object has only images still private.
  Lists are local in `inner_dev/images_*.csv`.

**First check of the 41 AU lead, 28 DECam images, 23 December 2026: inconclusive.** An earlier version of
[`lead_images.py`](../scripts/rubin/lead_images.py) measured the predicted places on 21 December, 5, 11 and 14 January (155 MB, local in `data/rubin/cosmos_41au/`).

- **First rule, fixed before any pixel was read: not passed.** Its best score was 8.9, but 31 of 400 shifted searches did as
  well, mostly on galaxies. Its check for fixed sources never ran, because the maps were too small.
- **Second rule, written after that result: not passed.** Other nights are subtracted. The best score is 6.0, and 4 of 400
  shifted searches do as well. The stack shows a point at the predicted place and none there on other nights. The best
  of 1,500 orbits was chosen, so some peak at the centre is expected.
- **The test was too weak to reject it.** Fakes pass the rule in 68% of cases at r 24.1, 6.5% at 24.4 and under 1% at 24.7.
  Rubin found it in 10 of 34 r visits, so its true brightness is probably below the 24.1 mean of those detections.
- The i-band signal on 14 January was weak.
- No known TNO lies on these detectors, so there was no control on a real object.

**Second check, 48 new DECam images, 23 December 2026: confirmed.** The [rule](../scripts/rubin/plans/lead_images_1.md)
was frozen before the lead was measured, using shifted sky and fakes. 37 exposures on 15 nights had other nights to subtract.

| | Lead | Best of the shifted searches | Fakes at r 24.4 that pass |
|---|---:|---:|---:|
| New images, best of 1,501 orbits | 7.0 | 5.2 of 2,000 | 96% |
| Same without its strongest night | 6.1 | none as high | |
| First 28 images, at the orbit the new ones chose | 7.2 | 4.1 of 3,000 | |

- **The last row had nothing left to tune.** It was added after the test passed. Those images were used only for
  subtraction when the orbit was chosen.
- **Brightness** from both sets: r 24.45, g 25.0, i 24.7 (errors 0.13–0.25 mag). At that brightness Rubin should
  find it in about 10 of 30 r visits (it did in 16) and in no i visit, so the missing i detections are no evidence against it.

**Refit and recheck, 23 December 2026: still no known match.** The Rubin fit served as prior and all DECam images as
likelihood. The orbit is local in `data/rubin/cosmos_41au/orbit.md`.

- **Six more Rubin alerts.** They lie within 0.2″ of the refitted path on 18 December 2025, a night outside the link. None of
  20,000 displaced points has six, and 22 have any. That makes 19 alerts on six nights, over 66 days with DECam.
- **Two possible alerts in December 2026,** in r and i. None of 1,500 shifted paths has such a pair. But no i detection
  is expected at this brightness, so they are not used.
- **Nights of 18–22 December 2026: not seen, which is inconclusive.** All 96,149 COSMOS r and g alerts from those nights
  (14 MB, topic `ftransfer_lsst_2026-12-23_71691`, in `fink_transfer/cosmos_2026-12/`) were downloaded on 23 December.
  The check was fixed first and run once (`cosmos_41au/new_nights.py`, local). No alert fits the path, with or without
  the December pair, and none lies within 15″ of it. About one detection was expected in 50 r visits, and the chance of
  none is about 49%. The December pair stays unconfirmed and the orbit is unchanged. These nights are reserved for
  survey_3: only this object's path was searched in them, no links were formed, and survey_3 still takes its own export.

**Older DECam images, 23 December 2026: seen in November 2025, 2020 not searched.** 25 public exposures, 66 CCDs, 353 MB
plus headers, approved with a 400 MB cap. Scripts, rule and results are local in `cosmos_41au/` (`nov_direct.py`, `deep.py`, `refit3.py`, `older/`).

- **November 2025: seen.** The rule was fixed on shifted sky and fakes, then run once on 17 exposures: score 6.5, and none
  of 2,000 shifted searches does as well (highest 5.2). In the design, 45% of fakes at the measured brightness were seen.
  Nearly all the signal comes from the six exposures of 26 November. Cloud spoiled 2 November and dimmed 17 November.
- **Measured without subtraction.** Subtracting too few comparison nights halved the expected signal. Skipping places
  where other nights show a fixed source kept it.
- **The orbit's farthest point** is now known to a range of 36 AU instead of 81 AU (95%).
- **January to March 2020: too weak to search alone.** The 600 s VR image of 25 January has 6% of the normal light. With the rest,
  only 7% of fakes at the measured brightness were found, so the object's own strip was not looked at. The archive list
  shows no sign of the cloud. Check `MAGZERO` and the flux of stars before counting on an exposure.
- **Early 2020 and spring 2022 searched together: not found, inconclusive.** 13 exposures of 2022 (27 CCDs, 144 MB plus headers,
  approved with a 300 MB cap) joined seven of 2020. Three numbers fix the object's place in all 20 to 0.2″ (`joint.py`, `back1/`).
  On side strips the rule found 67% of fakes at the measured brightness, and 60% once the limit came from 4,000 null
  searches instead of 42. Run once on the object's own strip, 10 of 400
  null searches rank as high (2.5%, limit 0.5%). The orbit is unchanged.
- **The best trial orbit is a lead only.** It fits the 2020 images but not most of those of 2022. The 2020/21 season
  then tested it (below).
- **On the GPU** (`joint_gpu.py`, Metal, local): the same ranks as the CPU to 0.0004, about 45 times faster. 4,000 null searches take
  20 s. Repeating the locked run gives the same result, 10 of 400.
- **2020/21 added: a lead, not a detection.** 12 exposures (47 CCDs, 251 MB, through Modal) joined the other 20 in one GPU
  search (`back2/`, rule fixed first, run once). All three seasons together: 6 of 4,000 null searches rank as high (0.15%,
  limit 0.25%), at the same place as before. But 2020/21 alone at that place gives 433 of 4,000 (11%, limit 1%). The rule asked
  for both, so the orbit is unchanged. Fakes at the measured brightness: 76% found by all seasons, 66% by the check at one place,
  and 21% by a blind search of 2020/21 alone.
- **The lead is not confirmed in 2014–2018.** Its predicted places (1σ of 0.7″ in December 2018, 6″ in December 2014) fall on a
  CCD in 11 exposures. With three more for comparison that is 18 CCDs (97 MB stored, 173 MB read, through Modal). The rule was
  fixed first and run once (`lead_test.py`, `back3/`): 228 of 4,000 wrong places score as high (5.7%, limit 1%). 68% of fakes at
  the measured brightness pass, so this weakens the lead without excluding it. The orbit is unchanged.
- **Subaru HSC survey (PDR3) exposures of January and February 2016.** The exposure lists already on this Mac
  (`data/planet_x2/hsc/ssp/bright/inv/`) were matched to the path locally (`hsc_match.py`, `hsc_cover.py`). 14 long exposures
  cover part of it: five g on 11 January, six z on 15 January, two i on 6 February and one r on 8 February. The object should
  reach S/N 8–11 in one g, r or i exposure (estimated from published depths). 75% of the possible orbits fall in at least two of
  the g exposures and 65% also in the other nights. In the 0.9 hours between the first and last g exposure it moves 2.4″. The
  archive's source lists for the 45 CCDs (91 MB) are the first search.
- **HSC source lists: a strong lead.** `hsc_search.py`, rule fixed first, run once: score 24.6, matched by 17
  of 3,000 wrong places (0.6%; "found" needed 3, "lead" 30). 46% of fakes would pass as found. Two g sources of 11 January, S/N 12
  and 9, are 41 minutes and 1.9″ apart as predicted, and each place is empty in the other exposure. One z source of 15 January and
  one i source of 6 February also match.
- **Checks made after the look:** the January sources and the 2025–26 orbit predict the February source to 0.05″ (1σ allowed
  0.4″ along the path). None of 106 side strips has a moving g pair and a match on a second night. Against it: one g exposure
  lists nothing there (a flagged source lies 3″ away), three z exposures list nothing (expected S/N 3–5), and the two g positions miss
  the orbit by 0.10″ and 0.17″, more than their errors. A provisional refit gives a much narrower orbit (local only).
- **Confirmed on the HSC images of 2016** (12 images, 0.7 GB, `hsc_cutouts.py`). All seven usable exposures show a source at the
  place predicted without that night's own data. Against the noise measured around each place: S/N 6.8 and 5.1 in g, 3.2, 2.0, 4.5
  and 5.6 in z, 11.8 in i (the catalogue noise, used on the picture, gives up to 1.6 times more). The g exposure that listed nothing
  has no data there. At the g places a bright galaxy is 3–4″ away, and it affects the first one. Images of April 2019 show nothing at
  the z and i places, nor at the second g place.
- **Independent support from DECam, 2014–2022** (`forced.py`), images not used for the 2016 orbit. At the exact places the light adds
  to 4.6σ, and 28 of 4,000 wrong places do as well. That was the test fixed first. The orbit is only good to 1″ there, so a second
  test, added afterwards, let it move within its errors: 0 of 2,000 wrong places do as well. The signal is 6.7σ of an expected 11.5.
- **The 2020–2022 lead was right.** Its place, found before any HSC data, is 0.4–0.6″ from the new orbit. The earlier test in
  2014–2018 failed to confirm it.
- **Orbit** (`refit5.py`, local only): the arc is now ten years, and leaving out any one HSC night gives the same answer.
- **The two December 2026 Rubin alerts fit.** They lie 0.3″ and 0.4″ from the path of this orbit, which did not use them and is good
  to 1.4″ (95%). 0.06% of shifted paths have two alerts that close. The i alert (8 December) is still about 1 mag too bright, so
  neither is submitted.
- **Submitted to the MPC on 23 December 2026:** 18 Rubin, two DECam and three HSC positions. The Helpdesk note was sent the
  same day (MPCHLP-7685); the email to Rubin is drafted. IDs and files are local in `cosmos_41au/mpc/` (`submitted.txt`, `draft/`). `fix_layout.py` puts the files into the MPC's
  layout. Rerunning `write_draft.py` or `write_subaru.py` overwrites them.
- **False-link rate of the Rubin link:** the same search on 40 skies with every night shifted by its own random 1–5′ gave no chance link of five
  or more nights at 40–80 AU with steady brightness, so below 0.075 per search of this field (95%). Four more turned up at other distances
  within 25–180 AU. The Rubin link alone does not reach Rubin's 1/1,000; the DECam and HSC images carry the claim. Script and counts:
  `cosmos_41au/slid_near.py` (local).
- **Posted to Skydex on 23 December 2026** at the user's request: [entry](https://skydex.org/shcg001-rubin-decam-subaru-tno), [pull request 3209](https://github.com/macrogrants/skydex/pull/3209). Entry
  script: `cosmos_41au/write_skydex.py` (local).
- **Also found in VST images (23 December 2026):** the orbit predicted the place in 20 public r exposures from five nights in 2020–22. With the rule fixed first, 0 of 2,000 displaced searches scored as high, and planted objects of the same brightness passed 96% of the time. It is clear on two nights (S/N 5.8 and 6.1), weaker on a third (4.8), and hidden by a bright star on the other two. The orbit's errors shrank three to four times. [Skydex update](https://github.com/macrogrants/skydex/pull/3220); these positions are not sent to the MPC.
- **Seen again in December 2026:** two Rubin alerts, on 8 and 17 December, lie 0.11″ and 0.23″ from the orbit fitted without them. None of 20,000 displaced paths had alerts within 0.3″ on two nights, and both pass the picture test. In DECam images of 2014–2022 it gives 6.8σ at the improved place, below the 9.5σ or so expected. [Skydex update](https://github.com/macrogrants/skydex/pull/3239); not sent to the MPC.
- **No result from Subaru in January 2019 (23 December 2026):** the one HSC Legacy Archive exposure that covers the predicted place, out of 988 listed, has a flagged streak beside it. Under the rule fixed first, that makes the place unusable. The clean pixels hint at S/N 4.2, which is not counted as a detection.
- **The MPC's test page does not show layout errors.** Check files against its
  [`submit.xsd`](https://github.com/IAU-ADES/ADES-Master/tree/master/xsd) first.
- **Not reported so far, 23 December:** nothing in the MPC's unlinked detections lies within 60″ of the path since April 2010, and no
  MPC orbit has a similar inclination and nearest point.
- **Reporting rules, read 23 December 2026.** The [MPC](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-to-submit-archival-observations/)
  processes archive measurements only from submitters it has verified, and says to submit there first. [Rubin](https://lsst-ssp.github.io/sarc-guidance/)
  asks people to hold back non-urgent links from its alerts. Its minimum for distant objects is 8 detections on 6 nights within
  30 nights. This object has 19 on six nights over 60 days, at most four nights within 30.
- **2024/25 was not downloaded:** its four exposures are too shallow, two of them taken in twilight.
- **MPC orbits:** 9,015 distant orbits were placed where they were last seen and compared with this orbit traced back to
  that date. None fits (best χ² 277). Two known COSMOS objects tested the same way give 0.8 and 0.1. Another 551 were
  last seen before 2009 and were not compared.
- **MPC unlinked detections:** none moves along the path, among 294,054 detections where the path is known to 10′.
- **Skydex and Huang et al.:** no match (Skydex commit `8f66ed0`).
- An unpublished report, or one made after 23 December, would not show up in these checks.

## Survey_3 frozen on 18 December 2026

The [protocol](../scripts/rubin/plans/survey_3.md) and [plan](../scripts/rubin/plans/survey_3.json)
freeze the wider window, per-band brightness test, seeded sky-cell split, harder and planet-colour diagnostics
and a progress watchdog. Both splits must have at least 15 eligible known TNOs. There is no patch time limit.
The watchdog stops after 30 minutes without a completed night subset or patch, or below 20 GiB free.

The [runner](../scripts/rubin/survey_3.py) will lock the first qualifying prefix of complete monthly exports
before any validation. The [four monthly exports](../scripts/rubin/plans/survey_3_draft.md) were approved on 18 December 2026.
No survey_3 validation or evaluation has run. Survey_2 remains failed.

The frozen `scripts/rubin/plans/survey_3.md` and `survey_3.json` are preserved with their original two-split layout to keep their checksums intact. Any future Rubin holdout protocol can merge validation and evaluation into a single frozen holdout, since no tuning or selection happens between splits.

## Historical Rubin sky retirement, 18 December 2026

After the survey_3 method freeze, the user retired the remaining survey_2 Rubin sky (348.2 deg²,
114 patches) to development. This supersedes the earlier holdout designation for the historical
catalogue only. The original sealed run products stay closed. This area cannot be used as independent
evidence for survey_3. New monthly exports and the frozen plan remain separate.

**Exploratory results.** [The local search](../scripts/rubin/retired_348.py) ran the frozen survey_3
linker settings on the retired cells alone. Both positive and negative searches completed on all
114 patches in 191 seconds total, including 20 positive shuffles. Outputs are local in
`data/rubin/survey_link/retired_348_dev/`. The 348.23 deg² plus the previous development sky total
1,173.60 deg² with sufficient cadence. The searches were separate, so tracks crossing their boundary
can be missed. There was no independent validation, injection experiment or production run here.

| Search | Distinct links | Kept per band | Mean kept per shuffle | Negative links kept |
|---|---:|---:|---:|---:|
| Four nights within 20 days | 1 | 0 | 0 | 0 |
| Three-night seeds including later extensions | 381 | 334 | 192.15 | 21 |

The one primary link appeared in two overlapping patches. Its nominal distance was 303.7 AU.
Three i detections ranged from 20.63 to 22.88 mag, giving a per-band p of 6.49 × 10⁻²¹ against
a 0.001 minimum. Neither historical search yielded a qualifying four-night candidate.

**Secondary check.** Seven of the 334 surviving three-night seeds acquired a fourth detection
40–53 days after the first. All were in COSMOS. Only one had repeat photometry in a band scored
by the rule. Rescoring the stored shuffle IDs for the same extended subset gave a mean of 1.15
per shuffle (range 0–4, summed over patches). This post hoc comparison is exploratory.
The [archival orbit fitter](../scripts/rubin/rubin_backsearch.py) gave bound best fits for four,
with initial linker distances near 185, 231, 245 and 315 AU. Only the 315 AU link among them
had a repeated usable band (g, 24.10 and 24.43 mag). The four fits have overlapping 2024–25
DECam pointings in the local metadata. The disc approximation cannot establish CCD coverage
or a detection. The metadata check preceded the image search below. See `late_fourth_diagnostics.json` locally.

**Non-COSMOS three-night links, 18 December 2026.** [`retired_leads.py`](../scripts/rubin/retired_leads.py),
`followup.json` locally. Exploratory and local only. The kept three-night links more than 3.5° from COSMOS went
through three checks, with the negative-flux search's links as a chance baseline:
- **Known-object proxy:** no ephemeris was queried. A link counts as a known body if a Rubin alert tied to a known
  object lies within 10″ and half a day of a member.
- **Orbit:** fitted with the prior scaled to the fitted distance.
- **DECam coverage:** deep 2024–25 nights from local metadata, using known_decam's depth rule.

The links came mostly from the deep fields near RA 59°/Dec −50° and RA 51–55°/Dec −29°, and from a field near
RA 188°/Dec +8°.

| Search | Links | Known proxy | Bound fit | ≥ 3 deep DECam nights | …and r ≤ 23.5 |
|---|---:|---:|---:|---:|---:|
| Positive | 119 | 0 | 61 (51%) | 26 (22%) | 14 (12%) |
| Negative (no real objects) | 20 | 0 | 15 (75%) | 8 (40%) | 5 (25%) |

**No lead stands out.** Chance links reach every stage at the same or a higher rate than the positive ones. If the
119 positive links behaved like the negatives, about 30 would reach the last stage, against 14 observed. The
brightest survivors are not constant bodies. One chains an r 23.6 detection with r 20.1 and 22.1 ones, at Rubin
reliability 0.3–0.5. Several have extended members. The per-band brightness test cannot check members in
different bands, so these pass.

The positive excess over the shuffled controls sits instead in unbound fits: 58 of 119, against 5 of 20 for the
negatives. That points to real nearer movers that Rubin did not associate, and that a distant-orbit fit cannot
describe, rather than to distant objects. This is a hypothesis.

**Next filter, if this is pursued:** a cut applied equally to positive and negative links, on brightness
consistency across bands (with KBO colours), Rubin reliability and extendedness. DECam follow-up comes only after
that. An exact known-object check needs an ephemeris service such as JPL's small-body identification. That is a
network query, not done here.

**Alert stamps, 18 December 2026.** [`link_stamps.py`](../scripts/rubin/link_stamps.py), `stamps/` and
`stamps.json` locally. Approved export, cap 200 MB. Fink's public `/api/v1/cutouts` endpoint returned all 1,299
stamps (science, template and difference) for 433 alerts, 49.5 MB in total. These cover the 139 non-COSMOS links and
the four COSMOS leads. Each stamp is 30 × 30 pixels with a variance plane and a PSF image. Rules were set before
scoring. They required a PSF-fit S/N ≥ 4 in the difference image, residual χ²/dof ≤ 2, and |S/N| < 3 at the
position in the reference image: the template for positive alerts, the science image for negative ones.
- **Implementation fixes before any result was used:** the uncertainty plane holds the variance, not the sigma.
  The PSF width needed the PSF's negative wings clipped. After both fixes, fitted fluxes match Rubin's to a median
  of 0.98 (10th–90th percentile 0.93–1.07).
- **The members are real point sources in the difference images.** 348 of 357 positive members pass the S/N and
  shape tests. They are not subtraction artefacts.
- **The static-source test does not discriminate, so the frozen verdict (1 clean positive link, 0 negative) is
  not informative.** Template positions about 2″ from each alert give |S/N| ≥ 10 in 41% of cases. At the positive
  members the rate is 40%. These stamps sit in busy sky, and the template noise plane may also understate
  correlated noise. Negative members sit on a source in 88% of cases, as expected, since a negative alert is light
  missing from the template.
- **COSMOS leads:** all four members of the 231 and 185 AU leads are clean, unresolved point sources with nothing
  at the position in the template. The 245 and 315 AU leads each have one member on a template source (S/N 75
  and 3.8). Clean stamps show only that each detection is a real transient. They do not show that the detections
  belong to one body. The DECam injection test still says a body that bright would have been found.
- **Version 2 rules (`stamps.json`; version 1 kept as `stamps_v1.json`), set after viewing the version 1 stamp
  sheets, so exploratory:**
  - **Fit:** the difference fit uses no background term. A constant within the window absorbed the PSF wings and
    made fluxes about 10% low. Fluxes now match Rubin's (median ratio 1.01). The window is 2 FWHM and the shape χ²
    is measured within 1 FWHM.
  - **Artefact test:** the fit is compared with a trailed PSF (1–6 FWHM) and with σ = 1 px points and lines.
    Nothing on the sky is sharper than the seeing, and a body beyond 30 AU does not trail in one visit. A detection
    is an artefact if one of these lowers χ² by ≥ 25. This catches every streak visible on the sheets, which were
    sharper than the 6.6 px PSF, so trailed-PSF models alone missed them.
  - **Reference check:** the template or science fit includes a background plane, and its S/N is divided by the
    robust sigma at the four stamp corners (template 2.35, science 1.38). Coadded templates have correlated noise
    that their variance plane understates. At the corners, |z| ≥ 3 remains in 16.5% of templates and 10% of
    science images, from real neighbouring sources. The artefact test fires at 7.4% of corners.

  | Links | Clean | Triage survivors (bound, ≥ 3 deep DECam nights) that are clean |
  |---|---:|---:|
  | Positive | 35 of 119 (29%) | 4 of 26 (15%) |
  | Negative (no real objects) | 2 of 20 (10%) | 1 of 8 (13%) |

  Member failures (positive): static source 100, artefact 37, shape 26 and faint 9, of 357; 233 are clean.
- **Still no excess where it matters.** Overall, more positive links than negative ones are clean. That fits real
  transients and movers being among the positive alerts. Among the triage survivors, though, the clean rate is the
  same (15% against 13%). The four clean positive survivors are in patches 382 (two), 850 and 851. All are faint
  (r 23.3–24.0), and most members sit at S/N 5–6. Their cross-band magnitudes are hard to reconcile with one body
  of KBO colour. One patch 851 link joins z 21.1 with r 24.2 and i 23.5.
- **COSMOS leads, version 2:** all four detections of the 315 and 231 AU leads are clean. The 185 AU lead has one
  artefact, a sharp S/N 12 member. The 245 AU lead has one member on a template source. Clean stamps show each
  detection is a real transient, not that the detections belong to one body. The DECam injection test still says
  a body that bright would have been found.
- **Conclusion:** the stamps now remove streaks, sharp artefacts and detections on static sources, but the survivors
  do not stand out from chance. The obvious next filter is a cross-band colour test with KBO colours, applied to
  positive and negative links alike. Otherwise the non-COSMOS three-night links give no leads to follow up.

**Do the COSMOS leads reappear in other Rubin visits? 18 December 2026.**
[`cosmos_forward.py`](../scripts/rubin/cosmos_forward.py), `cosmos_forward.json` and `cosmos_forward_control.json`
locally. Exploratory, with rules fixed before running and no downloads.
- **Method:** each lead's four alerts were refitted with the prior scaled to the fitted distance. Positions were
  predicted at every other Rubin visit whose sky cells hold the predicted position. Each search region is the hull
  of 2,048 bound draws, widened by 1″. The library sampler only integrates backward, so a copy integrates both ways
  and matches it exactly on past epochs. Expected detections come from the visit's flux error and the lead's
  r-equivalent brightness. Chance comes from regions shifted 0.2°. A match counts if adding it keeps the refit bound
  within χ² 11.83.
- **Positive control:** 2016 AG401, a known COSMOS TNO, given only four detections on four nights. It was found
  again on **17 new nights (399 consistent alerts)**, against an expectation of 949. Actual returns are therefore
  about 0.42 of expected.

| Lead | Covering visits (nights) | Expected detections, × 0.42 (0.5 mag fainter) | Alerts in regions (chance) | Consistent alerts, nights |
|---|---:|---:|---:|---:|
| 245 AU | 1,874 (75) | ~270 (~40) | 2 (16.8) | 2, 1 night |
| 315 AU | 1,852 (75) | ~470 (~200) | 1 (0.2) | 0 |
| 231 AU | 1,918 (75) | ~450 (~160) | 0 (22.8) | 0 |
| 185 AU | 1,887 (75) | ~580 (~360) | 4 (1.0) | 1, 1 night |

**None of the four leads reappears.** A real body of the measured brightness would have returned tens to hundreds
of consistent alerts over many nights, as AG401 did. Each lead has at most one night with a match, which is chance
level. Regions were a few arcsec² within the season and 1,000–5,000 arcsec² in the next one. This is the same
machinery that contained the truth for all 2,198 known-TNO exposures. This test is independent of DECam and
reaches the same verdict: **the four COSMOS leads are chance links, not distant objects.**

**Recovery of all links, 18 December 2026.** `cosmos_forward.py --links` and `--known`, outputs
`links_forward.json` and `known_forward.json` locally. Exploratory. The rule was fixed before running: pass if the
joint refit holds alerts from two or more new nights. The pool is all positive alerts. The restructured script
reproduces `cosmos_forward.json` exactly.

- **Links:** none of the 76 bound non-COSMOS links passes, 61 positive and 15 negative. The positive links
  found 398 alerts in their regions, against 378 in shifted regions. Their single-night consistent alerts never
  combined into two nights.
- **Sensitivity:** known TNOs were cut to three alerts like a link, on the first, middle and last night of their
  earliest 20-day window with three or more nights. 31 of 77 pass. Every failure has alerts of its own on fewer
  than two other nights (0 nights for 20, 1 night for 26). The median known TNO has alerts on only 4 nights in the
  whole export. No known TNO missed its region or was rejected by the refit, so recovery is complete whenever
  the data exist.

| Covering nights | Known TNOs passing | Positive links | Negative links |
|---|---:|---:|---:|
| 0–2 | 0 of 19 | 0 | 0 |
| 3–5 | 21 of 43 | 1 | 0 |
| 6–14 | 7 of 12 | 15 | 15 |
| 15+ | 3 of 3 (and AG401, 17 nights) | 45 | 0 |

- **Reading:** 45 positive links sit in heavily revisited patches (382, 512, 850, 851; 50–80 covering nights),
  where recovery works, and none reappears. The sensitivity there rests on few known objects. The negative links
  are all in 6–14 night patches, so they do not match the positive ones as a chance control. An earlier estimate
  from the brightness model (35 expected passes) is not used. That model predicted 3–5 detectable nights for known
  TNOs that had 0–1.
- **Next:** a draft plan to make recovery the decision rule on new Rubin nights is in
  [`recover_1_draft.md`](../scripts/rubin/plans/recover_1_draft.md). Not frozen.

### Archival DECam image check of the four bound leads, 18 December 2026

**None of the four has a repeatable DECam counterpart in this exploratory check.**
We tested the 315 and 245 AU leads first, then 231 and 185 AU. The names refer to rounded
Rubin linker distances. The check used 24 public instcal exposures from proposal 2024A-755342,
with two distinct CCDs per exposure and the corresponding quality masks and weight maps.
The 48 science CCDs and 96 ancillary FITS files passed cache preflight, extension DATASUM,
detector ID, exposure ID and shape checks. NOIRLab response bodies including metadata totalled
467,958,868 bytes against a shared 2 GB allowance. All products remain local in
`data/rubin/cosmos_decam/`.

| Lead (AU) | Filter | Exposures | Median usable nights after subtraction | Draws with ≥3 usable nights | Highest combined score after subtraction |
|---|---|---:|---:|---:|---:|
| 315 | g | 12 | 6 | 99.995% | 3.53 |
| 245 | g | 12 | 6 | 99.971% | 4.62 |
| 231 | i | 12 | 5 | 99.998% | 3.58 |
| 185 | i | 12 | 4 | 99.269% | 3.37 |

The g nights were 27 Jan, 26 Feb, 1 and 4 Mar, 18 and 21 Apr 2025. The i nights were
27 Jan, 20 Feb, 4, 22 and 31 Mar and 17 Apr. Selection used nominal depth, seeing and
availability of same-band comparison images. The i-band January position lacked a reference on other
nights. A detector gap also limited the 185 AU lead on 20 February.

[Orbit propagation](../scripts/rubin/cosmos_plan.py) used the same bound draws at each exposure
midpoint, including gravity, light time and the W84 observer position. An initial 8,192 trajectories
per lead were extended to 65,536 to reduce sampling gaps. [Photometry](../scripts/rubin/cosmos_measure.py)
used the archive WCS, zero point, catalogue seeing, quality mask and positive weight requirement.
A Gaussian filter brought the effective width to 2.65 pixels sigma. A broader filter removed the
local background. For each predicted position the comparison was the median flux there in at least
two valid exposures from other nights. Both exposures on a search night had to be usable.

[Scoring](../scripts/rubin/cosmos_score.py) used 20 comparison sets displaced north or south by
6–60 arcsec (8,192 paths each). Standardize each nightly pair by the control median and robust scatter.
Clip each contribution to ±5, sum, divide by the square root of usable nights and standardize against controls.
The exploratory screen required a combined score ≥5 and at least three nights individually ≥2.
No path passed either with or without subtraction. The 245 AU peak was dominated by January residuals
at a position with strongly negative background-filtered flux in both exposures. A displaced control
also scored higher. Two of the 20 displaced sets passed the subtracted screen for 185 AU.
These scores are not significance estimates corrected for multiple trials.

The coverage percentages describe masks and geometry for sampled trajectories only. The Rubin links may
be chance alignments, and a faint or variable source, an incorrect orbit or subtraction losses could also
explain a non-detection. The injection test below, done later the same day, measures how much of this the
screen can rule out.

**Injection completeness, 18 December 2026.** [Protocol](../scripts/rubin/plans/cosmos_injection.md),
[`cosmos_inject.py`](../scripts/rubin/cosmos_inject.py), `injection_<lead>.json` and `injection_report.json` locally.
Each lead got 600 fakes on independent bound orbits from its own fit, with empirical star shapes from the same CCDs,
uniform within ±1 mag of its Rubin magnitude in the searched band. They were scored by the final aligned dense
screen with its saved controls. The code reproduced the saved scores exactly, and linear injection matched a full
re-filtered image to 0.01% of the fake's flux. Every fake had at least three usable nights.

| Lead | Band, Rubin mag | Passed within ±0.25 mag of it | All 600 (±1 mag) | 0.5 mag fainter |
|---|---|---:|---:|---:|
| 315 AU | g 24.25 | 98.2% (167) | 80.8% | 64–75% |
| 245 AU | g 24.64 | 81.1% (127) | 63.5% | 41% |
| 231 AU | i 22.82 | 100% (163) | 100% | 100% |
| 185 AU | i 22.32 | 100% (142) | 99.8% | 100% |

**So the COSMOS non-detections are informative.** A constant-brightness body on any bound orbit from these fits,
as bright as Rubin measured it, would have passed the screen in 81–100% of cases. The i-band 231 and 185 AU leads
lie about a magnitude above the depth where the screen still finds every fake, so a real object matching their
Rubin i detections is effectively excluded. The g-band leads are less certain. Their single Rubin g detections are
at S/N 5.0–5.4, so they are probably biased bright, and completeness falls to 41–75% half a magnitude fainter. The
most likely reading is that all four links joined unrelated alerts. Not covered: brightness variation, or a body
outside the fit's bound orbits.

**Orbit and image audit, 18 December 2026.** A [second Cartesian propagation](../scripts/rubin/cosmos_audit.py)
of the same fitted states with shared ephemerides agreed within 0.000001″. FITS midpoints agreed
within 0.5 ms. The nominal position fell on 46 of 48 selected CCDs. Both 21 February UTC
predictions for 185 AU fell beyond the N5 edge. Across 3,345 reference matches the per-image
median shift relative to Rubin was 0.07–0.12″. [Repeating the screen](../scripts/rubin/cosmos_recenter.py)
with those shifts gave zero passing target paths. Local positions.csv gives one-based FITS
coordinates before adding dx_px and dy_px. [Image overlays](../scripts/rubin/cosmos_locations.py)
include these corrections.

The velocity prior depends on the starting distance. [Refits](../scripts/rubin/cosmos_sensitivity.py)
using 400 instead of 200 AU moved predictions by up to 7.6, 31.9, 19.9 and 4.8″ for
315, 245, 231 and 185 AU respectively. Each alternative had a sampled trajectory within
0.19″ RMS across the 12 epochs. This tests specific alternatives and leaves the full
uncertainty of the four-detection links unresolved.

### Known TNOs from Rubin alone into DECam pixels, 18 December 2026

The positive control the COSMOS check lacked. Can an orbit fitted only to Rubin alerts of a *real* body place it
in 2024–2025 DECam images, and can a blind search of that region find it? [Protocol](../scripts/rubin/plans/known_decam.md)
(frozen before any truth or pixel was fetched), [code](../scripts/rubin/known_decam.py), outputs in
`data/rubin/known_decam/`. Exploratory: the Rubin sky is all development. The user approved the Horizons and DECam
downloads (3 GB cap).

- **Sample:** 97 known objects (a > 30 AU) on ≥ 3 Rubin nights. All 97 three-night fits are bound.
  76 land on public 2024–25 exposures (1,967 exposures). Their JPL Horizons W84 positions were the truth.
- **Criterion 1 (prediction) fails.** The truth is inside the three-night bound region for 1,279 of 1,967
  exposures (65%, threshold 90%). That is 49 of 76 objects at every epoch, 51 at one or more.
  Median miss 158″ (90th percentile 8,575″). With all Rubin nights the misses fall to a median of 59″ (2,129″).
- **Why (exploratory, after the result):** `rubin_backsearch.fit` starts at 200–1600 AU. The velocity prior is
  scaled to the *starting* distance, so for a 40 AU body it is about 11× too tight. The fitted distance still
  came out near the truth. Refitting the same three nights from 30–120 AU starts put every Horizons position
  inside the linear 95% ellipse for 73 of 76 objects, against 43 with the far starts (exposures: 80% against 57%).
  The median miss fell from 185″ to 108″. Of the three left, 2016 AG401 (COSMOS, 403 detections in three nights) has
  χ²/dof 0.79 yet misses by 3.5°: a dense short arc gives a confident wrong orbit. The other two have four detections each.
- **Lesson for the distant search:** scale the velocity prior to the fitted distance, not the start, before
  trusting a region for anything nearer than the start.
- **Our leads are unaffected** ([`prior_refit.py`](../scripts/rubin/prior_refit.py), `data/rubin/prior_refit.json`).
  All five leads' original fits came from the 200 AU start, at or inside their distance, so the prior was at most
  slightly loose. Refitting with the prior scaled to the fitted distance changed distances by ≤ 0.6% and χ² by ≤ 0.1.
  For the four COSMOS leads, ≥ 99.77% of the new bound draws at every one of the 12 exposures fall within 1″ of a
  searched dense draw (centre shifts ≤ 1.8″). For the 534 AU link, 99.93% fall inside the searched hull on 23 May
  2025 and 9 August 2021 (centre shift ≤ 22″ along a 1,450″ strip). No DECam search needs rerunning for this reason.
  The same run fixed a stale `fink_fields` import in `rubin_check.py`.
- **Criterion 2 (blind pixel recovery) also fails.** 43 objects were tested over 67 nights: 253 CCDs, 2.49 GB
  of the 3 GB cap. 29 objects were visible (Horizons position at S/N ≥ 5). The blind search's top candidate
  was the real object for 9 of them (31%, threshold 80%), on 12 nights.

  | Outcome (nights) | Nights | Objects | Median region (arcsec²) | Chance candidates per region |
  |---|---:|---:|---:|---:|
  | Recovered | 12 | 9 | 1,350 | 0.4 |
  | Visible in the region, outranked by other candidates | 23 | 16 | 15,672 | 18.2 |
  | Visible, but outside the predicted region | 9 | 6 | 38,901 | 10.3 |
  | Truth not on the chosen CCDs, or masked | 19 | 14 | 10,148 | 16.7 |
  | On the CCD but below S/N 5 | 4 | 4 | 17,423 | 1.6 |

- **Region size decides it.** Among visible objects inside the region, 8 of 11 nights were recovered when the region
  was under 3,000 arcsec², 3 of 8 at 3,000–10,000 and 1 of 16 above 10,000. In large regions the real object
  passed the same-night and template checks, but tens of single-night residuals outranked it. Only the top 10
  candidates were stored, so its exact rank is unknown on 16 nights. 28 of the 55 failed nights trace back to the
  orbit: the truth was outside the region or off the CCDs it chose. That is mostly the start-distance prior above.
- **What this means for confirming a Rubin link in DECam:** one night of recent DECam, with a static-source veto
  from one shallower template, confirms reliably only when the region is about 3,000 arcsec² or less. Larger regions
  need several nights scored together along each orbit (as in the COSMOS screen), proper image subtraction, or a
  longer Rubin arc first. Our ≥ 180 AU leads were scored with the multi-night screen, which has its own measured
  completeness (see the injection test above).
- **Run 2: prior fixed, 18 December 2026** ([protocol](../scripts/rubin/plans/known_decam_2.md), `known_decam --run 2`,
  `data/rubin/known_decam/v2/`). This run is exploratory, because these objects guided the fix.
  `rubin_backsearch.fit` now refits each start with the prior scaled to its own fitted distance (`scaled=True`). The
  COSMOS scripts pass `scaled=False` so they reproduce what was searched. Nothing else changed.
  - **Prediction now passes:** the truth is inside the bound region for 2,198 of 2,198 exposures (77 objects), with a
    median miss of 77″ (158″ in run 1). The price is honest regions about five times larger: median 85,900 arcsec²
    against 16,400, and a 90th percentile of 6.8 million arcsec² (about 0.5 deg²). Three Rubin nights really do leave this
    much uncertainty for a 40 AU body.
  - **Pixel recovery still fails:** 7 of 14 visible objects (50%). The 3 GB cap allowed 21 of 56 objects, and 20 of
    them overlap run 1 because CCDs already on disk cost nothing. On those 20 the two runs are identical, with 14
    visible and 7 recovered in each. The truth was never outside the region, but it was outranked on 12 nights (ranks 2 to 945 where kept)
    and missing from the chosen CCDs or masked on 7. By region size, 5 of 7 visible nights were recovered under 3,000 arcsec², 3 of 5
    at 3,000–10,000 and 1 of 9 above that.
  - **Conclusion:** the orbit is no longer the bottleneck. A single DECam night with a one-template veto cannot pick a
    real object out of a region larger than about 3,000–10,000 arcsec². For short Rubin arcs, confirmation needs
    several DECam nights scored together along each orbit (the COSMOS screen does this), proper subtraction, or a
    longer Rubin arc to shrink the region first.
- **Two-night linking, 18 December 2026** ([protocol](../scripts/rubin/plans/known_link.md),
  [`known_link.py`](../scripts/rubin/known_link.py), `data/rubin/known_decam/link/`). Exploratory, and no downloads.
  No object had three visible nights on disk, and run 2 regions are too large for the COSMOS screen's dense path bank. So
  each candidate on the newer night is added to the Rubin three-night detections and the orbit refitted. Bound fits
  adding at most χ² 11.83 predict a small ellipse on the other night. A candidate inside it, refitted in turn
  (bound, at most χ² 16.25 added), makes a link, and the lowest-χ² link is the answer. Chance links come from
  shifting the other night's candidates by ±90″.
  - **Criterion missed narrowly:** the best link was correct for 11 of 15 objects visible on two nights (73%,
    threshold 80%). The same 15 objects gave 5 recoveries with a single night (best of either run, any night).
  - **Linking works when both detections survive the screen:** 11 of 12 objects whose true position was kept on
    both nights were linked correctly. Regions reached 185,000 arcsec², where single nights found almost nothing.
    In three of the four failures (2014 WL509, 2015 TP362, 2021 LD56) the single-night screen had dropped the true
    position on one night, through the template veto or S/N below 5 in that exposure. The fourth, 2004 OS15
    (30,000 arcsec², 80 candidates), had a correct link that was not the lowest χ².
  - **Chance:** 0.23 control links per trial and 0.63 false links per object. Both are concentrated in the crowded
    fields: 2004 OS15 had 14 control links in 4 trials and 2010 PU75 had 9 in 4.
  - **Next weak point:** the per-night candidate screen, not the orbit or the linking. Losing the truth on one night
    loses the object. A softer template veto, or proper subtraction, would address that. A third night would separate
    the crowded-field ambiguities, but on-disk data have none, and more downloads need a new approval.
- **Softer template veto, 18 December 2026** ([protocol](../scripts/rubin/plans/known_link_soft.md),
  `known_link --veto soft`, `link_soft/`). The rule was chosen after looking at the failures above, so it is tuned
  on the test set. WL509 and TP362 had been vetoed by template peaks of z 3.0–3.8 under movers of z 9–16. LD56's
  in-radius S/N came from a bright star's wing (z 278, template z 791), not from the object. A template peak now
  vetoes only if its z ≥ max(3, half the candidate's z).
  - **Recovery passes, chance guard fails, so the soft veto is not adopted:** the best link was correct for 13 of
    15 objects (87%). WL509 and TP362 were rescued and LD56 was not, as predicted. But control links rose from
    0.23 to 0.53 per trial (limit 0.47), and false links per object from 0.63 to 1.46. Almost all of the rise is
    2004 OS15: 226 candidates instead of 80 on one night, 29 links, and 40 control links in 4 trials.
  - **Lesson:** a softer screen rescues bright movers but lets through many more faint static sources in crowded
    fields. A third night has to separate them.
- **Three or more nights, 18 December 2026** ([protocol](../scripts/rubin/plans/known_link3.md),
  [`known_link3.py`](../scripts/rubin/known_link3.py), `link3/` and `link3_soft/`). The test covers the 22 known TNOs
  with at least three deep DECam nights. Each got up to two extra nights, with the smallest predicted regions
  first, under a second 2 GB approval: 21 objects fitted, 609 files, 1.86 GB, 4.73 GB in total. Every two-night
  link is extended night by night: the lowest-χ² candidate inside the current orbit's 95% ellipse joins if the
  refit stays bound and within the 99.73% χ² gate. The answer is the track with the most nights.
  Exploratory, because these objects guided the earlier fixes.

  | Screen | Answer correct (visible on ≥ 2 nights) | Correct with ≥ 3 nights (visible on ≥ 3) | Control tracks per trial, any / ≥ 3 nights | Wrong ≥ 3-night tracks |
  |---|---:|---:|---:|---:|
  | Original veto (primary) | **15 of 17 (88%)**, passes | 6 of 9 | 1.08 / **0.005**, passes | 0 |
  | Soft veto (secondary) | 16 of 17 (94%) | 8 of 9 | 1.54 / 0.019 | 1 in 22 objects |

  - **A third night removes chance links.** Two-night control links still come easily in crowded fields: 2011 OA60
    had 135 in its trials. Only 1 of 212 control trials produced a track of three or more nights with the original veto.
    No wrong track of three or more nights appeared for any real object.
  - **Losses:** 2010 PK66 (true position kept on one of two nights) and 2014 WL509 (template veto on three of four
    nights) under the original veto. The soft veto recovers WL509 and raises three-night answers from 6 to 8 of 9.
    With three nights, its extra chance links (0.019 per trial of three or more nights) are cheap.
  - **Conclusion:** Rubin's three-night orbits, refitted with the prior at the fitted distance and linked across
    three or more DECam nights, recover known TNOs reliably. The single-night screen was the bottleneck, and extra
    nights remove it. For new Rubin links, the practical requirement is at least three deep DECam nights in the
    predicted regions.
  - **Changes after freeze:** before any link was scored, the anchor refits and their ellipses were cached across
    the control shifts. This was a speed-only change with identical results, noted beside the hash. Linking took
    about 7 minutes for both screens after the change. A shell quoting slip made one report invocation read the
    original-veto run as the soft one. It was rerun with the right flag, and no outputs were affected.
- **Changes after freeze:** Horizons requests split into 20 epochs (long lists returned HTTP 502). Byte log locked
  across processes so downloads could run in parallel. The 2.7 GB rule applied again to the actual CCDs: 43 of
  55 pixel-set objects in the seeded order. The report counts only downloaded objects. Weight maps renamed to the
  image cache's convention (`weight/<key>_<ccd>_img.fits`), and a crash near CCD edges in `near_max` fixed.
  No scoring rule changed.

## Public Rubin alerts for a distant-object search, 14 December 2026

[Public alerts began in February 2026](https://rubinobservatory.org/for-scientists/resources/early-science). The DP2 detections in Huang's release predate the stream. Rubin [detects at 5 sigma](https://prompt-products.lsst.io/processing/dia/index.html) on difference images and [filters artifacts and low-reliability detections](https://prompt-products.lsst.io/processing/filtering/index.html). Template availability limits coverage. A missing alert does not establish that a visited position was empty.

- [Fink REST](https://doc.lsst.fink-broker.org/services/api/conesearch/) supports unauthenticated object cone queries. Check small regions this way. Object counts are insufficient to measure per-visit completeness.
- [Fink Data Transfer](https://doc.lsst.fink-broker.org/services/data_transfer/) supports historical night ranges, SQL conditions and selected fields. Registration is needed to consume the Kafka topic. For a pilot use a public calibration field, a margin for motion and 1–2 months of data. Keep individual IDs as 64-bit integers, visit, midpoint MJD TAI, coordinates and uncertainties, band, flux and error, reliability, flags and association IDs. Omit cutouts. Never upload local target lists. Keep singletons, ordinary alerts and known-object matches for controls. Deduplicate by diaSourceId. Do not require a solar-system tag.
- [Lasair](https://lasair-lsst.readthedocs.io/en/main/quickstart.html) also retains singletons. Its introductory filter removes them, so omit that condition.

Near opposition Earth's reflex term is about 3548/r arcsec/day for r in AU. At 180–2000 AU this is 19.7–1.8 arcsec/day. Model projected observer motion rather than enforcing those speeds everywhere. For a pilot compare known moving sources against independent ephemerides, measure accidental links with scrambled dates and check predictions on withheld nights. Test distant sensitivity separately by injecting artificial tracks into the catalogue. Catalogue injections alone cannot measure losses upstream of alert issuance.

Local feasibility check only. Used five published DP2 positions of the doubtful ~198 AU lead. Fitted tangent-plane position, constant angular velocity and inverse distance against Earth's projected barycentric position (Astropy builtin, weights 1/sigma²). Approximate distance 197.1 AU. Leaving out each night in turn gave 189.5–199.0 AU and up to 6 arcsec held-out error. This checks the geometry of preselected points, not blind recovery or physical reality. No broker data downloaded, registration submitted or discovery search run.

### Live no-login Fink REST pilot, 14 December 2026

Selected 16 fields with JSON GET queries, one request at a time. Timings include connection setup when needed and response body transfer, excluding JSON parsing. Sizes are compressed body bytes. The local scripts and logs are in `data/rubin/fink_pilot/`. Run `.venv/bin/python -B data/rubin/fink_pilot/compare.py` to recheck saved responses offline. No pixel data or local target lists were used.

| Centre (deg) | Radius | Cone object rows | Seconds | Bytes |
|---|---:|---:|---:|---:|
| COSMOS 150.1, +2.2 | 5′ | 646 | 0.99 (repeats 0.62, 0.67) | 68,756 |
| COSMOS | 10′ | 2,598 | 2.18 | 276,411 |
| COSMOS | 15′ | 5,864 | 3.65 | 628,036 |
| 180, 0 | 30′ | 0 | 0.48 | 2 |
| 330, −12.4 | 15′ | 231 | 1.09 (repeat 0.51) | 22,745 |
| 330, −12.4 | 30′ | 925 | 2.31 | 91,427 |

The two populated widest cones had distinct source IDs, timestamps, visit IDs, positions, uncertainties, band and flux measurements throughout. Each larger cone contained all the objects of the smaller cones checked. All 925 southern rows had ssObjectId zero. The southern cone had 480 positive rows labelled nDiaSources=1, including 84 with reported S/N from 5 to below 6. Its 20 represented visits fell on June 25 and 29, July 6, 10 and 13, October 29 and November 14. That first 18-day span is useful for tests. These are dates represented in results, not a complete visit inventory. COSMOS had 4,389 positive rows labelled as singletons, 4,333 from December 2025 or January 2026. Fink includes early data here. Do not extrapolate that density to the public survey.

The [cone endpoint](https://doc.lsst.fink-broker.org/services/api/conesearch/) returns one row per object. For all 114 objects inside 2′ of the COSMOS centre, two /sources calls returned 951 distinct measurements in 5.28 s. Only 92 of 114 counts matched nDiaSources, and five of 86 nominal singletons had multiple measurements. In the southern field, /sources returned 158 measurements for 100 objects in 3.99 s, with 94 counts matching. Neither comparison proves completeness. A March–April COSMOS query with kind=across required f:firstDiaSourceMjdTaiFink and only 2 of 32 returned timestamps were inside the requested interval. Fetch histories and filter individual times locally. Do not discard objects based on association count alone.

Use REST for bounded follow-up and coverage tests. For broad linking prefer individual alert export and verify known-source recovery first. No blind linking, detector tuning or discovery run was attempted.

### Rubin catalogue prototype protocol, 14 December 2026

Exploratory software experiment only. No image detection, DECam validation, tuning on this field, or blind discovery. Use positive measurements in the 30′ southern cone with source histories already held for matching IDs. Fit on June 25–July 13 only. Require at least four separate early nights, then independently predict October 29 and November 14. Count clean recovery only when every assigned detection belongs to the same injected track. Report early, at least one late match, both late matches, distance errors and historical pointing error against synthetic truth. Report non-injected and mixed links. Run 100 whole-night shuffles of the background and report any untouched-background links as unverified.

Fixed seed 20261214. At 180, 250, 500, 1000 and 2000 AU inject 600 tracks each in small mixed batches, one supplied detection per night. Also test loss of one early and one late detection, and report three early nights as outside the algorithm's scope. Use bound two-body motion and projected observer positions with 0.12″ independent noise per axis. Restrict starts so the test measures linkage when positions are supplied. No assumption of actual chip coverage or detection probability. No flux selection on injected rows or magnitude/depth claim. This is a diagnostic, with no promotion decision.

### Rubin catalogue prototype results, 14 December 2026

The pilot uses 619 positive, unique source rows (85, 77, 83, 84, 70, 111, 109 by night) from south330wide.json plus the available south330hist.json histories. The histories cover only 100 objects. No new data were requested. The trials reused this sparse background, so they do not establish a survey false-alarm rate.

The [linker](../scripts/rubin/rubin_link.py) proposes four-night combinations using the projected Earth displacement between the outer two detections. It fits tangent-plane position, transverse velocity and inverse distance with a velocity prior. Uncertainty padding at the distance boundaries lets borderline orbits through. It checks the fifth early night where available, then uses the early covariance to gate each later night independently before a joint refit. Matches compete by night count then fit residual. There is no label, orbit or flux input from the simulator to the fit. The catalogue implementation requires explicit CPU selection.

The [simulator](../scripts/rubin/rubin_pilot.py) integrates separate heliocentric two-body trajectories at actual visit times, using one representative visit per night and a geocentric observer. It places 20 tracks per batch, four at each distance. The first attempt stopped when 180 AU tracks left the cone. Final starts use a 5′ disc offset by half the expected reflex displacement, keeping the track inside the 30′ cone. Distance is defined at the starting epoch. This tests supplied astrometry with no light-time, topocentric offset, pixel response, flux limit or chip gaps. Velocities cover a range of bound directions and speeds, not a population model.

| AU | Early / 600 | At least one late / 600 | Both late / 600 | Four early plus one late, recovered / 600 | Median absolute distance error after late matches, full input | Ten-year error p90, full input |
|---:|---:|---:|---:|---:|---:|---:|
| 180 | 600 | 600 | 598 | 598 | 0.060% | 98″ |
| 250 | 600 | 600 | 600 | 598 | 0.097% | 92″ |
| 500 | 600 | 600 | 600 | 598 | 0.176% | 81″ |
| 1,000 | 600 | 600 | 600 | 600 | 0.389% | 88″ |
| 2,000 | 600 | 600 | 599 | 600 | 0.673% | 77″ |

All seven detections supplied gave 3,000 clean links with at least one later match and 2,997 with both. Median absolute fractional distance error improved from 1.475% to 0.168%. With one random early and one random late measurement removed, 2,998 linked early and 2,994 had a clean late match. Three links mixed unrelated measurements in that test. No link appeared on the unmodified background or in 100 permutations of whole nights reassigned to median observation times. These controls reuse the same sky and omit the population of unobserved contaminants.

The nominal ten-year forecast uses solar acceleration at the initial position and zero radial speed. Against integrated truth, median and 90th percentile offsets among clean recoveries were 38.5″ and 87.4″ with all detections supplied, rising to 139″ and 478″ with two removed. Maximum offsets were 497″ and 2,416″. A point prediction by itself is unsafe for selecting archival CCDs. The [local pointing exporter](../scripts/rubin/rubin_plan.py) includes a model spread from bound state draws with sampled radial velocity. Its spread has no calibrated coverage guarantee. The unmodified pilot produced an empty plan. No DECam images were queried or checked.

Additional [stress tests](../scripts/rubin/rubin_stress.py) used the same linker and 3,000 fresh tracks per condition. With independent 70% per-night retention, 1,517 met the minimum cadence and 1,515 linked cleanly (50.5% overall, three mixed links). With all nights supplied and 0.25″ noise per axis, 2,769 linked cleanly (92.3%, two mixed links). These are imposed scenarios. Rubin's actual per-night retention is unknown. Three early detections cannot seed this version. Improving sparse-night recovery and measuring contamination against more complete alert histories are the priorities before any survey use.

Offline commands from project root, with the downloaded pilot files in place:

```sh
.venv/bin/python -B -m unittest scripts.rubin.test_rubin_link
.venv/bin/python -B -m scripts.rubin.rubin_pilot --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_stress --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_plan --device cpu --mjd-tai 57564.91
```

Local outputs are under `data/rubin/fink_pilot/simulation/` and `data/rubin/fink_pilot/pointings.json`. The example date is a synthetic forecast epoch. Pass repeated --mjd-tai options for known exposure epochs. Only the downloaded seven-night field is wired into this prototype. It has no production approval or DECam validation status.

### Three-night experiment protocol, 14 December 2026

Use the first 100 entries of the local known-body recall list and five additional distant designations queried through Fink. Verify positive SSO alerts within 1″ of JPL Horizons for X05 at TAI midpoints converted to UTC. Mix their astrometry into local cone rows, remove IDs from selection features, and use the first three distinct nights as seeds and the fourth, if available, as a holdout. One clean link requires exclusively the object's verified detections. Report all eligible targets, including misses. Check the default 180–2,000 AU band separately from a 25–180 AU comparison band for nearer objects. A known-object exercise using targeted cutouts cannot measure survey completeness.

Compare three and four nights on the same synthetic tracks with the existing 70% retention mask, fixed seed, and the same later-night rule. Also test exactly three early nights and randomize night assignments on the larger cone. No production run, tuning on these data or DECam validation.

### Three-night results, 14 December 2026

The [linker](../scripts/rubin/rubin_link.py) brackets three nights by the outer pair, predicts the middle observation using projected Earth motion, then checks the fit and extends it to other early nights. A sparse spatial index limits pair construction. The [pointing tool](../scripts/rubin/rubin_plan.py) defaults to three early nights and still requires a later match. Use `--min-nights 4` for the older rule. The library keeps four as its default for existing benchmarks. The nearer comparison band is opt-in only.

**Known bodies.** The [Fink SSO service](https://doc.lsst.fink-broker.org/services/api/solar_system/) returned 100 alerts for 14 of 105 queried designations. These are 100 entries in the local Huang recall table plus 2018 AG37, 2018 VG18, 2015 TG387, 2017 OF201 and 2023 KQ14. Some numeric and compound names required a provisional designation retry. Empty results do not mean a body was in the footprint. All 100 positions matched [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) within 0.272″. Two bodies had fewer than three nights. The remaining twelve were all at 36.4–89.8 AU, so none tests sensitivity beyond 180 AU. The default distant band accepted none of the twelve.

The 20 surrounding cone responses contained 21,101 rows before deduplication and date cuts. No known target source ID appeared in its corresponding cone queries. The test merges actual Fink SSO astrometry into the cone background and gives the linker only positions, times, observer vectors and opaque IDs. It uses targeted sky regions and dates chosen by the known observations. This tests association given detections, not blind retrieval. The fourth night is independent of the initial fit but its field is centred using known coverage.

| Known object | JPL AU | Three-night estimate in 25–180 AU comparison | Fourth night |
|---|---:|---:|---|
| Gonggong | 89.81 | 90.38 | matched |
| Ritona | 40.58 | missed | missed |
| 2016 NY210 | 45.18 | 45.40 | unavailable |
| 2014 OE394 | 46.21 | 47.59 | unavailable |
| 2008 OG19 | 39.45 | 39.37 | matched |
| 2011 OA60 | 36.40 | 36.54 | matched |
| 2014 JR80 | 40.36 | 41.01 | unavailable |
| 2003 QX113 | 60.86 | 61.10 | matched |
| 2010 OE153 | 39.60 | 39.99 | matched |
| 2022 QF261 | 59.24 | 59.28 | unavailable |
| 2014 LR28 | 46.29 | 46.38 | matched |
| 2014 MA70 | 41.36 | 41.46 | matched |

Median absolute fractional error was 0.40% among 11 recovered targets. There were 26 additional comparison seeds, none with a fourth match. The missed Ritona combinations all reached the fit. Their slow initial displacement set the velocity prior as if the object were at about 101 AU. The fitted distances were 41.0–41.3 AU but the penalized scores were 15.16–15.55 against a limit of 12. This post-run diagnosis did not change the cuts.

**Distant controls.** The 2°-radius cone at (330°, −12.4°) returned 23,729 rows. Ten shuffles of 14,985 positive rows from the seven pilot dates produced two three-night seeds and zero later matches. These reuse the same field and cannot establish a survey false-positive rate. No unshuffled wide discovery search was run.

**Paired simulation.** On the original pilot background with the same random 70% retention masks and 3,000 objects at 180–2,000 AU, three nights gave 2,316 clean later matches out of 2,321 eligible, versus 1,515 of 1,517 eligible with four nights. Total recovery rose from 50.5% to 77.2%. Mixed links with a later match rose from three to four. Equal cuts do not establish equal false-alarm rates. Exactly three early detections plus both late detections gave 2,996 clean recoveries with at least one later match (600, 600, 599, 600, 597 in increasing distance order), with one mixed later match. Synthetic tests assume the measurements reached the catalogue.

Run locally with the snapshots in place:

```sh
.venv/bin/python -B -m unittest scripts.rubin.test_rubin_link
.venv/bin/python -B -m scripts.rubin.rubin_known --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_three --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_plan --device cpu --min-nights 3 --mjd-tai 57564.91
```

Local results are `data/rubin/rubin_known/report.json` and `data/rubin/fink_pilot/simulation/three.json`. Public telemetry, Horizons output and one-off fetch scripts stay under `data/rubin/rubin_known/`. This is a catalogue experiment with no DECam validation or production approval.

### Fink historical export access, 14 December 2026

The [nightly merge](https://github.com/astrolabsoftware/fink-broker/blob/322b79f1356f4b152d438cb77c521bf06d478c84/bin/rubin/merge.py) appends nightly science rows. The [transfer job](https://github.com/astrolabsoftware/lsst.fink-portal.org/blob/41187988db5dbc7ce1447326d415ce8796d6777c/assets/spark_lsst_transfer.py#L491-L666) reads available partitions and sends selected rows to Kafka. I found no default object grouping, minimum detection count or requirement for an SSO association. Missing partitions, upstream alert losses and optional filters can still remove measurements. Use diaSourceId as an exact 64-bit key, sort by midpointMjdTai, and link across different diaObjectIds. Zero or absent ssObjectId alone does not establish motion or novelty.

The [official form](https://forms.gle/2td4jysT4e9pkf889) asks for name, email, institution and service. Select Data Transfer service. Fink sends credential instructions. After local registration with [fink-client](https://doc.lsst.fink-broker.org/services/fink_client/), use the [transfer portal](https://lsst.fink-portal.org/download). [Transfer instructions](https://doc.lsst.fink-broker.org/services/data_transfer/) specify up to seven days of Kafka retention for a submitted job. No registration or transfer was submitted.

[Draft pilot YAML](fink-gonggong.yml) follows the [portal configuration format](https://github.com/astrolabsoftware/lsst.fink-portal.org/blob/41187988db5dbc7ce1447326d415ce8796d6777c/apps/datatransfer.py#L998-L1013). Its sky and date cuts were checked locally on the existing REST snapshot. Compare source IDs per observing night against the following subsets. The square export may include additional detections.

| Visit date | Gonggong SSO alerts | Ordinary cone rows with ssObjectId zero |
|---|---:|---:|
| 2026-06-25 | 2 | 74 |
| 2026-06-29 | 2 | 87 |
| 2026-07-06 | 1 | 159 |
| 2026-07-10 | 2 | 131 |

All 15 requested fields were present in both REST samples. The first end-to-end bulk test is the pilot below. Even exact agreement on these 458 IDs checks two separate properties. To confirm the same unassociated mover on multiple nights, match a subsequently identified body to alerts originally lacking an SSO association via independent ephemerides. A [community report](https://www.rubin.community/t/independent-mvp-for-associating-unlinked-alerts-with-known-sso-orbits/12294) provides precedent for retrospective association.

### First bulk export: the Gonggong pilot, 17 December 2026

Fink Data Transfer access arrived on 17 December. `fink-client` 12.3.0 is in `.venv`, and its command is now `finkctl` (`finkctl auth register`, `finkctl transfer`). Credentials are in `~/.finkclient/`, entered by the user. The pilot YAML above was uploaded unchanged to the portal (batch 886, topic `ftransfer_lsst_2026-12-17_576098`). The portal's estimate of 3.4 M alerts and 0.28 GB ignores custom SQL cuts. The Spark job took about a minute, and `finkctl transfer` read all 10 partitions to zero lag. The result is **2,406 rows, 324 KB** of parquet in `data/rubin/fink_transfer/gonggong/`.

- **Every REST row is there.** All 458 REST source IDs (7 Gonggong SSO alerts plus 451 cone rows with ssObjectId zero, negatives included) are in the export, on every one of the four nights. All 14 compared fields agree. Fluxes, S/N and reliability match to float32 precision, and raErr/decErr match within 1e-10° (REST rounds them).
- **The export is clean.** There are no duplicate diaSourceIds, and no rows fall outside the box or the dates. The rows come from 21 visits on the same four nights REST showed (25 and 29 June, 6 and 10 July).
- **It holds far more than REST.** Per night it has 530–677 rows, against 76–160 REST rows. The REST cone returns one row per object, while the export returns every source. 1,460 rows are positive with no ssObjectId, 895 of them below S/N 10. 660 rows from 202 known solar-system objects have diaObjectId 0. Keep that in mind when grouping by diaObjectId.

This checks that the export is complete against REST in one field. It doesn't show that Fink holds every Rubin detection. To recheck offline: `.venv/bin/python -B data/rubin/fink_transfer/gonggong/compare.py` (writes `compare.json`). The next step is a wide export, which needs its own download approval.

### Wide export, 17 December 2026

Approved by the user with a 5 GB cap and run the same day. The plan below is unchanged, followed by the results.

**Take the whole survey, not an ecliptic band.** [Fink statistics](https://lsst.fink-portal.org/stats) list 18,100,401 alerts over 157 nights, from 25 October 2025 to 17 December 2026. The pilot used 135 bytes per row including file overhead. Twelve flag columns will add a little, so the whole survey should come to about 2.5–3.5 GB. That is little enough to skip a sky cut. A cut would need trigonometry in the portal's SQL, which hasn't been tested, and it would assume where distant objects are. Sky regions get chosen locally instead.

| Job | Config | Nights | Alerts | Expected size |
|---|---|---|---|---|
| a | [fink-wide-a.yml](fink-wide-a.yml) | 1 Oct – 17 Dec 2026 | 1.72 M | 0.25–0.35 GB |
| b | [fink-wide-b.yml](fink-wide-b.yml) | 1 Mar – 31 Jul 2026 | 5.95 M | 0.8–1.1 GB |
| c | [fink-wide-c.yml](fink-wide-c.yml) | 25 Oct 2025 – 28 Feb 2026 | 10.43 M | 1.4–1.9 GB |

- **Fields:** the 15 pilot fields plus `extendedness`, `trailLength`, `isDipole`, `glint_trail`, `centroid_flag`, `psfFlux_flag`, `pixelFlags_edge`, and the cr, saturated, streak, suspect and interpolated `pixelFlags_*Center`. There are no cutouts or histories, and no SQL, Fink filter or catalogue upload. Negatives and known-object rows stay in for controls.
- **Order:** job a runs first. If its bytes per row put the total over the budget, the remaining jobs wait. b and c follow one at a time, which keeps the load on Fink's cluster down. Each topic is downloaded within its 7-day retention.
- **Checks on each job:** unique diaSourceIds, rows per night against the Fink statistics, and nights inside the requested dates. Job b's 25 June to 10 July nights must also contain all 2,406 pilot IDs.
- **Guard:** the download watcher stops at 5 GB in total and keeps 20 GB free. Data goes in `data/rubin/fink_transfer/wide_{a,b,c}/`.
- **Not in this step:** linking. The next linker run reuses the 15 December lessons: a brightness-consistency cut between nights, a requirement of four nights, and shuffled-night controls. Its protocol gets written down before it runs.

**Result: the whole survey is local, 18,100,401 rows in 2.6 GB.**

| Job | Batch, topic | Rows = Fink statistics | Unique diaSourceIds | Bytes per row | Files |
|---|---|---|---|---|---|
| a | 887, `ftransfer_lsst_2026-12-17_641230` | 1,721,256 | all | 145.7 | 17,217 |
| b | 888, `ftransfer_lsst_2026-12-17_492707` | 5,945,358 | all | 143.4 | 59,458 |
| c | 889, `ftransfer_lsst_2026-12-17_192375` | 10,433,787 | 10,432,890 | 145.2 | 104,342 |

- **Row counts:** every job's total matches the Fink statistics exactly, and no rows fall outside the requested dates. `finkctl` read each topic to zero lag.
- **Night labels:** Fink labels a night by roughly the UTC date of the observations, while visit IDs carry Rubin's local day, one day earlier. Per night, job a matches exactly. In job b, 28 nights differ only by where the boundary between adjacent nights falls (for example 12 May: 14,998 = 5,719 + 9,279), and the totals agree.
- **Duplicates:** job c has 897 diaSourceIds that appear twice. Each pair is identical in every column, they come from visits on 19 and 22 February 2026, and Fink's own statistics count them. Deduplicate by diaSourceId.
- **Pilot:** job b contains all 2,406 pilot IDs.
- **File count:** `finkctl` writes one small parquet file per batch, about 181,000 files in all. Merging them would make reading faster.

Recheck offline with `.venv/bin/python -B data/rubin/fink_transfer/check.py wide_b 2026-03-01 2026-07-31 data/rubin/fink_transfer/gonggong/parquet` (likewise `wide_a 2026-10-01 2026-12-17`, `wide_c 2025-10-25 2026-02-28`). Each run writes `check.json`. Fink's nightly statistics as fetched are `stats_2025.json` and `stats_2026.json`. Downloads use `pull.sh <job> <topic>`, which stops at 5 GB for the folder or below 20 GB free disk, and resumes from the last Kafka offset. The topics expire around 24 December 2026.

### Whole-survey linking protocol, 17 December 2026 (frozen; plan `scripts/rubin/plans/survey_2.json`)

**Question.** Can the Rubin alerts in the whole-survey export be linked into objects at 180–2000 AU with few enough chance links that each link is worth a DECam back-search? This is a feasibility test of the method. A discovery claim would need DECam confirmation afterwards.

**What the data allow** (exploratory measurement on the export, 17 December). After removing duplicate diaSourceIds there are 18,099,504 detections on 157 nights. 4.19 M are positive detections whose diaObjectId appears on only one Rubin night (dayObs = floor(MJD − 0.5)). A distant mover makes exactly this kind of detection, a new object each night. 2.81 M of them have S/N below 10, and the median density is about 150 per deg² per night (90th percentile 660). Alerts cover 2,128 one-degree cells. 1,174 deg² have at least four nights within 20 days, and 1,029 deg² of that lies within 10° of the ecliptic. Known solar-system objects make up 1.32 M rows, with diaObjectId 0. Rubin's `ssObjectId` is the packed provisional designation as 8 ASCII bytes (Gonggong is `K07O10R`). 781 known objects slower than 60″/day have at least four nights within 20 days.

**Sky split, fixed now by rule and seed, before any linking.** The sky is divided into one-degree cells (by integer RA and Dec).
- **Development:** cells whose centre lies within 2.5° of any of the 43 `fink_fields.py` cone centres used on 15 December, or within 1.5° of the 30′ southern field (330°, −12.4°) or the Gonggong pilot box (338.15°, −10°). 361 deg² of cells, of which 252 deg² have at least four nights within 20 days. Development sky may be looked at freely. It never counts towards a pass.
- **Validation and evaluation:** all other cells, split into 36 ten-degree RA strips. `numpy.random.default_rng(20261217).permutation(36)[:18]` picks the validation strips (RA/10 = 6, 7, 9, 10, 12, 14, 17, 19, 20, 21, 22, 26, 29, 30, 31, 32, 33, 34). The rest are evaluation. Validation has 574 deg² with at least four nights within 20 days, evaluation 348 deg². The imbalance comes from the seed and stays.

**Pipeline** (Metal GPU, `--device metal`; `--device cpu` runs the original `rubin_link` and gives the same links):
1. **Input detections.** Keep detections that are positive, have ssObjectId 0, belong to a diaObjectId seen on one Rubin night only, and have none of `pixelFlags_crCenter`, `pixelFlags_saturatedCenter`, `pixelFlags_streakCenter`, `pixelFlags_suspectCenter`, `centroid_flag`, `psfFlux_flag` or `glint_trail` set. There is no S/N, reliability or extendedness cut, but these columns are reported for every link.
2. **Patches.** Tangent-plane patches 4° square, overlapping by 0.5°. Within each patch, `fink_fields.windows` (up to six early nights within 20 days, later nights within 150 days) and the linker run in the 180–2000 AU band. The linker is [`rubin_link_gpu.link`](../scripts/rubin/rubin_link_gpu.py), which must give exactly the links of `rubin_link.link` (see the development log below). **The primary result needs four nights.** Three-night links are reported separately as exploratory only. Links from all patches are merged by shared diaSourceIds, keeping the longer link and then the lower χ².
3. **Brightness rule** (new). Fluxes are converted to r-equivalent magnitudes (31.4 − 2.5 log₁₀ flux in nJy) with fixed colours g−r 0.70, r−i 0.30, i−z 0.10, z−y 0.05. Detections in u are dropped. Each magnitude error comes from psfFluxErr with 0.15 mag added in quadrature for colour spread and rotation. A link is rejected if the χ² of its magnitudes about their weighted mean has p < 0.001.

**Checks, run the same way on validation and then on evaluation sky:**
- **Injections.** At 180, 250, 500, 1000 and 2000 AU, 600 bound objects per distance per split, each with gravity and light-time (`common.orbits.integrate_gravity`, X05 site positions). Each object starts at a random point in a random cell of the split, chosen with weight proportional to area, at the time of a random visit that covers that cell. Its velocity is uniform within the bound velocity ball. It is placed at the real times of visits within 160 days and 5°. It counts as covered by a visit when its position falls in a cell where that visit has at least one detection and the cell belongs to the split. Each covered visit keeps it with probability 0.7. It must also reach S/N ≥ 5 in that visit, Rubin's alert threshold. Astrometric noise per axis is the visit's median (position error × S/N) divided by the object's S/N. Magnitudes are r 22.5–24.5, uniform, with the colours above plus a Gaussian colour spread of 0.1 mag per band. The flux error is the visit's median flux error. Injected rows go into the real input as ordinary detections with opaque IDs. Seeds come from `numpy.random.SeedSequence([20261217, split, distance])` (never Python `hash()`). This tests linking given detections, not Rubin's detection efficiency or depth.
- **Night shuffles.** 20 whole-night shuffles per patch and night count, as in `fink_fields.shuffled`, with seeds from `SeedSequence([20261217, split, 99, patch, nights])`. Before 17 December the code fixed the split at 0. That gave the same seeds on development sky and is now corrected for the other splits.
- **Negative detections.** The negative one-night detections, sign-flipped, go through the identical pipeline. They are a real artifact population with no movers in it.
- **Known TNOs.** Rubin detections whose `ssObjectId` decodes to a provisional designation listed in `data/surveys/decam-tno-candidates/known_bodies_recall.csv` with a > 30 AU (1,942 listed objects have a provisional designation; the 48 listed by name only are left out). They are put back into the input with their labels removed and linked in the 25–180 AU comparison band (`near=True`). Only patches that hold such detections are run. Their real photometry tests the brightness rule on real colours and rotation. No network query is needed.

**Pass criteria.** All must hold on validation, then on evaluation:
1. Among injected objects with at least four supplied nights inside one 20-day window, at least 90% are recovered as clean links at every distance. Mixed links are at most 2% of recovered links.
2. The brightness rule keeps at least 95% of clean injected links and at least 90% of clean known-TNO links.
3. After the brightness rule, the mean shuffled-control link rate is at most 0.5 per 1,000 deg² of searched sky. The negative-detection run gives at most 0.5 links per 1,000 deg², also after the brightness rule.
4. At least 80% of known TNOs with at least four nights inside one 20-day window are recovered as clean links.
5. Every patch completes. A crash or a missing patch is a failure, not a retry with new settings.

**Definitions used by the scorer** (`survey_link verdict`):
- All criteria use four-night links after merging overlapping patches.
- A clean link holds detections of one injected or known object only. A mixed link holds detections of more than one object, or of an object and real alerts. Criterion 1's mixed fraction is mixed links divided by clean plus mixed links. Criterion 2 pools all distances.
- Searched sky is the cos(Dec)-weighted area of the split's one-degree cells where the visit footprints give at least four nights inside one 20-day window. That is 252 deg² for development, 574 for validation and 348 for evaluation.
- The shuffle rate is the mean over the 20 shuffles of the links kept by the brightness rule, summed over patches without merging. A link seen in two overlapping patches is therefore counted twice, which is the stricter reading.

**Order.**
- **Development:** only on development sky. It builds the patch runner, the injector and the brightness rule, measures runtime, and may change code and the values above. Every change is recorded here with its reason.
- **Freeze:** after development, the plan, code hashes, input-file checksums and criteria are frozen in a plan file. The user reviews and approves the freeze.
- **Validation, then evaluation:** each runs once, through `survey_link run --plan`, with its pass or fail recorded as is. That command checks every frozen hash, runs the parity gate, runs the plain (with shuffles), negative, injection and known-TNO steps, locks each finished step and writes the verdict. Evaluation runs only after a validation pass. Links made only of real detections, from every step but the negative run, are written to `<split>/sealed/` and reported nowhere else, not even as counts. Nobody looks at them until evaluation has passed, or the attempt has failed and been reported.
- **Production:** only after both pass, and only with the user's approval. It links the whole export, development sky included. Each surviving link goes to the existing DECam back-search (`rubin_backsearch.py`, `rubin_check.py`, `rubin_epoch.py`). Any DECam download there needs its own approval.

**Limits.** Injections place detections into real catalogues at real times, so they test linking and chance links but not Rubin's completeness. A pass says the method is workable on this export, not that Rubin would detect a given object. Areas with fewer than four nights inside 20 days, about 950 deg², can only be searched with three-night links, which on 15 December matched the chance rate.

### Freeze plan, 17 December 2026 (frozen as `survey_2.json` at 22:31 CET)

First frozen as `scripts/rubin/plans/survey_1.json` at 2026-12-17T22:27:41+0100, after the user's approval. Then frozen as `scripts/rubin/plans/survey_2.json` at 22:31:54, with the gate fix described below. Compared with `survey_1.json`, only the hash of `survey_link.py`, the protocol heading (which names the plan) and the case count in the rules changed. Every input, setting, criterion, area and patch list is the same. It covers 159 validation patches (573.5 deg² searched) and 114 evaluation patches (348.2 deg²). **`survey_1.json` never ran.** Its parity gate required exactly 26 parity cases, but the parity script has 28. My miscount was in the gate and in the plan's rules text. On its only validation attempt, which ended at 22:30 (log in `validation_run_survey_1.log`), parity reported all 28 cases identical and the gate stopped the run before any validation step. No validation sky was linked or looked at, and `validation/` was never created. With the user's approval, the gate was fixed to require exactly 28 identical cases (`PARITY_CASES`), and the plan was frozen again as `survey_2.json`. Nothing else changed. `survey_1.json` is kept as it was.

`survey_link freeze` writes `scripts/rubin/plans/survey_1.json`. It holds:
- **Code (SHA-256):** `survey_link.py`, `rubin_link.py`, `rubin_link_gpu.py`, `rubin_link_metal.metal`, `rubin_link_metal.m`, `fink_fields.py`, `rubin_link_gpu_parity.py`, `test_rubin_link_gpu.py`, `common/orbits.py`, `common/rubin_orbit.py`.
- **Inputs (SHA-256):** `input.parquet`, `visits.json`, `visit_stats.json`, `known_bodies_recall.csv`, and the validation and evaluation patch lists (written at the freeze; metadata only).
- **Export:** a hash over the path and size of every file of the three Fink export folders.
- **Protocol:** a hash of the protocol text above.
- **Settings:** seed, distances, 600 injections per distance, 20 shuffles, four nights primary, Metal device, the criteria, the searched areas, and the rules: the order, the parity gate, sealing, no retries with new settings, and stopping after a validation failure.

Freezing refuses to overwrite a plan and needs the protocol heading marked frozen. `survey_link verify --plan` and every `run --plan` stop on any changed hash. `run --plan` also refuses an unfrozen split, a finished (locked) split, and evaluation without a validation pass. Tests in `test_survey_link.py` cover sealing (real links leave the patch file but still compete when links are merged), refusal of unfrozen sky, hash changes, locking and order.

**Dry run of the scorer on development sky** (`survey_link verdict --split development`, `development/verdict_dry_run.json`): all five criteria pass.
- Recovery 92.9–96.8% at every distance, 0% mixed.
- Brightness rule kept 100% of injected and known links.
- Shuffles: 0 links per run. Negatives: 0 links.
- Known TNOs: 12 of 13 (92.3%).
- Every patch complete.

**Decisions, made by the user on 17 December 2026.**
- **Astrometric sigma:** keep the fixed 0.14″. The linker is frozen as tested, accepting the risk at 180 AU (92.9% on development against the 90% bar).
- **Criteria:** keep the five pass criteria as drafted.
- **If validation fails:** stop and report. The attempt ends there. A revised method would need new, independent Rubin data, not the evaluation sky.
- **Commit:** make one local commit of the frozen code, docs and plan file at the freeze, without pushing.

### Validation of the whole-survey linker, 17 December 2026: failed (criterion 5)

Run once with `survey_link run --plan scripts/rubin/plans/survey_2.json --split validation`. One worker.
- The parity gate passed: 28 of 28 cases identical, and the GPU tests passed.
- The plain run with 20 shuffles and the negative run finished on all 159 patches.
- The injection step finished 5 patches, then did not complete patch 382 (RA 59.1°, Dec −49.8°). It ran about 17 minutes there without progress, while its memory grew from 1.5 to 2.4 GB. The plain run of the same patch took 6 s.

**Verdict: failed on criterion 5 (every patch completes).** The user decided to stop the run at that point, before any further result was seen. The known-TNO step never ran, and recovery, brightness and known-TNO recovery were not measured. As decided at the freeze, the attempt stops here. A revised method would need new, independent Rubin data, not the evaluation sky. Real-detection links from the completed steps stay sealed in `validation/sealed/` and were not opened. Validation sky was later retired to development (see "Deep-drilling fields after survey_2"). The run log is `data/rubin/survey_link/validation_run.log`.

**Likely cause** (from metadata only: patch position, visit counts and timings; no validation link was looked at):
- Patch 382 is a Rubin deep-drilling field, with up to 96 visits on one night (median 2).
- An injected object there leaves dozens of detections per night, while `rubin_link` assumes about one per night.
- Each later night then offers many matches, and the linker refits every combination across up to about 20 later nights.

The CPU linker does the same, so this is a property of the frozen method, not of the Metal port. Development sky had no deep-drilling field, and the synthetic timing patches had no movers in them, so development never exercised it.

**For a next attempt** (on new data):
- Merge an object's detections within a night into one tracklet, or cap the matches per night, before linking.
- Include a deep-drilling field among the development patches, with injected objects.

### Deep-drilling fields after survey_2, 17 December 2026 (exploratory)

Done after the failed validation had been reported, from metadata only: visit times, footprints and observer positions. Patch positions are random and movers are synthetic. No real detection of validation or evaluation sky was linked, and `validation/sealed/` was not opened. Nothing here counts towards a pass, and survey_2 stays closed.

**Where it bites.** By the most visits on one night in any one-degree cell within 2° of a patch centre (`visits.json`):
- Development: highest 29 (patches 1516, 1413, 1515 and 1517 around RA 346–353°, Dec −8° to −11°), so development never tested a deep field.
- Validation: COSMOS (1768, 1767, 1665; up to 361), EDFS (450, 382, 383, 451; 96–178), 11 patches at 10 or more.
- Evaluation: COSMOS (1768, 1665), EDFS (450, 382, 381), a field near RA 187°, Dec +6° to +10° (1984, 1882, 1881; 140), 21 patches at 10 or more.

Patches are split by cell, so 382 and 1768 each have cells in validation and evaluation. Validation would have reached COSMOS after 382, and evaluation has the same fields. Any next method has to handle them.

**Cause, from the code.** `rubin_link.link` tries every combination of matches on the later nights: (matches + 1) options per night, multiplied over up to 6 later nights. The Metal `_best_late` ranks combinations, but above 4 M it falls back to the plain loop. One synthetic mover in patch 382 leaves up to 78 detections on one night. That is about 79⁶ ≈ 2×10¹¹ fits per seed, and each seed is also found once per choice of early-night detection.

**A fix: merge each night's repeats before linking** ([`night_merge.py`](../scripts/rubin/night_merge.py)). Detections of one night from different visits are joined when they lie within 1.5″ + 34″/day × |Δt| of each other (friends of friends; 34″/day is the linker's own 180–2000 AU motion cap). Detections of one visit are never joined. Each group keeps one detection, the one at its median time. `rubin_link.py`, `rubin_link_gpu.py` and `survey_link.py` are unchanged.

**Synthetic test** ([`ddf_bench.py`](../scripts/rubin/ddf_bench.py), `data/rubin/survey_link/ddf_bench/`, Metal). The background is the patch's real candidate times at random positions (as `survey_bench.py`). On top are 4 bound movers each at 180, 500 and 2000 AU, kept at 70% of covering visits, with 0.1″ noise. Four nights:

| Patch | Detections | Most per object per night | Merged | Unmerged |
|---|---|---|---|---|
| 382 (EDFS) | 169,143 | 78 | 2.2 s, 12/12 recovered, 0 mixed, 0 chance | did not finish in 600 s (stopped) |
| 450 (EDFS) | 74,368 | 122 | 1.9 s, 12/12, 0 mixed, 0 chance | not run |
| 1768 (COSMOS) | 1,012,312 | 265 | 17.8 s (13.9 s of it merging), 12/12, 2 mixed, 2 chance | not run |

"Chance" means a four-night link made only of random background. At COSMOS density, random background alone gives chance links with or without merging (1 in the earlier `survey_bench` run at full density). Two such links in one patch would already break criterion 3's 0.5 per 1,000 deg². Deep fields probably need their own handling as well: a stricter fit cut there, or leaving them out of the searched area, decided on development sky.

**Merging changes ordinary sky too.** On the development patches it removes 49% of injected detections (the usual same-night pairs) and 5.5% of real ones. It is therefore a method change, not a speed fix. Recovery, mixing and chance rates must be measured again on development sky before any freeze.

**Path to a new attempt** (the user's decisions at the survey_2 freeze still stand):
1. Development: add `night_merge` to a new runner beside `survey_link.py`. Run it on the old development sky plus the retired validation sky (below), with injections and shuffles, and rerun the development dry run. Done: see "Merged-night development run" below.
2. Data: validation and evaluation need new, independent Rubin alerts, from nights after the current export. That is a new Fink export and needs the user's approval of its scope and size.
3. Freeze a new plan, then validate and evaluate once each, as before.

**Validation sky retired to development** (the user's decision, 17 December 2026, after the survey_2 failure had been reported). The 159 survey_2 validation patches (573.5 deg² searched, `patches_validation.json`) join the 65 development patches as development sky for the next attempt. Their deep fields (COSMOS 1768, 1767, 1665; EDFS 382, 383, 450, 451) serve step 1. Real links may now be formed and looked at there. `validation/` stays as survey_2 left it, the record of that failed attempt. Its `sealed/` folder needs no further protection, but survey_2 is never scored from it. Evaluation sky (114 patches) is unchanged: still unused, and not for the revised method. A new attempt validates and evaluates on new Rubin nights only (step 2).

### Merged-night development run, 17 December 2026 (exploratory)

Step 1 of the path above. [`survey_merge.py`](../scripts/rubin/survey_merge.py) runs survey_link's four steps and five criteria with `night_merge` on every patch: plain with 20 shuffles, negatives, 600 injections per distance and known TNOs. The sky is development plus the retired validation sky: 175 patches, 825.4 deg² searched. The evaluation split is never read. Injections are a fresh draw (seed split 3). Outputs are in `data/rubin/survey_link/merge_dev/` (`verdict_dry_run.json`, `run.log`). Metal, one process.

**Dry run of the five criteria: four pass, recovery fails by two objects.**

| Criterion | Result |
|---|---|
| 1. Recovery and mixing | 180 AU 144/156 (92.3%), 250 AU 166/181 (91.7%), 500 AU 154/171 (90.1%), **1000 AU 149/167 (89.2%)**, 2000 AU 163/178 (91.6%); 0 mixed. Fails: 1000 AU needs 151. |
| 2. Brightness rule | injected 100%, known 95.8% (23 of 24) |
| 3. Chance links | shuffles 0 per run, negatives 0 |
| 4. Known TNOs | 24 of 26 (92.3%); three nights 54 of 59, 3 mixed |
| 5. Every patch completes | yes, all deep fields included |

Real alerts gave 0 four-night links and 91 three-night links. The whole run took about 7 minutes. Linking with injections took 21 s, the deep fields 1.5–3.8 s each. The slowest patch was COSMOS 1768 in the known-TNO step (25–180 AU, 181 s).

**Merging does not change recovery on ordinary sky.** The same injections were run without merging (`survey_merge.py run --no-merge`, `nomerge_dev/`) on 166 patches without deep cadence. Merged and unmerged runs recovered exactly the same objects: 906 at four nights and 1,708 at three, with none gained, none lost and no mixed links. The 1000 AU shortfall therefore does not come from merging. It comes from the six-night early window (below). The first draw on the old development sky gave 94.9% at 1000 AU. On its old-development part, this draw gives 43 of 49.

**Deep cadence reaches neighbouring patches.** Unmerged, patch 1664 (RA 146.8°, Dec −0.8°) hung like 382, its memory growing past 2 GB, and was stopped. Its centre is 4.6° from COSMOS, and no cell within 2° of the centre has 30 visits a night, but its corner does. It is left out of the comparison above. With merging it finished normally.

**Watch: the near-band merge in COSMOS.** At 250″/day the 25–180 AU merge reduced patch 1768 from 461,769 to 184,516 detections. It joins unrelated alerts there, and it gave 5,741 three-night and 15 four-night links. The known-TNO criterion still passed, but a known object passing through COSMOS could be merged into the background.

**S/N-scaled astrometric error: no change.** [`rubin_link_snr.py`](../scripts/rubin/rubin_link_snr.py) is `rubin_link_gpu.link` with a sigma for each detection: max(0.14″, the visit's sigma × S/N / the detection's S/N), for real and injected detections alike. It changes the fit, its χ² cut, and the closed-form χ² used for seed thinning and late-night ranking. All gates are unchanged. With every sigma at 0.14″ its links equal `rubin_link_gpu`'s ([`test_rubin_link_snr.py`](../scripts/rubin/test_rubin_link_snr.py), in the GPU tests). The injection step was rerun with it (`survey_merge.py run --sigma snr`, `merge_snr_dev/`). About 10% of detections (295,042 of 2,815,336) got a sigma above 0.14″. Recovered objects were identical, patch by patch, on all 175 patches: 1,007 at four nights and 1,822 at three, with none gained or lost and no mixed links. The visits' median sigma × S/N is 0.66″, so a typical S/N 5 detection has about 0.13″ per axis, under the 0.14″ already used. The earlier explanation of the misses (0.3″ errors at S/N 5) does not hold for the injections.

**The misses come from the six-night early window.** `fink_fields.windows` (frozen) takes, from each night, the first 6 nights of the patch within 20 days as early nights, and needs 4 of the object's nights among them to seed a four-night link. The eligibility test counts the object's own nights in 20 days. Where the patch has more nights than that, an object's 4 nights can spread over more than 6 patch nights. Of the 77 eligible injected objects missed at four nights (all distances), 66 have at most 3 of their nights in any 6-night early window of their nearest patch. Of 300 recovered objects, 3 do. 76 of the 77 are found as three-night links. A wider early window is a method change, with its own cost and chance rate. It is tried below.

**Wider early window: every night within 20 days** (`survey_merge.py run --window all`, `merge_win_dev/`). `windows_all` puts every night within 20 days of a window's first night into the early window, with no cap of 6. Each window tries only the night subsets that start at its first night (`rubin_link_snr.link(anchored=True)`, sigma 0.14″ for all), so each subset is tried once. Deep fields hold up to 15 patch nights within 20 days, and most patches 9 or fewer. Same injections, merged nights:

| Distance | 180 AU | 250 AU | 500 AU | 1000 AU | 2000 AU |
|---|---|---|---|---|---|
| 6-night window | 144/156 (92.3%) | 166/181 (91.7%) | 154/171 (90.1%) | 149/167 (89.2%) | 163/178 (91.6%) |
| Wider window | 156/156 (100%) | 181/181 (100%) | 171/171 (100%) | 167/167 (100%) | 178/178 (100%) |

Patch by patch, the wider window gains 117 objects at four nights and loses none. Mixed links: 0. Shuffles: 0 links kept per run. Negatives: 0. Real alerts: 1 four-night link and 304 three-night links (91 with six nights). Runtime: plain with 20 shuffles 255 s (100 s before; COSMOS 66 s against 14 s), injections 51 s (21 s).

**Injected objects against known TNOs** (`merge_dev/figures/`). Known-TNO four-night links fit with a median χ²/dof of 0.58 at median S/N 17. Injected links fit with 0.21 at S/N 9. Every link of either kind is under the cut of 4. The difference is not noise: see "Known TNOs against distance" below, where the known objects' own scatter over 20 days matches the injected noise.

**Harder injection set** (`survey_merge.py run --step inj600h`, `fakes600_hard.json`, `score_inj600h.json`). The same objects with what the injections skipped put back:
- Positional noise doubled.
- Detections dropped that Rubin's association (1″ assumed) would have joined to a multi-night diaObject, which the one-night filter then removes. 505 of 31,879 are an object's own detections on different nights within 1″ of each other, nearly all at 1000–2000 AU near their stationary points. 5 lie within 1″ of a real multi-night diaObject.

Four-night recovery among objects still eligible:

| Distance | 180 AU | 250 AU | 500 AU | 1000 AU | 2000 AU |
|---|---|---|---|---|---|
| Eligible before → after | 156 → 156 | 181 → 181 | 171 → 171 | 167 → 163 | 178 → 155 |
| 6-night window | 141 (90.4%) | 163 (90.1%) | 154 (90.1%) | 144 (88.3%) | 144 (92.9%) |
| Wider window | 153 (98.1%) | 178 (98.3%) | 171 (100%) | 162 (99.4%) | 155 (100%) |

One mixed link in each run (0.1%). The brightness rule kept every recovered link. Three objects each at 180 and 250 AU are lost to the doubled noise against the fixed 0.14″. The association rule makes 23 of 178 eligible objects at 2000 AU (13%) and 4 of 167 at 1000 AU unfindable before linking. Criterion 1 does not see that loss, because it counts only eligible objects. It comes from the one-night filter, not the linker.

**Real astrometric scatter, from repeat sources** (development plus retired validation sky). The sources are real multi-night diaObjects that are not solar-system objects and have at least 5 detections. Each detection's offset is taken from its object's mean position, per axis, corrected for the mean's own error and clipped at 5″. 3.2 M detections:

| S/N | 5–6 | 6–8 | 8–12 | 12–20 | 20–40 | 40–100 |
|---|---|---|---|---|---|---|
| Measured rms per axis | 0.198″ | 0.143″ | 0.091″ | 0.068″ | 0.057″ | 0.051″ |
| Injected (visit median 0.66″ / S/N) | about 0.12″ | 0.09″ | 0.066″ | 0.041″ | 0.022″ | 0.01″ |

This scatter is about 1.4–1.6 times the injected noise at S/N 5–12, with a floor near 0.05″ at high S/N. Movers scatter less than these sources (next section), so this is an upper bound. The doubled noise of the harder set is above it at the faint end. At S/N 5–6, real errors (0.2″) exceed the fit's fixed 0.14″. The sample includes variables and some mis-associations, so it is an upper estimate. The `raErr` and `decErr` reported on these rows are far smaller than the scatter and are not usable as given.

**Known TNOs are not a clean noise yardstick.** Their χ²/dof rises with semi-major axis (Spearman 0.48, p = 0.02) but not with arc length (0.04). Their fits use the 25–180 AU settings, and the brightest have the worst fits: 2008 OG19, at S/N 84, has χ²/dof 2.33. Both point to model error and the error floor, not noise. No known object beyond 180 AU is in the export, so the 180–2000 AU linker has no real-object test. Injection realism carries that test.

**Known TNOs against distance, extended to 180–2000 AU** ([`known_trends.py`](../scripts/rubin/known_trends.py), `merge_dev/known_trends.json`, `figures/known_trends.png`). 59 known TNOs with at least 3 nights. Each object's best 20-day window is fitted with the linker's model (no prior, no cuts), giving its distance (29–61 AU) and its scatter about the fit.
- **Astrometry.** The scatter over 20 days, corrected for the 5 fitted parameters, is 1.13 times the injected noise (0.66″ / S/N) at the same S/N (median; middle half 0.81–1.67). It shows no trend with distance (Spearman 0.01). Injected noise is therefore about right for movers, and the doubled noise of the harder set is conservative. The higher χ² of known links in the linker (median 0.58 against 0.21) comes from their longer arcs and the 25–180 AU settings, not from noise. Curvature from solar gravity falls as 1/distance², so it is negligible beyond 180 AU.
- **Motion.** Sky motion × distance is 790, 1,640 and 2,690 ″·AU/day at the 10th, 50th and 90th percentiles. Extended as 1/distance, the median is 9.1″/day at 180 AU, 1.6 at 1000 AU and 0.8 at 2000 AU.
- **Rubin joining nights.** Each known TNO was moved outward by scaling its own sky track by its distance over the new distance, keeping its real detection times. No eligible object (0 of 26) loses eligibility to the 1″ association out to 1000 AU. At 2000 AU, 6 of 26 do (23%). Injections gave 4 of 167 at 1000 AU and 23 of 178 (13%) at 2000 AU.
- **Brightness.** Magnitude scatter beyond the errors (rotation, colour) is 0.05–0.09 (median by H half), below the rule's 0.15, with no trend in H. r − i is 0.10, 0.34 and 0.47 at the 10th, 50th and 90th percentiles (37 objects with both bands, no g detections), against the rule's 0.30 and the injections' spread of 0.1.
- **Size.** At r = 24.5, opposition and albedo 0.3, Rubin single visits reach 1,000 km bodies to about 180 AU, Pluto-sized to 280 AU, Earth-sized to 645 AU and Neptune-sized to 1,270 AU. Beyond about 500 AU the targets are planets, not TNOs. Their colours (methane absorption in i and z for an ice giant) can be far from the TNO colours the brightness rule assumes. The colour tests below explore that possibility.

**Audit rerun, 18 December 2026 (development only).** The fast Metal run in
`data/rubin/survey_link/merge_win_audit_dev/` reproduced the links and shuffle identities in all 772 comparable
patch files (175 each for positives, negatives, standard and harder injections, 72 for known TNOs). The standard
set recovered all 853 eligible objects of 3,000 injected. The harder set recovered **819 of 826** with one mixed
link. The previous summary incorrectly reported 824 of 828. The five development criteria passed. This does
not change the failed survey_2 validation. The development runner now rejects unsupported CPU modes before
loading data and propagates linker errors. `same` checks both file lists, links, shuffle counts and detection IDs.

**Planet-like colours.** [The revised simulation](../scripts/rubin/planet_injections.py) replayed the same
3,000 objects and reproduced all 31,879 original TNO detections. It applies each colour model to every retained
visit opportunity before the S/N 5 threshold, scales noise with that model's S/N and repeats association filtering.
Shared detections use paired noise. The older experiment could only remove TNO detections. It missed 2,625
ice-giant, 803 neutral and 5,029 red detections before association. Its saved results remain available for comparison.
Spectra use 0.05 mag scatter per band. Ice-giant offsets from r in g, i and z are −0.20, +1.13 and +2.16 mag,
uncertain by roughly 0.5 mag. These are exploratory assumptions.

| Model | Detections after association | Eligible of 3,000 | Clean recoveries | Mixed links | Kept by current rule | Kept per band |
|---|---:|---:|---:|---:|---:|---:|
| TNO, harder | 31,369 | 826 | 819 | 1 | 819 | 819 |
| Red | 35,147 | 970 | 964 | 1 | 961 | 964 |
| Neutral | 28,195 | 703 | 695 | 0 | 695 | 695 |
| Ice giant | 12,917 | 78 | 77 | 1 | 13 | 77 |

Ice-giant eligibility rose from 64 to 78. Only 2.6% of simulated ice giants qualified on this sky with these
magnitudes and cadence. The single eligible miss was at 500 AU. The high conditional recovery therefore
does not imply broad survey sensitivity.

**Brightness scan** ([code](../scripts/rubin/brightness_scan.py), `merge_win_audit_dev/brightness_scan.json`).
Each rule uses the same wider-window variant, with one best clean four-night link per eligible recovered object.
Previously the scan counted repeated links, used a six-night three-night-minimum known sample and inferred
four-night negatives from the three-night search. Both negative controls now use their own search.
τ is the allowed scatter about TNO colours. At infinity only within-band scatter matters.

| τ (mag) | 0 (current) | 0.5 | 1 | 2 | ∞ (per band) |
|---|---:|---:|---:|---:|---:|
| Shuffle links per run, 4+ nights | 0 | 0.05 | 0.05 | 0.05 | 0.05 |
| Shuffle links per run, 3+ nights | 165.4 | 220 | 228.75 | 231.75 | 229.25 |
| Negatives kept, 4+ / 3+ nights | 0 / 98 | 0 / 98 | 0 / 98 | 0 / 98 | 0 / 98 |
| Real links, 4+ / 3+ nights | 0 / 169 | 1 / 253 | 1 / 263 | 1 / 266 | 0 / 265 |
| Standard / harder TNOs | 853 / 819 | 853 / 819 | 853 / 819 | 853 / 819 | 853 / 819 |
| Ice giants (77) | 13 | 77 | 77 | 77 | 77 |
| Neutral / red | 695 / 961 | 695 / 964 | 695 / 964 | 695 / 964 | 695 / 964 |
| Known TNOs (26) | 25 | 25 | 25 | 25 | 25 |

The per-band rule kept all recovered planet models. It admitted one four-night shuffle link in 20 runs,
or 0.061 per 1,000 deg², and no four-night negative links. A link with no repeated band passes automatically.

- **The one real four-night link is most likely chance.** It sits in COSMOS (RA 148.5°, Dec +2.55°) at a fitted 243 AU, with χ² 14.4 and 13 merged members. Its two r magnitudes are 0.83 mag apart, and one detection has reliability 0.13. The current rule rejects it (p 0.0003), τ = 0.5–2 keep it just above P_MIN, and the per-band rule rejects it (p 0.0004). It is on development sky, so it is a lead only.

**Wider-window dry run, complete** (`merge_win_dev/verdict_dry_run.json`). All five criteria pass on development sky: recovery 100% at every distance with no mixed links, brightness rule 100% injected and 96.2% known, 0 chance links (shuffles and negatives), known TNOs 26 of 26 (24 of 26 with the six-night window), every patch complete. Real links: 1 four-night (the COSMOS link above, rejected by the brightness rule) and 304 three-night. This is a development dry run, not a validation. Run time: pos 255 s, injections 51 s, and the known step 3,397 s on COSMOS patch 1768 alone (181 s with the six-night window). The COSMOS run shared the machine with other jobs for part of that time.

**GPU chi-square for seed thinning** ([`rubin_chi_gpu.py`](../scripts/rubin/rubin_chi_gpu.py), [`rubin_chi_metal.metal`](../scripts/rubin/rubin_chi_metal.metal), [`chi_parity.py`](../scripts/rubin/chi_parity.py)). A 4-minute profile of COSMOS's known step: 56% in the NumPy χ² that thins seed combinations, 18% in 521,000 seed fits, 16% in neighbour-search packing and pair setup. The thinning now runs on Metal in float32, in a stable form (relative to the first point, shifted by g0 × parallax, explicit residuals). A row is decided on the GPU only if its χ² is more than 1% + 0.05 from the cut and c/pp > 1e-5. Every other row is rechecked by the float64 NumPy code, so the keep/drop decisions are the same. Measured float32 error on 140 million COSMOS rows: at most 0.31% of χ², with no row below c/pp 1e-5. Checks:
- `test_rubin_chi_gpu.py`: χ² within a third of the margin, identical decisions, identical links with sigma per detection.
- Real patches, wider window: identical links and shuffle results on the six slowest pos patches (382, 383, 451, 1665, 1767, 1768), whose times were unchanged (20–85 s; 0.2–2.7 million rows each).
- COSMOS 1768 known step: identical links, **796 s instead of 3,397 s** (8.7 billion rows, 2.7% rechecked on the CPU).

**Fit screen on the GPU** (18 December). On COSMOS, 93% of seed fits failed (858,000 of 927,000 in 3 minutes), almost all on the distance band or velocity cut. The same Metal kernel now also returns each seed's distance (g), its variance, its velocity and the velocity covariance trace. A seed is skipped only when a cut of the exact fit fails by more than 2% of the quantities compared. Every other seed gets the exact float64 fit. Measured on 806,000 COSMOS seeds: 91% skipped, and none of the skipped seeds checked fits exactly. The largest float32 errors were 0.08% (g, relative to g plus its 2.5σ pad), 0.4% (velocity) and 0.58% (χ²), so the χ² margin was raised from 1% to 2%. Batches under 20,000 rows (thinning) or 2,000 seeds (fit screen) stay in NumPy, because a GPU call has a fixed cost. Either path gives the same decisions.

**Full development dry run with the GPU** (`merge_win_gpu_dev`, compared with `survey_merge same`). Every patch of every step gives the same links and shuffle counts as the NumPy run `merge_win_dev`, including the harder set and the three planet colour sets. The verdict passes all five criteria, as before.

| Step | NumPy (s) | GPU (s) |
|---|---|---|
| pos (20 shuffles) | 286 | 256 |
| neg | 1 | 1 |
| inj600 | 51 | 50 |
| known | 3,557 | 828 |
| harder set, ice giant, neutral, red | 52, 30, 47, 51 | 48, 27, 42, 45 |

COSMOS patch 1768 alone: 3,397 s → 780 s. A new 4-minute profile of it: the neighbour search takes 85 s, about half of which is Python building the night grid on every call, plus 35 s of sorting. Then come survey_merge's link de-duplication loop (26 s), the seed loop (20 s) and the remaining exact fits (32 s, mostly seeds the screen can't rule out). Caching each night's grid is the next easy gain. A C++ port of the rest would speed up deep patches by perhaps 3–5× (an estimate from the profile, not measured), but deep-field run time is set by the number of night combinations.

**Ordered neighbour search on the GPU** (18 December, [`rubin_chi_gpu.gpu_balls`](../scripts/rubin/rubin_chi_gpu.py)). The night grids were already cached (0.1 s of 150 s on COSMOS). The cost was the result: 311 million queries found 1.5 billion nearby detections in 150 s. The CPU then checked each against the exact radius in float64 and sorted them all (51 s of the 150 s). A new two-pass kernel counts each query's matches, then writes them already in order. A point within 0.02″ of the radius in float32 comes back flagged, and only those are cut in float64. The results equal `rubin_link_gpu.gpu_balls` (test with points placed exactly on the radius). A full rerun of every development step (`merge_win_gpu_dev`) gave the same links and shuffle counts as the NumPy run on every patch, and the verdict still passes. Known step: 525 s (828 s before this change, 3,557 s with NumPy); COSMOS alone 474 s (780 s, 3,397 s). Other steps: pos 278 s, inj600 57 s, neg 3 s, slightly slower than before only because the golden recording and check shared the machine. The five-criteria run now takes about 14 minutes (19 before, 65 with NumPy).

**Seed pre-check for small batches, and reuse within a window** (18 December, [`rubin_link_snr.py`](../scripts/rubin/rubin_link_snr.py), [`rubin_chi_gpu.py`](../scripts/rubin/rubin_chi_gpu.py)). A new profile of COSMOS's known step (150 s) showed 400,000 exact seed fits (34 s) and the outer-night pair search (22 s) on top. Ordinary shuffle patches spent most of their time in Python overhead across about 140,000 small pair searches.
- **Fit pre-check in float64.** The GPU fit screen only ran on batches of at least 2,000 seeds, and most batches are smaller. Those now get the same pre-check in NumPy float64 (`fit_quantities64`, `surely_unfit(cpu=True)`), with a margin of 1 part in 10⁶ instead of 2%. Every seed that could pass still gets the exact fit.
- **Reuse within a window.** Every subset of nights that starts at the window's first night was searched separately, so the same outer-night pair and the same middle night were searched again for every subset that shared them. `link` now works through the subsets grouped by their outer nights, and `seeds_w` keeps that pair's candidates and each middle night's matches for the group. The seeds are then entered in the original subset order, so ties resolve as before.
- **Checks.** The 10 GPU tests pass. `test_ordered_balls_equal_gpu_balls` took 4 minutes, because its "exactly on the radius" queries used far-off points whose radius covered a whole night. Those queries now use nearby points, and the tests take 3 s. `golden check` gave the same result for every stage call and patch, in 73 s (128 s before). The full rerun of every development step (`merge_win_gpu_dev`) gave the same links and shuffle counts as the NumPy run on every patch, and the verdict still passes all five criteria.

| Step | NumPy (s) | GPU, ordered search (s) | Now (s) |
|---|---|---|---|
| pos (20 shuffles) | 286 | 278 | 178 |
| neg | 1 | 3 | 3 |
| inj600 | 51 | 57 | 48 |
| known | 3,557 | 525 | 200 |
| COSMOS 1768, known | 3,397 | 474 | 163 |
| harder set, ice giant, neutral, red | 52, 30, 47, 51 | 51, 30, 47, 48 | 44, 22, 39, 41 |

The five-criteria run (pos, neg, inj600, known, verdict) now takes about 7 minutes (14 with the ordered search alone, 65 with NumPy). The negative step's 3 s is mostly fixed start-up cost.

**Golden reference set for checking new versions** ([`golden.py`](../scripts/rubin/golden.py), `data/rubin/survey_link/golden/`, read-only with a checksum manifest). The set contains 17 fast cases and one slow case (COSMOS known TNOs). It spans typical, busy and deep-drilling patches across the positive, negative, injection, known-object and original ice-giant runs. For each it holds the patch's exact input rows, the reference output of the NumPy run `merge_win_dev`, and (except COSMOS) sampled calls of each stage with their outputs: night merge, neighbour search, χ² thinning, seed fits, late-night choice, and the seeds whose fit passes. Recording reruns each patch and stops if it differs from the reference.
- **Use:** after a change meant to keep results identical (a speed-up), run `golden check --stages` (8 s; names the stage that changed), then `golden check` (stages plus 16 whole patches, 73 s), then `--slow` to add COSMOS (about 3 min more). The first check, on the current code with the GPU thinning, fit screen and ordered search, gave the same result for every recorded stage call and every patch. Times were measured while another run shared the GPU. The set is 117 MB.
- **Limits:** it covers 17 patches and samples of stage calls. Before a version goes into a frozen plan, still run the full dry run and `survey_merge same` once. A change meant to alter results (brightness rule, window) will differ by design, and still needs the dry run and verdict. If such a change is adopted, record a new golden set: `record` refuses to overwrite the existing one.

Not decided: whether to adopt the wider window, how to keep slow 2000 AU objects through the one-night filter, the near-band merge, the brightness rule's colour allowance (per band looks best so far), and the new Rubin nights for validation and evaluation.

### Whole-survey linking development, 17 December 2026 (exploratory)

All on development sky (65 patches, 252 deg² with four nights in 20 days). Nothing here counts towards a pass. Run with [`survey_link.py`](../scripts/rubin/survey_link.py); outputs in `data/rubin/survey_link/`.

**Real alerts.** Four nights: 0 links, 0 from negative detections, 0 in 20 shuffles. Three nights: 7 links, 1 kept by the brightness rule (534 AU, from 15 December, p = 0.0125). Shuffles give 4.4 three-night links per run, 0.95 after the brightness rule. Negatives give 0.

**Injections** (600 objects per distance, after limiting fake detections to the split's own cells; an earlier run without that limit is in `development/superseded_inj600/`). Recovered as clean four-night links among objects with at least four nights in one 20-day window:

| Distance | 180 AU | 250 AU | 500 AU | 1000 AU | 2000 AU |
|---|---|---|---|---|---|
| Recovered | 170/183 (92.9%) | 148/155 (95.5%) | 152/159 (95.6%) | 167/176 (94.9%) | 149/154 (96.8%) |

0 of 786 recovered links were mixed, and the brightness rule kept all of them. With three nights, about 98–99% are recovered and 3 links are mixed. Most four-night misses are found only as three-night links. They are concentrated at the faintest detections: 411 of 447 missed detections have S/N 5–6, and none of 15 above S/N 12 were missed. The likely cause is the linker's fixed 0.14″ astrometric sigma against about 0.3″ errors at S/N 5. Not changed.

**Known TNOs** (25–180 AU band, 37 patches holding 289 detections of 65 objects). Four nights: 12 of 13 eligible objects recovered as clean links (92.3%), all 12 kept by the brightness rule. The miss is (2014 LV28), a = 68.6 AU, with exactly four nights. Three nights: 27 of 30 (90%), all kept, with 4 mixed links.

**Metal linker.** [`rubin_link_gpu.py`](../scripts/rubin/rubin_link_gpu.py) with [`rubin_link_metal.metal`](../scripts/rubin/rubin_link_metal.metal) and its host [`rubin_link_metal.m`](../scripts/rubin/rubin_link_metal.m). `rubin_link.py` is unchanged. None of these changes alters a link:
- The pair search of the outer nights runs on the GPU in float32 with generous margins. Every candidate pair is then tested again in float64 exactly as `rubin_link.seeds` does.
- The middle-night search (`query_ball_point` in `rubin_link.seeds`) also runs on the GPU. The float64 cut |x − c|² ≤ r² is applied afterwards, and on 100,000 queries, 5,000 of them placed exactly on a point's boundary, the result equalled the KD-tree's.
- Seeds whose least-squares χ² is over 1.01 times `fit`'s cut are dropped, since `fit` would reject them. The χ² is computed in closed form (`seed_chi`): for a fixed inverse distance g, position and velocity separate by axis, so the minimum is A − B²/C from a few centred sums. On 42,003 seeds it agreed with `fit`'s `lstsq` to 5×10⁻⁸ relative, and it never dropped a seed that `fit` accepts. With four nights, each middle night's choices are first thinned on three-night subsets with the same outer points. Such a subset has the same prior and a χ² no larger than the whole seed's, so a subset over the cut rules the seed out.
- A later night is searched only within the disc holding the whole Mahalanobis-16 ellipse, worked out once per visit time. All visits of a night are done in one batch. Detections inside the disc get the original test. Night medians are computed once.
- Late-night combinations (2^L for L late nights with a match) are ranked by closed-form χ² and fitted exactly, largest first and in χ² order, until none left can win. `rubin_link` fits every one. This cut 625,797 fits to 3,995 on the development injections.
- `fit` results are remembered by their exact input: the ids in order and the bytes of every coordinate, time and observer position. An injected object is found again in many night subsets and overlapping windows, and each time refits the same points.
- Searches with fewer than 1,000 queries use `rubin_link`'s own KD-tree calls. A GPU call costs about 0.5 ms, so the tree is faster there. `test_rubin_link_gpu.py` runs both paths.
- In `survey_link.py`, `patch_rows` reads only the one-degree cells that can reach the patch before its unchanged separation test. On 182 patch centres, including the 30 densest and both polar extremes, it selected the same rows. Selecting all 3,394 centres from the 18.1 M rows took 6 s instead of 167 s.

No Metal GPU, or a shader that does not compile, is an error, and there is no CPU fallback. [`test_rubin_link_gpu.py`](../scripts/rubin/test_rubin_link_gpu.py) (in the GPU tests of `check.py`) compares links on synthetic skies. [`rubin_link_gpu_parity.py`](../scripts/rubin/rubin_link_gpu_parity.py) compares every link (seed ids, refit ids, state, χ²) on 8 development patches with injections, 4 with known TNOs in the near band and a dense synthetic patch in both bands, each with three and four nights: 28 cases. All 28 were identical (`gpu_parity.json`). Earlier versions of this section said 26, which was a miscount. On the slowest development patch (1102, near band) Metal took 3.9 s and 5.0 s against 284 s and 465 s on the CPU. The CPU links are saved in `gpu_parity_cpu.json` with a SHA-256 of `rubin_link.py` and of the input detections (the synthetic case has a fixed seed), so a rerun only links on Metal (57 s) unless one of them changes. Delete that file to force a fresh CPU run.

**Timing, densest patch** (patch 1768 at RA 150.3°, Dec +2.8°: 995,196 detections on 80 nights, a synthetic copy with real times and random positions; [`survey_bench.py`](../scripts/rubin/survey_bench.py), `bench_cpu/` and `bench_metal/`):

| Band, nights | Density | CPU | Metal |
|---|---|---|---|
| 180–2000 AU, four | 100% | 21.2 s | 2.2 s |
| 180–2000 AU, three | 100% | 732.5 s | 2.6 s |
| 25–180 AU, four | 10% | 153 s | 5.2 s |
| 25–180 AU, four | 20% | over 20 min (stopped) | 32.6 s |
| 25–180 AU, four | 50% | not run | 540 s |

**Time per stage** (development sky, 65 patches, three and four nights, one process, `cProfile`; exploratory):

| Stage | Real alerts | Real + 3,000 injected objects | Real with 20 night shuffles |
|---|---|---|---|
| Load candidates | 0.5 s | 0.2 s more | 0.5 s |
| Select patch rows | 0.17 s | 0.18 s | 0.18 s |
| Build nights (projection, observer positions, KD-trees) | 0.29 s | 0.31 s | 0.29 s |
| Pairs (GPU, then float64 recheck) | 0.31 s | 0.41 s | 7.6 s |
| Middle nights (GPU) | 0.20 s | 0.32 s | 3.0 s |
| Seed χ² prefilter | 0.03 s | 0.31 s | 0.35 s |
| Exact fits (seed, extension, late refit) | 0.00 s | 11.3 s | 0.01 s |
| Late-night gating | 0.00 s | 1.0 s | 0.00 s |
| Brightness rule and link description | 0.48 s | 0.15 s | 0.01 s |
| Total, with loop overhead | 1.7 s | 22.4 s | 17.6 s |

The same steps took 3.2 s, 58.5 s and 51.7 s before the late-night ranking, the fit memory and the small-search rule. A whole-sky pass on synthetic copies of all 248 patches with candidates (real times and counts, random positions, so no real link is formed or seen) took 14 s wall, of which linking took 9 s. Before the patch selection change it took 179 s.

Both give the same link counts. Real patches are smaller: the median holds 8,752 detections, the 99th percentile 154,828, and only patch 1768 is near a million. The near band still grows steeply with density, because seeds multiply with each middle night. It is only used for the known-TNO control, on patches holding known objects. The remaining near-band cost is the number of three-night subsets: there each pair has many middle-night hits, and every one gets a χ².

### Three-night historical rehearsal protocol, 14 December 2026

Use the first three distinct positive Rubin visit nights of each eligible known target. Run the existing 25–180 AU comparison linker with no later inputs. Score its lowest-penalty clean triplet and, separately, a fit to all labelled observations on those same three nights. Keep rejected objects in the accounting. Withhold all later Rubin astrometry. Compare nominal positions and the pointing tool's model spread against JPL Horizons for W84 on the first day of each month of 2013–2025 at 04:00 UTC, restricted to altitude at least 30° and solar elongation at least 90°. These are sampled epochs, not a list of existing images. No parameter tuning or discovery.

### Three-night historical rehearsal results, 14 December 2026

The existing comparison linker returned clean triplets for 11 of 12 targets. Ritona failed as before. A separate diagnostic supplied every correctly labelled detection on the first three nights, including same-night repeats. It could fit all 12, including Ritona. Across the 591 W84 comparisons common to the 11 objects, the median error fell from 16.72′ to 13.91′ and the 90th percentile from 79.35′ to 68.95′. The correctly labelled fit is an optimistic test of the available information. It does not establish that an unknown target can be identified.

For Gonggong the five detections on 25 and 29 June and 6 July 2026 gave 89.82 AU. The median offset on seven later Rubin measurements was 2.79″ (maximum 3.31″). Across all 34 later measurements on eight objects, the all-measurement median was 3.31″ and the 90th percentile was 27.12″. The 12 JPL reference solutions list observations through 2025, before the Rubin measurements. All angular errors were cross-checked with Astropy SkyCoord.

| Year | W84 samples | Gonggong median | All 12 median | Pooled 90th percentile | Within 15′ |
|---|---:|---:|---:|---:|---:|
| 2025 | 47 | 0.15′ | 0.97′ | 5.56′ | 47 |
| 2020 | 50 | 2.94′ | 9.66′ | 49.10′ | 32 |
| 2016 | 50 | 6.55′ | 22.24′ | 102.83′ | 16 |
| 2013 | 46 | 9.94′ | 34.14′ | 149.79′ | 11 |

Across 641 W84 samples, the median miss was 11.56′ and the 90th percentile 57.86′. Repeated epochs for the same body are correlated. All positions fell inside the nominal 90% model spread, but this was very broad (Gonggong median radius 40.2′ in 2016). The forecast uses approximate solar acceleration, geocentric parallax and zero nominal radial speed. A fixed 15′ radius covers 0.196 square degrees. Expanding to the 2016 pooled 90th percentile costs about 9.2 square degrees per epoch. Prefer recent precovery first and refit before going farther back. None of these 36–90 AU comparisons measures recovery beyond 180 AU.

Reproduce offline with `.venv/bin/python -B -m scripts.rubin.rubin_history --device cpu` and `.venv/bin/python -B -m scripts.rubin.rubin_history_plot`. Raw W84 ephemerides, errors.csv, summary.json and history.png stay in `data/rubin/rubin_known/history/`. The explicit --fetch option requests missing monthly [Horizons](https://ssd.jpl.nasa.gov/horizons/) tables. No images or candidate positions were sent.

### Progressive archival replay protocol, 14 December 2026

Use every labelled positive measurement from the first three Rubin nights of each of the same 12 bodies. Reserve later Rubin positions. Keep an unchanged Rubin-only orbit as the direct comparator. Use the same 95% predictive ellipse for both strategies. Score before revealing each earlier position and update the progressive fit only after an in-ellipse match. Report misses without substituting true coordinates. Compare cumulative area over all visits and all steps back to 2016 against a single direct 2016 search. Equal nominal probabilities do not guarantee equal empirical coverage.

Use cached W84 Horizons positions, one eligible month per year chosen by a seeded draw, 2025 through 2013. Simulate one available centroid with independent 0.15″ noise per axis at each chosen date. Repeat with only 2025, 2022, 2019, 2016, 2013 available. Keep identical dates and noise across strategies, seed 20261214. These are hypothetical recoveries, not detections. If real W84 astrometry is available, run it separately using one measurement per observing night and report coverage. No real image access, detection completeness estimate, production run or post-result tuning.

Real astrometry addendum before fitting MPC measurements. Use 2013–2025 nondeprecated W84 optical observations, latest timestamp per local night, with a 0.15″ per-axis floor. For a separate Pan-STARRS check take the latest F51/F52 optical measurement per year, floor 0.20″. Use no other 2026 data. Also test the 2016 W84 sampled position after only 2017–2025 Pan-STARRS matches. Limit this cross-survey check to the subset with Pan-STARRS data. These reference positions may share underlying MPC measurements with Horizons. Retain misses at the same nominal 95% gate.

Additional sensitivity check after seeing the broad direct ellipses. Preserve the original analytic results. For the initial Rubin-only fit compare a second set of 95% ellipses using 512 bound draws from the local six-dimensional Gaussian propagated nonlinearly. Keep the same sampled initial footprint in both branches until the first successful match. Subsequent updates use the analytic model. Report changes and any misses without tuning the gate.

### Progressive replay results, 14 December 2026

The [orbit model](../scripts/common/rubin_orbit.py) fits barycentric 3D position and velocity, using topocentric station vectors, iterated light time, the Sun and the four giant planets with Astropy's builtin ephemerides. It integrates state derivatives with DOP853 and uses weighted least squares with a velocity prior scaled to the starting distance. The noise model adds a 0.02″ independent Rubin floor and a 0.03″ shared nightly term per axis. The [pointing CLI](../scripts/rubin/rubin_plan.py) now outputs local linearized 95% predictive semiaxes in arcseconds, area in square arcseconds and position angle east of north. The pilot CLI assumes 0.12″ Rubin errors. The known-body replay uses individual reported errors. The alternate calculation propagates 512 bound samples from the initial local Gaussian. This sensitivity check is not a full Bayesian orbit posterior. Long, curved uncertainty regions can be poorly represented by a single ellipse.

**Published measurements.** The [MPC observations API](https://docs.minorplanetcenter.net/mpc-ops-docs/apis/get-obs/) returned W84 astrometry for only three targets. Both strategies covered all 33 nightly positions. A hit means the reported position fell inside a prediction made before revealing that measurement. This assumes the correct counterpart can be distinguished and that the survey covered the object. It does not demonstrate recovery from pixels. No images were downloaded. All 34 withheld Rubin observations were inside the initial analytic ellipses. Median angular error was 1.97″.

| W84 object | Nights | Direct area for oldest date (deg²) | Cumulative progressive area (deg²) | Oldest error direct → progressive |
|---|---:|---:|---:|---:|
| Ritona | 22 | 1.226 | 0.197 | 674.39″ → 0.06″ |
| 2016 NY210 | 8 | 2.688 | 0.163 | 1,547.66″ → 0.04″ |
| 2022 QF261 | 3 | 0.100 | 0.023 | 507.33″ → 0.66″ |

The direct strategy pays once per object for its oldest position. The progressive strategy pays for all 33 visits. With analytic ellipses the cost dropped from 4.014 to 0.382 deg² (10.5×). With bound initial draws it fell from 2.261 to 0.193 deg² (11.7×). Absolute area estimates are sensitive to the model. If every date is wanted, direct analytic area sums to 28.292 deg² versus the same 0.382 deg² (74×). Epoch areas are added, not unioned. The first match dominates cost. The [chip estimate](../scripts/rubin/rubin_area.py) uses a randomly translated, gapless, axis-aligned grid of 2048 by 4096 pixels at 0.263″ per pixel. For the oldest-date task this suggests 422 → 161 chips (analytic) or 242 → 102 (sampled). The estimate ignores actual pointings, gaps, rotation, file bundling and coverage, and does not measure bytes or transfer time.

**Gonggong and other Pan-STARRS checks.** Gonggong has no W84 entries in the downloaded observations. It passed 13/13 F51/F52 epochs. Its 2013 error was 936.3″ direct versus 0.61″ after 12 updates. Across 11 objects the progressive fit passed 123/124, missing 2003 QX113 on 2015-11-04. Direct passed 124/124. The separate test updating with real 2017–2025 Pan-STARRS observations then predicting one *simulated* 2016 W84 point per object passed 11/11. Its median miss fell from 947″ to 0.20″. These tests reuse measurements and are not independent.

**Simulated coverage.** With 12 known objects, annual updates passed 150/156 versus 156/156 direct, with two misses each for Gonggong, 2003 QX113 and 2014 MA70. Three-year steps passed 60/60 for both strategies. Through 2016 all 12 final points were inside the respective ellipses. Cumulative analytic areas were 37.29 deg² direct, 0.0311 annual, 0.0337 every third year. These scenarios supply recent matches by construction. The observed W84 sample began only in 2018, 2022 or 2021 and gives a more cautious estimate. No body here was beyond 180 AU, and the sample is too small for a calibrated survey coverage claim.

Offline reproduction with the local public astrometry caches:

```sh
.venv/bin/python -B -m unittest scripts.common.test_rubin_orbit scripts.rubin.test_rubin_link
.venv/bin/python -B -m scripts.rubin.rubin_progressive --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_mpc_replay --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_mpc_replay --device cpu --sampled
.venv/bin/python -B -m scripts.rubin.rubin_area
.venv/bin/python -B -m scripts.rubin.rubin_progressive_plot
```

Results and public MPC records stay under `data/rubin/rubin_known/history/progressive/`. The separate `scripts.rubin.rubin_mpc --fetch` module requests missing public astrometry only. No production search, promotion or image validation.

## Pan-STARRS single-exposure rehearsal, 14 December 2026

The [MAST cutout service](https://outerspace.stsci.edu/spaces/PANSTARRS/pages/298812251/PS1%2BImage%2BCutout%2BService)
returned 22 single-epoch warp FITS cutouts (5.8 MiB on disk, 256 × 256 pixels each).
Two visits each for 11 known objects, with no eligible F51 record for 2022 QF261.
Keep the files and diagnostic chart local in `data/rubin/rubin_known/history/progressive/ps1/`.
The manifest records the actual remote paths, requested centers and UTC timestamps.

**Selection matters.** Start with labeled detections from three Rubin nights.
Propagate back using accepted 2015–25 F51/F52 observations, latest per year.
Use published F51 timestamps to select 2010–14 visits with a known report, preferring
grizy labels and separate dates. Center on the propagated position. Only use the
older reported coordinates for scoring. This favors detectable objects and gives
the search the right nights. Published positions may derive from the same images.
No blind completeness or 180–2000 AU sensitivity follows from this sample.

- Three Rubin nights alone would place **0/22** reference positions in a 64″
  square centered on the nominal forecast. For Gonggong the offsets were 807″
  and 797″. This tests the center, not the entire orbital uncertainty region.
- Smooth at 1.7 pixels, require a local peak at least 5 robust background
  sigmas above sky and select the nearest in the nominal 95% prediction
  ellipse (0.25″ per-axis observation error). Refit after each acceptance,
  even a wrong one. Score against a 1″ radius. **16/22** correct within 1″,
  0.175″ median separation, five abstentions, one incorrect acceptance
  (612584, 5.69″). Only the 2014-09-02 visit for 612584 had a nonfinite
  reference pixel. It remains in the denominator as a missed visit.
  Six objects recovered twice and four once. Three
  selections in 528 offset trials on a ±20″ grid. Masks and overlapping
  windows limit this diagnostic. Gonggong measured 0.135″ and 0.177″
  from the references on September 12 and 2, 2014.
- Exploratory second pass through the same fields without anchor positions
  in the fit or ranking. For each peak inside the first Rubin-only 95% region,
  refit the orbit, require a bound fit, search the other visit within its new
  95% region and require a bound refit. Four unique pairs, three correct
  (Gonggong, Ritona, 523724), one incorrect (574441), five ambiguous objects
  and two with no pair. Require independent confirmation before trusting a
  linkage. The fields themselves still used assisted pointing.

### DECam forecasts

For Gonggong at 2013-08-01 04 UTC, comparison to the cached W84 Horizons
position gives 867″ error and 7,516,108 arcsec² nominal 95% area with Rubin
alone. With just Rubin and the two linked PS1 centroids the error was 0.219″
and area 6.74 arcsec². No published W84 measurements for Gonggong were in
the cache. The first eligible 2013 Horizons epoch for each object yielded
11/11 hits using the newer anchors alone and 10/11 after adding pixels.
The false update for 612584 missed by 6.99″. Horizons can share source data.

The following medians use the 22 real Ritona and eight 2016 NY210 W84
nights, withheld from all fits. Each row covered 30/30. These are correlated
checks on two objects, with no DECam pixel search.

| Fit | 95% area (arcsec²) | Error (arcsec) |
|---|---:|---:|
| Three Rubin nights | 10,236,020 | 608.884 |
| Rubin plus pixel positions selected with pointing assistance | 21.355 | 3.358 |
| Rubin plus newer published anchors | 0.691 | 0.049 |
| Rubin plus anchors and pixel positions | 0.620 | 0.126 |

The large gain depends on finding the correct field. Once the newer anchor
measurements were in hand, the median per-night area ratio was only 1.15
and median error grew. For unknown objects, test coverage of the full
uncertainty region and independent third visits before relying on a PS1 match.

Offline reproduction with the cache present follows below. The separate
`--fetch` option requests missing metadata and images and requires download
permission. The output `decam.csv` uses the initial fit in the pair columns
when no unique pair exists. Filter on `pairs == 1` to study accepted pairs.

```sh
.venv/bin/python -B -m scripts.rubin.rubin_ps1 --device cpu
.venv/bin/python -B -m scripts.rubin.rubin_ps1_plot
.venv/bin/python -B -m unittest scripts.common.test_image_cache scripts.rubin.test_ps1 scripts.rubin.test_rubin_link scripts.common.test_rubin_orbit
```

## Rubin orbit, then a targeted look in DECam (stage 1), 15 December 2026

The question here is whether a distant object that Rubin alerts on can be confirmed in DECam images. It uses the tuning tile only: E1 `t-04+02` with the 1,200 gravity fakes of `v18_bench.py` (`kbo` colours, 180–2000 AU, r 23–26). No new maps or images were used. [`rubin_decam.py`](../scripts/rubin/rubin_decam.py) does the following for each fake:

1. Simulates Rubin positions in 2026 from the fake's true state, two visits per night. The error per axis is 0.1″ at r 24.5 and shrinks for brighter fakes.
2. Fits an orbit with `rubin_orbit.py`.
3. Predicts where the 2016 images show the fake.
4. Accepts the brightest saved `v17_tier1_v2` peak within 2″ of the truth, if it lies inside the 99.9% region (with 0.8″ added for v17's position error) and passes a cutoff. The cutoff is set so that chance peaks inside that region, counted from the 31 control runs, number at most 0.01 per object.

Only position is used. For near fakes v17 trades distance against motion and can be 2″/day off in motion while its position is right.

Rubin cadences:
- **3 nights:** the minimum, within two weeks.
- **1 season:** 11 nights over four months around the 2026 opposition.
- **2 seasons:** the same again in 2027.

Linking errors, false alerts and missed Rubin nights are not simulated. Each fake is assumed to be on every Rubin night.

| Rubin cadence | Region at 2016, median (90th pct.) | Chance peaks inside at the blind cutoff | r ≤ 24.5 (Rubin sees it), of 603 | r 24.5–25.5, of 386 | r 25.5–26, of 211 |
|---|---|---|---|---|---|
| blind `v17` (cutoff 7.72, 5 per deg²) | n/a | n/a | 590 | 288 | 17 |
| 3 nights | 3.9 million arcsec², about 7 CCDs (15 million) | 1.6 per object | 589 | 268 | 12 |
| 1 season | 3,300 arcsec² (24,000) | 0.0014 per object | 590 | 288 | 18 |
| 2 seasons | 74 arcsec² (290) | 0.00003 per object | 592 | 303 | 25 |

- **Rubin's objects are bright in our stacks.** The five-season DECam stack on this tile reaches about 1 mag below a single Rubin visit, so blind v17 already finds 590 of the 603 fakes Rubin could see. The 13 it misses have no saved v17 peak at all, though they lie on 9–21 nights. Targeting cannot recover those from the v17 lists.
- **With one Rubin season, a match in DECam is almost never chance.** The region is small: one CCD per exposure covers it.
- **With three nights, the region is larger than the tile.** Chance peaks are common there, and the cutoff (8.39) sits at the highest control peak, so its chance rate is not measured. Bright objects still pass. The orbit fit's covariance did contain every true position.
- **This is a lower bound.** v17 saves no peak below about 5.85, and the cutoffs never reached that floor. A forced stack along the predicted orbit (stage 2) could go deeper, which matters for fainter fakes and for the 13 missing peaks.
- **This tile is unusually deep.** It has five seasons, and a fake sits on a median of 22 nights. Most of the DECam archive has far fewer exposures per field, so the recovery fraction there is untested.

**Recent DECam images first.** A Rubin orbit predicts recent DECam images much better than old ones. `rubin_decam.py areas` measures the median 95% region for the 153 fakes with r ≤ 24.5 (every fourth fake), including 0.1″ of measurement error:

| Rubin cadence | Oct 2025 | Jul 2025 | Oct 2024 | Oct 2019 | Nov 2016 | Oct 2013 |
|---|---|---|---|---|---|---|
| 3 nights | 4,200 arcsec² (271″ half-length) | 6,400 | 18,000 | 341,000 | 800,000 (2,711″) | 1,615,000 |
| 1 season | 2 (1.6″) | 4 | 10 | 234 | 674 (24″) | 1,417 |

- **Three nights are enough for 2025.** The region one year back is about 190× smaller than in 2016, a thin strip about 540″ long. Earth is in about the same place a year earlier, so the poorly known distance hardly matters.
- **This suggests searching the nearest DECam season first.** A match there shrinks the region for every older season, as in the progressive replay above.
- **The tuning tile has only 2013–2019 images,** so no recent image has been searched yet.

**What DECam took in 2024–2025, checked 15 December 2026.** [`decam_recent.py`](../scripts/common/decam_recent.py) asked the NOIRLab archive for exposure records only, with no images. It counted calibrated g, r, i and z exposures of at least 30 s, treating each as a 3 deg² disc and ignoring CCD gaps:

- **82,133 exposures** (37,744 in 2024 and 44,389 in 2025). All of 2024 and 39,526 of 2025 are public today. The median time from exposure to release is 180 days.
- **Area within Rubin's main survey band (Dec −70° to +5°, 21,180 deg²) seen in 2024–2025:**

  | Exposures | ≥1 night | ≥2 nights | ≥3 nights | ≥5 nights | ≥4 exposures |
  |---|---|---|---|---|---|
  | All | 11,818 deg² (56%) | 7,799 (37%) | 5,034 (24%) | 2,385 (11%) | 6,223 (29%) |
  | Public now | 11,628 | 7,418 | 4,782 | 2,276 | 5,880 |

- **One recent exposure is shallow.** The archive's median listed depth for one exposure is r 23.24, g 23.58, i 23.35 and z 22.38. I have not checked how the archive defines this depth. On those figures, one exposure confirms only Rubin objects brighter than about r 23.2. Four stacked exposures reach roughly 24.0, still short of Rubin's 24.5.
- **So recent images help about half of Rubin's sky, mostly for bright objects.** Where 2024–2025 images exist, the strip they need is thin. Rubin objects near its limit still need the deeper 2013–2019 stacks, searched over the larger region that one Rubin season leaves.
- **The programmes with the most exposures were 2024B-763968 (13,012), 2019A-0305 (8,224) and 2025A-729671 (8,033).** Records are in `data/common/decam_recent/`.


**Faint real alerts, 15 December 2026.** The only real alerts held locally are the 619 positive alerts of the 30′ southern field (RA 330°, Dec −12.4°, on the ecliptic, seven nights in 2026). 397 of them have S/N below 10. The median magnitude of all 619 is 23.1, mostly in i. `rubin_link.link` was run on the faint ones and on all of them, needing 3 and then 4 of the five early nights at 180–2000 AU. **It found no links in any of the four runs.** The field is about 0.8 deg², where an object beyond 180 AU is unlikely, so this says nothing about the method's sensitivity.

DECam 2024–2025 coverage within 1° of that field is 3 r exposures on 3 nights in 2024, none in g, r, i or z in 2025, and 23 medium-band exposures. A real test needs alerts from far more sky. Either run many more Fink REST cone queries, or use the Fink bulk export, which needs the user to register.

**Faint alerts along the ecliptic, 15 December 2026.** [`fink_fields.py`](../scripts/rubin/fink_fields.py) asked Fink's public cone search for 2° cones every 3.5° along the ecliptic from RA 270° to 60°, one request at a time (42 MB gzipped, in `data/rubin/fink_fields/`).
- **Where the alerts are:** 25 cones from RA 280.5° to 4.5° hold alerts, about 300 deg². Cones at RA 270–277° and 8–57° returned none. Each cone has 2–12 Rubin nights, mostly late June to mid-July and late October to mid-November 2026.
- **What was kept:** one row per Rubin object, keeping objects with at most two detections (a mover beyond 180 AU makes one new object per night). That leaves 314,889 detections, 223,031 of them faint (S/N below 10). Overlapping cones count some twice.
- **How they were linked:** the linker ran over windows of up to six nights within 20 days, with later nights up to 150 days out, needing 3 or 4 nights at 180–2000 AU. Controls were 10 whole-night shuffles per cone.
- **Check on simulated objects:** on the real 30′ field, with each night kept with probability 0.7, the windowed search linked 161 of the 162 simulated objects that kept at least three early nights, with one mixed link.

| Alerts | Links, 3 nights | Links, 4 nights | Chance links per run, 3 nights (controls) | 4 nights |
|---|---|---|---|---|
| Faint (S/N < 10) | 1 | 0 | 1.2 | 0 |
| All | 3 | 0 | 4.1 | 0 |

**No link needing four nights, and the three-night counts match chance.** [`rubin_backsearch.py`](../scripts/rubin/rubin_backsearch.py) fitted each link with `rubin_orbit` and listed the 2024–2025 DECam exposures whose field holds the predicted position:

- **Faint link, cone `ecl294.5`, 534 AU, bound, χ² 5.8:** r 23.86 (S/N 5.7) on 9 July, r 23.18 (S/N 5.3) on 13 July and i 23.90 (S/N 5.5) on 14 July 2026. The two r detections differ by 0.7 mag at about S/N 5.5, which is suspicious. Two public 90 s exposures on 23 May 2025 (r and z) hold it, where the 95% region is 1,141″ × 19″.
- **Link of all alerts, cone `ecl294.5`, 623 AU, χ² 32.6:** r 23.52, 20.48 and 22.42. A 3 mag spread means it mixes unrelated sources.
- **Link of all alerts, cone `ecl322.5`, 145 AU, χ² 20.5:** z 22.70, i 23.03 and i 22.40. The fit is poor.

Lessons:
- Three-night links of faint alerts are dominated by chance at this alert density.
- Brightness consistency between nights should be a cut.
- Even a three-night link gives a thin 2025 strip that a few public DECam exposures cover.

`backsearch.json` and `links.json` in `data/rubin/fink_fields/` hold the details.

**The faint 534 AU link checked in DECam images, 15 December 2026.** [`rubin_check.py`](../scripts/rubin/rubin_check.py) refitted the link and drew 2,048 bound orbits from its fit. On 23 May 2025 they land on one CCD per exposure: S21 of the r exposure and S8 of the z exposure. The linear 95% ellipse is 1,141″ × 19″, but bound orbits fill only about 296″ × 84″: they stop sharply at the ends of the strip. Only those two CCDs were downloaded (image, mask and weight, 22 MB, in `data/rubin/rubin_check/link0/`).

> **Correction, same day.** The first pass searched only pixels within one FWHM of an orbit sample, 4,114 arcsec². The samples are about 2″ apart, so that was a quarter of the region, and its "rejected" verdict was wrong. The region is now the convex hull of the samples widened by one FWHM (14,860 arcsec²), and fakes are spread over all of it. A fitted ellipse is no good either: it overshoots the ends of the strip.

- **Depth in r** (90 s, 0.83″ seeing): 600 real-star fakes spread over the region were found at S/N ≥ 4 in 100% of cases at r 23.0–23.5, 31% at 23.5–24.0 and 5% at 24.0–24.5. 16.8% fell on an existing source, where a real object would look static. In z only part of the region lands on S8, and z reaches only 21.8 (5σ), so z barely constrains it.
- **What is there:** 222 sources at S/N ≥ 4 in the r region.
- **Static template from August 2021:** program 2021A-0062 took about 150 VR exposures of 120 s on 9–11 August 2021 that cover this sky (public since 2022). `rubin_check.py template` stacked 16 from the night of 9 August, one CCD (S23) each, 108 MB, aligned within 1 pixel, to about r 24.4 (5σ, VR scaled to the r zero point). Four years earlier a bound orbit at 534 AU is hundreds of arcseconds away, so a source in the stack is static. DELVE DR2 was too shallow here (one r epoch), and Legacy Survey DR10 does not cover the field.
- **208 of the 222 are in the 2021 stack.** The 14 outside it lie on or beside saturated stars and are r 21.6 or brighter. Two faint ones (r 23.87 and 23.93, S/N 4.4 and 4.2) are in the stack at S/N 4.6 and 5.0, and the cutouts show clear sources there (`template_weak.png`).
- **The one source missing from the 2021 stack** is r 22.38 at S/N 15, star-shaped, at 293.17602, −20.52678. SkyBoT lists the Hungaria asteroid 2023 UC49 (V 22.3) 0.2″ away at that moment. It is 7.6σ brighter than the Rubin mean (23.45 ± 0.14), so it is not the link either way.
- **Verdict for 2025: not rejected.** Every source in the region is explained. But a real object near the Rubin brightness would have been missed about 45% of the time, counting the 17% of the region under static sources. So the check goes on to earlier epochs.

**Going back in time** (`rubin_check.py history` lists every public DECam exposure, any year, whose field holds the region at its epoch; `history.json`):

| Night | Band | Exposures | Region length | Can it test the link? |
|---|---|---|---|---|
| 2025-05-23 | r, z | 1 + 1 | 296″ | partly (above) |
| 2023-07-14 to 21 | g | 6 | 870″ | no: archive depths 20.6–23.9, and the object should be g ≈ 24.2–24.5 |
| 2022-08-15 | i | 2 | 1,160″ | weakly: depth 23.5, 86% of the region covered |
| 2021-08-08 to 11 | VR | 148 (134 on the 9th) | 1,450″ | yes: one night stacks well past r 24.5 |
| 2021, 2019 | i, z, g | 1–2 per night | 1,450–2,050″ | no: single 90 s exposures |
| 2016-05-17 | r, g | 3 + 3 | 2,910″ | weakly: 61 s r |

**9 August 2021.** The orbits agree on the motion across the night (1.58″ westward) to 0.004″, so one shifted stack covers the whole region (275,100 arcsec², 1,450″ long). [`rubin_epoch.py`](../scripts/rubin/rubin_epoch.py) stacked the 40 best-seeing exposures of that night (seeing 0.77–0.91″) along the motion, on CCDs S22 and S23. The static template is 9 exposures from 8, 10 and 11 August (3.6–5.2 px seeing): three from 8 August have no zero point and two were blurrier than 6 px. Downloads came to 216 CCD files (about 700 MB, in `data/rubin/rubin_check/link0/decam_2021-08/`).
- **Depth:** the night stack reaches r 24.84 (5σ, VR on the r zero point), the template only 23.69. 600 moving fakes with real star shapes were found at S/N ≥ 5 in 100% of cases down to r 24.25 and 95% at 24.25–24.5. But 24% landed where the template shows a source (S/N ≥ 3 within 1.3″) and would be taken for static: 71–78% survive at r 22.5–23.75, 57–66% at 23.75–24.5. 0 negative peaks at S/N ≤ −5.
- **Motion test:** between the first and second half of the night, a static source shifts by −2.19, +0.40 px in the moving stack, while the object stays put. The share of static sources (template S/N ≥ 5) that look like movers by this test: about 50% at stack S/N 5–8, 10% at 10–15, 4% at 15–30, 1.6% above 30. The object at r 23.2–23.9 would sit at S/N 12–18.
- **Result:** 5,019 peaks at S/N ≥ 5 in the region. 366 are not in the template, and 10 of those also pass the motion test (`epoch_2021-08-09_survivors.png`). Three, at S/N 18.3, 8.5 and 6.2, sit on the rim of masked saturated stars where the template is empty. The other seven, r 24.7–25.0, show a faint source at the same spot in the template (S/N 1.9–2.9, just under the cut). **No moving object.**
- **Odds of having missed it:** at the Rubin brightness a real object would have been found and kept about 70% of the time in 2021 (76% survive the template, times about 93% for the motion test), against about 55% in 2025. If the two are independent, the chance of missing it both times is about 0.45 × 0.3 ≈ 13%. Most of what is left is the 24% of the 2021 region where the shallow template marks a source. Subtracting the template instead of vetoing on it would recover much of that with the files already on disk.
- **Older epochs left:** single 61–90 s exposures in i, z, g and r (2021-07, 2021-04, 2019, 2016), over regions 1,450–2,910″ long. Each would detect the object less than half the time, and these epochs have no templates of their own.

**Is the region right? 15 December 2026.** [`rubin_coverage.py`](../scripts/rubin/rubin_coverage.py) simulated 500 objects on random bound orbits (250–1500 AU) through the link's first position. It computed their true positions on the link's three Rubin times with `common.orbits.integrate_gravity` (the integrator checked against real KBOs, not the fitting code), added each detection's own error plus 0.03″ per night, and ran the same fit and sampling. Then it checked the true positions on the searched DECam dates against the searched regions.

| | 23 May 2025 | 9 August 2021 |
|---|---|---|
| Truth in the searched region (hull of 2,048 samples, widened by one FWHM) | 99.7% | 99.7% |
| Same, hull of 1,024 samples (as the 2021 search used) | 98.4% | 98.4% |
| Fits at 400–700 AU, like this link: hull of 1,024 or 2,048 samples | 121 of 121 | 121 of 121 |
| Linear 95% ellipse | 98.7% | 98.7% |

- **The region is right**, and the 2021 search lost nothing by using 1,024 samples at this distance. `rubin_epoch.py` now uses 2,048.
- **The fit's distance is good to 5%** (fitted over true: 0.955–1.055 for 90% of objects): the bound limit and the velocity prior fix it even from five days of Rubin data.
- **The link fits worse than real objects do:** only 6% of the simulated objects got a fit χ² of 5.8 or more, as the link did. That is another sign it is chance.
- **Pipeline gap:** 24% of simulated objects got no region at all, because fewer than 2.5% of draws from their fit were bound and `sample_directions` gave up. This happens at all speeds (18% of objects below half the escape speed). It did not affect this link, but a pipeline would lose those objects. It needs more draws or a sampler that does not rely on the Gaussian fit.

```sh
.venv/bin/python -B -m scripts.rubin.rubin_check plan --link 0 && .venv/bin/python -B -m scripts.rubin.rubin_check fetch --link 0
.venv/bin/python -B -m scripts.rubin.rubin_check search --link 0   # then: template --link 0 --night 2021-08-09, history --link 0
.venv/bin/python -B -m scripts.rubin.rubin_epoch --link 0 --night 2021-08-09 --tmpl 2021-08-08,2021-08-10,2021-08-11
.venv/bin/python -B -m scripts.rubin.rubin_decam fit --device cpu     # 3,600 fits in about 1 min on 8 cores
.venv/bin/python -B -m scripts.rubin.rubin_decam report               # writes data/rubin/rubin_decam/report_fits.json
.venv/bin/python -B -m scripts.rubin.rubin_decam areas --device cpu   # region size at each DECam date
.venv/bin/python -B scripts/common/decam_recent.py fetch && .venv/bin/python -B scripts/common/decam_recent.py report   # 2024-2025 coverage
.venv/bin/python -B -m scripts.rubin.fink_fields fetch && .venv/bin/python -B -m scripts.rubin.fink_fields link --device cpu   # ecliptic alerts, links, controls
.venv/bin/python -B -m scripts.rubin.rubin_backsearch test --device cpu   # links to DECam exposures, simulated movers
```
