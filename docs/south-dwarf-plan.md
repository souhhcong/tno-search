# Search for a dwarf planet in the far southern sky

**Status, 25 December 2026: the west and the most promising 578 square degrees around the Milky Way are searched. No new body.** Links: [west](#result), [Milky Way](#result-1). The catalogue [leaves out many moving bodies](#the-catalogue-leaves-moving-bodies-out), so the Milky Way search was only about half as good as its test says. Next: a search in the archive's masks, which mark those bodies; [its pilot](#pilot-measuring-the-masked-marks) showed that they work where the masks are new enough. [Linked with the catalogue](#linking-with-the-marks), they would raise the share of simulated bodies found there from 14% to 23%, with no added false links. The five-night and six-night rules [failed](#five-night-test-on-sparser-sky) [their tests](#six-night-test); the rule in use is [five nights with a visibility check](#five-nights-and-the-visibility-check), six nights near the Milky Way.

**Goal:** find an undiscovered body with H < 5 (about 420 km or more at 10% albedo), at 35–150 AU and V 21–22.5, in detections that already exist. H < 5 makes a candidate, not a proven dwarf planet.

**Expect a null result about as often as a find.** The searchable sky should hold 1–2 such bodies, and that count includes any already known, such as 2010 FX86.

## Where

Dec −50° to −30°, at least 10° from the Galactic plane, outside the Dark Energy Survey. Search the west first.

| | West, first | East, second |
|---|---:|---:|
| RA | 180–270° | 270–350° |
| Area | 905 deg² | 813 deg² |
| Enough nights in the catalogue at V 21.5 | 701 deg² | 293 deg² |
| ... at V 22 | 680 deg² | 273 deg² |
| ... at V 22.5 | 542 deg² | 220 deg² |
| Expected bodies with H < 5 on searchable sky | 0.7–1.3 | 0.4–0.7 |
| Known bodies with H < 8 that can test the search | 17 | 7 |

- **Enough nights** means four within 60 days, or three within 60 days plus two in another season.
- **The east looked better at first** because archive records show four or more nights over 626 deg². Many of those exposures are newer than the catalogue or not in it.
- **Expected bodies:** known large bodies were given random positions along their orbits, then counted where older surveys would have missed them. The range assumes those surveys were complete to V 21.4 or V 20.8. Each exposure counts as a full disc, without chip gaps or lost sources, so the real numbers are lower.

**Why the far south:** big bodies stayed hidden there until recently. 2026 ED138 (H 2.9) and DTN0001 (H about 4.2, [Skydex](https://skydex.org/tess-decam-dtn0001)) are both southern and lie near the Galactic plane.

**Why not brighter than V 21:** an unreviewed [Gaia search](https://skydex.org/gaia-dr4-euclid-planet-nine-exclusion) claims the whole sky to G 20.68 at 25–150 AU.

## Data

**NOIRLab Source Catalog DR2** lists every detection in single DECam exposures. Small queries work without a login. DR3 is not public.

- **Dates:** in the east, 2 November 2012 to 16 November 2019. Later images are therefore independent and can confirm a find.
- **Which detections:** those of catalogue objects seen on one night only (`deltamjd < 0.6`), down to about V 22.7. Do not select on `ndet`: a slow body can be detected several times in one night at the same place.
- **Size:** roughly 8 million detections (1.4 GB) in the west and 14 million (2.2 GB) in the east. This comes from five small spots that differ by up to six times.
- **Also needed:** the chip table, for real CCD footprints, and the positions of fixed sources.

E2 is more than 15° from the east area and farther from the west. Every query must still name its own sky box.

## Steps

1. **Check for overlap.** Find out whether the [10,902 deg² search](https://skydex.org/decam-nsc-highlat-tnos-mpc-2026-11-17) of this same catalogue covered the west. It found no dwarf planet, and its page only says "high ecliptic latitude". Asking its author, Paul Barbaste, needs a yes from the user. If the answer is that most of the west was searched to V 22.5, stop and choose again. Without an answer, go on and state the risk with the result.
2. **Pilot:** two 4° × 4° patches in the west, one sparse and one crowded. Measure download time, detections per night, chance links and recovery. Tune only here.
3. **Freeze** the settings, seeds, patches and code with a commit.
4. **Search the west once**, together with its controls.
5. **Check the survivors**, then confirm them on newer images.
6. **Search the east** with the same settings, if the west passed its tests.

### Linking

Start from [`near_search.py`](../scripts/rubin/near_search.py), which finds links of four nights at 25–130 AU, and [`season_search.py`](../scripts/rubin/season_search.py), which joins two seasons. New work:

- **Input:** read catalogue detections and DECam exposures instead of Rubin alerts and visits.
- **Seasons:** `season_search.py` splits the data once, in August 2026. It must handle every pair of seasons from 2012 to 2019.
- **Distance:** extend the kept range to 150 AU.
- **Moving within a night:** remove asteroids where exposures are far enough apart to show it.

## Tests

**Limits are set now.** The pilot may change settings, not these limits.

| Test | How | Pass |
|---|---|---|
| Simulated bodies | 500 each at 40, 60, 90 and 130 AU, V 21–22.5, at real exposures and on real CCDs. Lost where a fixed source lies within 1″, or at the measured miss rate for that brightness | At least 90% of those with enough nights are linked, at each distance. At most 2% of links mix bodies |
| Known bodies | The 17 in the west: 7 for tuning, 10 kept blind, picked by a fixed seed | At least 80% of the blind ones that have enough catalogue detections |
| Chance links | 10 copies of the sky, each night slid by its own random 1–5′ | Fewer than one link per copy over the whole west. If not, require one more night |

- **Report the whole loss too:** the share of all simulated bodies found, by brightness and distance, including those without enough nights. That number sets what a null result means.
- **Good test bodies:** 2010 FX86 (H 4.5, V 21.1) and Dziewanna (H 4.0, V 19.7) are the largest with enough nights. The east has no searchable known body with H < 5.
- **Dropped:** Ixion, 2026 ED138, 2025 LK15 and 2026 HZ22, which were suggested earlier. In 2012–2019 each has at most one usable catalogue night in these areas.

## Pilot results

24 December 2026. Two 4° × 4° patches, chosen from coverage and star density before any detection was seen, holding none of the ten blind bodies. Data and the test-body split are in `data/south_dwarf/`; the code is in [`scripts/south`](../scripts/south/search.py).

| | Ordinary (RA 212.46°, Dec −38°) | Crowded (RA 238.86°, Dec −36°) |
|---|---:|---:|
| One-night detections | 146,291 | 411,036 |
| Left after quality cuts, asteroids and merging | 53,022 | 182,760 |
| Bodies with enough nights that were linked, 5+ nights, at 40 / 60 / 90 / 130 AU | 92 / 95 / 98 / 98% | **70 / 73 / 81 / 84%** |
| ... with 6+ nights | 81 / 88 / 92 / 96% | 59 / 66 / 75 / 82% |
| All simulated bodies linked, 5+ nights | 30 / 47 / 59 / 62% | 23 / 35 / 46 / 58% |
| Links that mix sources | 0.1% | **6.0%** (52 of 862; 49 are a body plus a stray detection) |
| Chance links per scrambled sky, 5 nights | 0 in 10 skies | **3.9** |
| ... 6+ nights | 0 in 10 skies | 0 in 10 skies |
| Links in the real sky | 0 | 5, all of 5 nights, as many as chance gives; not looked at further |

- **Settings:** a start is three nights 5–60 days apart, then at least two more nights in any year; 0.07″ per axis, 3.5 sigma. Measured scatter of faint stars is 0.065″.
- **Four-night links do not work:** 33 chance links in one scrambled ordinary sky. Bodies with only four nights count as having enough nights, so they cap the first test.
- **Chance limit over the whole west:** not shown for five nights even in ordinary sky, because no link in 10 skies still allows up to about 0.3 per patch. Six nights passes so far, but loses more bodies at 40 and 60 AU.
- **No known body tested the pilot.** Dziewanna was never in the patch when it was imaged, and 2010 FX86 was on a CCD on one night only (it was detected).
- **Speed on this Mac (Apple M5):** about 0.7 s to link an ordinary sky and 1.2 s a crowded one, after sending all starts of a sky to the GPU in one batch (16 s and 24 s before). Simulating 2,000 bodies takes 12–20 s. The links of all 24 saved skies and every simulated body stayed identical.
- **Simplified:** fixed sources near a body were drawn at random at their measured density (2.4% and 4.5% lost), not from their real positions.

## Five-night test on sparser sky

Written on 24 December 2026, before the patches below were downloaded.

**The search is now limited to sparser sky:** places in the west where the median exposure lists fewer than 180,000 sources. That is about 400 of the 680 searchable deg², or 25 patches. Scaled by area, 0.4–0.8 bodies with H < 5 are expected there. Crowded sky is dropped, and the east waits for its own density check.

**Patches (4° × 4°):** RA 189.61° Dec −38°, RA 182.00° Dec −36°, RA 195.05° Dec −40°, RA 203.53° Dec −42°. A fixed seed picked them from the sparse patches with enough nights, apart from each other, the pilot and the ten blind bodies.

**Changed before the download:** the row counts came to 226 MB against the approved 0.1 GB, 119 MB of it in the last patch, which was exposed 618 times against 169–235 for the others. Only the first three are fetched now. A pass on them does not cover heavily exposed sky, where chance links are likeliest; the last patch needs its own yes.

**Settings are those of the pilot, unchanged:** three nights within 60 days plus at least two more, 0.07″, 3.5 sigma, on `scripts/south/`.

**Pass, all three:**

1. At least 90% of the simulated bodies with enough nights are linked, at each of 40, 60, 90 and 130 AU, all patches together (500 new bodies per distance and patch).
2. At most 2% of the links that hold a simulated body mix it with anything else.
3. Fewer than one chance link per copy of the sparse sky: 50 scrambled skies per patch, and the 95% upper limit on the mean per patch times 25 must stay below 1.

Real links in these patches are neither counted nor looked at: that belongs to the single search of the west.

**Verdict, 24 December 2026: failed, on all three limits.** Three patches, 629,781 detections, 150 scrambled skies ([`night_test.py`](../scripts/south/night_test.py)).

| Limit | Result | |
|---|---|---|
| At least 90% linked at each distance | 81 / 88 / 92 / 93% at 40 / 60 / 90 / 130 AU | failed |
| At most 2% mixed links | 2.5% (92 of 3,729) | failed |
| Fewer than one chance link over the sparse sky | 8.5 expected (51 in 150 skies), at most 10.7 at 95% | failed |

**Why, looked at afterwards, so not a test of anything:**

- **Missed bodies:** of 417 missed with enough nights, 226 had their three close nights within less than five days, which the search does not start from, and 109 had only four nights. Of the bodies with five nights and a possible start, 93–99% were linked. The linker works; the nights are too few.
- **Six nights instead of five:** no chance link in 150 skies (at most 0.5 over the sparse sky at 95%) and 1.0% mixed links. But it links only 56–82% of the 40 AU bodies with enough nights, and 26–40% of all 40 AU bodies, against 70–81% of all at 130 AU.
- **These patches are used up.** A six-night rule needs its own limits and fresh patches. These three have about 50 exposures over each place against a median of 32 in the sparse sky, so a typical patch will recover less.

## Six-night test

Written on 24 December 2026, before the patch below was downloaded. Its row count and exposure list were known; no detection had been seen.

**Rule:** three nights spanning 5–60 days, plus at least three more nights in any year. Everything else is as in the five-night test: 0.07″, 3.5 sigma, the same quality cuts and brightness check.

**Patch:** RA 203.53° Dec −42°, picked by the same seed as the other three and left out then for its size (701,306 detections, 618 exposures). It is the most heavily exposed of the four.

**Pass, all four, in one run:**

1. **Linker:** at least 90% of the simulated bodies that have six nights, three of them spanning 5–60 days, are linked at each of 40, 60, 90 and 130 AU.
2. **Reach:** at least 50% of all simulated bodies at 90 AU and at 130 AU are linked, whatever nights they have.
3. **Mixing:** at most 2% of the links that hold a simulated body mix it with anything else.
4. **Chance:** 200 scrambled skies; the 95% upper limit on chance links per patch times 25 patches stays below 1. That allows three links at most.

- **The first limit is softer than before**, because bodies with four or five nights no longer count in it. The second limit is there to make up for that.
- **No limit is set on reach at 40 and 60 AU.** The used patches gave 26–40% and 42–62%, so a null result will say little there.
- Real links are again neither counted nor looked at.
- **A first run was stopped after about 10 minutes, before it gave any result,** because it was too slow: this patch holds Centaurus A, and two deep exposures there leave 35,000 and 11,000 one-night sources. Only the speed was changed before the run that counts. The rule and limits were not, and all 24 saved pilot skies still gave the same links.

**Verdict, 24 December 2026: failed, two of four limits.** One run, 200 scrambled skies.

| Limit | Result | |
|---|---|---|
| Linker, at least 90% at each distance | 91 / 97 / 99 / 99% at 40 / 60 / 90 / 130 AU | passed |
| Reach, at least 50% at 90 and 130 AU | 62% and 71% | passed |
| At most 2% mixed links | 8.8% (103 of 1,173) | failed |
| Chance links over the sparse sky below 1 at 95% | 17 in 200 skies: 2.1 expected, at most 3.2 | failed |

**It would also have missed real bodies.** 2010 FX86 and Dziewanna, two of the tuning bodies, are each in the catalogue on seven usable nights, but never on three within 60 days (188 and 77 days at best), so nothing started a link.

## The 200-day rule

Written on 24 December 2026, after both rules above had failed. It was shaped on the five sparse patches already used, on 2010 FX86 and on Dziewanna, so none of those can test it.

**Rule** ([`detections.py`](../scripts/south/detections.py), [`search.py`](../scripts/south/search.py), [`triples.c`](../scripts/south/triples.c)):

1. **Leave out noisy exposures:** more than 60 one-night detections per CCD. That was 11 of 2,117 in the used patches.
2. **Ask for a second sighting:** if at least four exposures of a night cover a source and are 0.3 mag deeper than it, it must be in two of them.
3. **Start** from three nights spanning 5–200 days that fit one body at 35–150 AU on a bound orbit, **radial speed included**, with at most 0.4″ left over. Before, starts spanned 60 days and ignored radial speed. At 37 AU a radial speed of a fifth of the orbital speed throws the middle night off by 1.1″ over 60 days and 2.5″ over 200; the Sun's pull adds under 0.1″.
4. **Follow** each start to at least three more nights in any year, as before: 0.07″, 3.5 sigma.
5. **Claim leftovers:** a link of 12 nights, the most one fit holds, also takes the other nights on its orbit, so that one body makes one link.

**What it does on the used patches (not a test):**

| | Ordinary | Sparse a | Sparse b | Sparse c | Sparse d |
|---|---:|---:|---:|---:|---:|
| Bodies with six nights that were linked, lowest of the four distances | 99% | 96% | 98% | 99% | 96% |
| All bodies linked, 40 / 60 AU | 23 / 46% | 26 / 43% | 41 / 63% | 29 / 49% | 37 / 62% |
| All bodies linked, 90 / 130 AU | 60 / 76% | 70 / 75% | 77 / 82% | 69 / 80% | 77 / 82% |
| Mixed links | 0% | 0.5% | 0.8% | 0% | 1.4% |
| Chance links in scrambled skies | 0 in 15 | 0 in 40 | 0 in 20 | 0 in 40 | 0 in 40 |
| Time per sky | 14 s | 2 s | 9 s | 0.5 s | 6 s |

2010 FX86 and Dziewanna are both linked on all seven nights without a stray detection, at 46.28 and 36.65 AU.

### Test

**Fresh patches (4° × 4°), not downloaded yet, about 66 MB:** RA 184.78° Dec −44° and RA 219.08° Dec −36°. A fixed seed picked them from the sparse patches of which at least half can be searched, clear of all used patches and of the ten blind bodies. They have 106 and 101 exposures, fewer than any used patch but the ordinary one.

**Pass, all four, both patches together, in one run of [`night_test.py`](../scripts/south/night_test.py):**

1. **Linker:** at least 90% of the simulated bodies with six nights, three of them spanning 5–200 days, are linked at each of 40, 60, 90 and 130 AU.
2. **Reach:** at least 50% of all simulated bodies at 90 AU and at 130 AU are linked, whatever nights they have.
3. **Mixing:** at most 2% of the links that hold a simulated body mix it with anything else.
4. **Chance:** 100 scrambled skies per patch; the 95% upper limit per patch times 25 patches stays below 1. That allows three links in all.

- Real links in the fresh patches are neither counted nor looked at.
- **After a pass,** the blind known bodies come next, before any search. Their number must be counted again from real CCDs and real detections: the 17 known bodies above came from whole exposure discs, which is too generous.
- **After a fail,** this rule is not changed and retried on the same patches.

**Verdict, 24 December 2026: failed, one of four limits.** One run, 387,041 detections, 200 scrambled skies.

| Limit | Result | |
|---|---|---|
| Linker, at least 90% at each distance | 93 / 99 / 100 / 99% at 40 / 60 / 90 / 130 AU | passed |
| Reach, at least 50% at 90 and 130 AU | **42%** and 56% (10% at 40 AU, 29% at 60 AU) | failed |
| At most 2% mixed links | 0 of 1,371 | passed |
| Chance links over the sparse sky below 1 at 95% | none in 200 skies, at most 0.4 | passed |

The linker finds nearly every body that has six nights. In these patches, with 21 and 24 nights of images, only 11–57% of the bodies have them.

### How many nights to ask for

Measured on 24 December 2026 with the 200-day rule on five used patches (three well covered, two thinly), 500 simulated bodies per distance and patch. This compares settings; it is not a test.

| Nights | Bodies found, mean of 40 / 60 / 90 / 130 AU | ... at each distance | False links per search of 25 patches | Scrambled skies | Seconds per sky |
|---|---:|---|---:|---:|---:|
| 4 | 58% | 33 / 56 / 69 / 75% | about 17,000 | 45 | 7.1 |
| 5 | 55% | 29 / 52 / 66 / 74% | 3.4 (at most 4.8) | 175 | 4.4 |
| 6 | 49% | 22 / 43 / 60 / 71% | 0 (at most 0.14) | 530 | 4.4 |
| 7 | 41% | 15 / 35 / 51 / 63% | 0 (at most 1.7) | 45 | 4.5 |
| 8 | 33% | 10 / 26 / 41 / 54% | 0 (at most 1.7) | 45 | 4.4 |

"At most" is the 95% upper limit. Seconds are the mean of four of the sparse patches, with nothing else on the GPU. In the two thin patches five nights finds 40% and six 34%, against 65% and 59% in the well-covered ones.

### Is the simulation realistic?

Checked on 24 December 2026 against real detections. **It is too optimistic: the catalogue misses whole nights of moving bodies, and the simulation does not.** The verdicts above stand as written; their shares of bodies found come from the old simulation. [The new one](#the-new-simulation) has replaced it in the code.

| Assumption | Real data | Effect |
|---|---|---|
| Position scatter 0.065″ | Stars of V 21–22.5: 0.042″, and 0.08″ near the depth limit | None |
| Brightness scatter 0.10 mag | 0.08 mag; 3% of detections are off by more than 0.3 mag | None |
| Loss rate by brightness, from stars seen at least three times | The same without that selection | None |
| Catalogue's own brightness limits and merging within 0.5″, not simulated | Added | None |
| Orbits in random directions | Speeds and inclinations of known bodies beyond 36 AU | Fewer found at 40–60 AU |
| Each exposure lost on its own, 11% | Bright known asteroids: 73% of 333 places are in the catalogue, against 89% simulated. 2010 FX86 and Dziewanna: 5 of 19 nights missing whole, 1 expected | **Large** |
| Bodies end at the patch edge | A real search follows them into neighbouring patches | Works the other way |

Bodies found with six nights, four patches, 500 bodies per distance and patch:

| | 40 AU | 60 AU | 90 AU | 130 AU |
|---|---:|---:|---:|---:|
| Well covered, as simulated until now | 28% | 48% | 66% | 79% |
| Well covered, realistic with 20% of nights missing | 13% | 25% | 49% | 62% |
| Thin, as simulated until now | 11% | 24% | 47% | 54% |
| Thin, realistic with 20% of nights missing | 3% | 10% | 24% | 34% |

- **The linker is unaffected:** 94–100% of the bodies with enough nights are still linked, and mixed links stay below 0.3%.
- **Missing nights:** the exposures are good (87% of their stars are there), and at the two missed asteroid places that could be looked up neither the measurement nor the object table has anything. The cause is unknown. The 20% rests on two known bodies and on asteroids mostly from one patch; with 30% the shares fall by another quarter or so.
- **Patch edge:** counting nights only, the share of bodies with six nights would rise from 23 / 42 / 59 / 73% to 50 / 72 / 82 / 89% if they could be followed beyond the patch. That is an upper limit: it assumes that all neighbouring sky is searched.
- **Brightness:** V 21–22.5 means H 5.0–6.5 at 40 AU, 3.3–4.8 at 60 AU, 1.5–3.0 at 90 AU and below 1.4 at 130 AU. Few such bodies exist at 90 AU and beyond, so the shares at 40–60 AU matter most. Bodies with H < 5 at 40 AU are brighter than any simulated here.

### The new simulation

Written on 24 December 2026: [`simulation.py`](../scripts/south/simulation.py) and [`coverage.py`](../scripts/south/coverage.py). Real detections load exactly as before, row for row.

1. **Real orbits:** speed and radial share of one of the 100 known bodies nearest in distance, and the inclination of a known body that reaches this latitude.
2. **Missing nights:** each body misses 20% of its nights whole.
3. **Dwarf-planet brightnesses:** H between −1.2 and 5 and V at most 22.5, growing 10^0.6 per magnitude, as known bodies do between H 3 and 5.
4. **Beyond the patch:** a body goes on for up to 12° through the sky to be searched (401 deg² for the table below, 326 since the [joined test](#joined-test); [`west_cells.csv`](../scripts/south/west_cells.csv)), at the real exposures there and with DECam's fixed CCD layout.

Bodies found with the 200-day rule, six used patches, 500 bodies per distance and patch. This is not a test, and it changes no verdict:

| | 40 AU | 60 AU | 90 AU | 130 AU |
|---|---:|---:|---:|---:|
| Well covered (sparse a–d) | 56% | 66% | 75% | 79% |
| ... if bodies end at the patch edge | 17% | 37% | 56% | 68% |
| Thin (fresh a, b) | 18% | 23% | 32% | 37% |
| ... if bodies end at the patch edge | 2% | 10% | 24% | 31% |

- **Linker:** 98–100% of the bodies with enough nights are linked, and 18 of 6,628 links are mixed.
- **The search must link neighbouring patches together** to reach the upper rows. Patch by patch it reaches only the lower ones.
- **Not covered:** no real detections are loaded beyond the patch, so mixed links there are not counted. Chance links must be measured again on joined patches. The 20% of missing nights is as uncertain as before.

## Five nights and the visibility check

Written on 24 December 2026, shaped on the used patches with [the new simulation](#the-new-simulation). It replaces step 4 of the 200-day rule in the code. It passed the [joined test](#joined-test) on fresh sky.

1. **Five nights** are enough: the start and two more, instead of three more.
2. **Seen often enough** ([`visibility.py`](../scripts/south/visibility.py)): the orbit says which nights should show the body. A link is dropped if a real body would be seen on so few of them less than 1% of the time, allowing for 30% missing nights.
3. **Five-night links** must also reach 10% in fit, brightness and visibility taken together (Fisher's method).

| | Well covered: before | now | Thin: before | now |
|---|---:|---:|---:|---:|
| Bodies found at 40 AU | 56% | 66% | 18% | 21% |
| 60 AU | 66% | 73% | 23% | 29% |
| 90 AU | 75% | 78% | 32% | 39% |
| 130 AU | 79% | 82% | 37% | 44% |

- **Chance links:** 1 in 200 new scrambled skies of the well-covered patches, so 0.13 in a search of 25 patches and at most 0.6 at 95%. Without steps 2 and 3 it was 30 in 200. The thin patches gave none in 30.
- **Mixed links:** 25 of 6,001 in the well-covered patches.
- **Cost of the checks:** none of 539 simulated five-night bodies is lost by step 2 and 0.6% by step 3, or 1.5% if their brightness varies. 2010 FX86 (7 of 10 nights) and Dziewanna (7 of 9) pass easily.
- **Not joined yet:** chance links were counted in single patches, without the sky beyond.

**Tried and left out:** a 400-day window finds 5–7 points more but takes 10–30 times as long. Keeping the noisy exposures of `fresh_a` finds 10 points more there but gives 8 chance links in 20 skies.

**Speed,** same skies before and after:

| | sparse c | sparse d | fresh b |
|---|---:|---:|---:|
| Link one scrambled sky | 0.8 → 0.7 s | 6.3 → 4.0 s | 22.7 → 13.2 s |
| Link a sky with 2,000 bodies planted | 11 → 8 s | 39 → 19 s | 61 → 37 s |
| Simulate 2,000 bodies | 29 → 5 s | 53 → 6 s | 19 → 4 s |

The GPU step that looks for further nights now runs once instead of twice, with identical results. All bodies' orbits are integrated together, within 0.001″ of the trusted solver.

### Joined test

Written on 24 December 2026, before the sky below was downloaded.

**Smaller search area: 326 deg², down from 401.** A cell is searched only if at least half of the bodies at 40 and 60 AU are expected to have five usable nights. That comes from the exposure list alone, without any detection ([`west_cells.csv`](../scripts/south/west_cells.csv)). The 75 cells left out find 32% on average against 76% in the rest, so this gives up about 9% of the expected finds. It drops the kind of thin sky that failed the 200-day test, so a pass says nothing about such sky.

**Fresh sky:** one block of 8° × 8° at RA 204.12°, Dec −34°, the size of four neighbouring patches, linked as one. A fixed seed picked it from the 10 positions that touch no used patch and have at least 80% of their cells in the search. These 10 overlap, so they are nearly the same sky. About 72 / 79 / 82% of bodies at 40 / 60 / 90 AU should have enough nights there.

**Size:** 848,355 detections, about 144 MB as the archive sends them, plus a few MB of CCD outlines, exposures and stars. None of it is on this Mac.

**Pass, all five, in one run of [`night_test.py`](../scripts/south/night_test.py) `joined`:**

1. **Linker:** at least 90% of the simulated bodies with enough nights are linked, at each of 40, 60, 90 and 130 AU.
2. **Reach (TPR):** at least 60% of all simulated bodies are linked, at each of the four distances, whatever nights they have.
3. **Mixing:** at most 2% of the links that hold a simulated body mix it with anything else.
4. **Chance (false links):** 60 scrambled skies; the 95% upper limit, scaled from 64 to 326 deg², stays below 1 for the whole search. That allows five links in all.
5. **Runtime:** at most 60 s per scrambled sky on this Mac, with nothing else on the GPU.

- **Why 60%:** the four well-covered used patches give 62 / 73 / 80 / 82% with the smaller area, so the block can miss the limit at 40 AU.
- **Trial on used sky, not a test:** those four patches linked as one sky (64 deg²) took 21 s per scrambled sky and gave no chance link in 6.
- **Bodies that leave the block** go on through the rest of the search area as before. No real detections are loaded there, so mixed links there are not counted.
- **Four of the ten blind known bodies cross the block.** Links made only of real detections are neither counted nor looked at, so they stay blind.
- **After a pass,** the blind known bodies come next, before any search. **After a fail,** the rule is not changed and retried on this block.

**Verdict, 25 December 2026: passed, all five limits.** One run, 848,354 detections, code and plan unchanged since the limits were set.

| Limit | Result at 40 / 60 / 90 / 130 AU | |
|---|---|---|
| Linker, at least 90% at each distance | 97 / 99.5 / 99.5 / 99% | passed |
| Reach, at least 60% at each distance | **61** / 76 / 74 / 79% | passed, barely at 40 AU |
| At most 2% mixed links | 1 of 1,454 | passed |
| Chance links in the search below 1 at 95% | 4 in 60 skies: 0.34 expected, at most 0.78 | passed |
| At most 60 s per scrambled sky | 36 s | passed |

- **40 AU is a close call:** 305 of 500 bodies were found and 300 were needed. The error on that share is about 2 points.
- **All four chance links have five nights.** With 0.34 expected in the search, about as many as real undiscovered bodies, a five-night link means little until images confirm it. Links of six or more nights are much safer.
- **Data:** the archive counted one detection more than it delivered. The cause is unknown.

### A narrower strip, for a faster linker

Tried and built on 25 December 2026, on used patches. When a start is followed to other nights, detections are picked up in a strip at least 80″ wide on each side (`Rule.floor` 20″ times 4 sigma). Same skies and the same 4,000 simulated bodies per patch at every width:

| `Rule.floor` | Bodies lost, sparse c / d | Detections picked up in 6 scrambled skies, sparse c / d |
|---|---:|---:|
| 20″ (in the joined test) | – | 356,488 / 13,064,617 |
| 10″ | 0 / 0 | 118,329 / 3,514,203 |
| **5″ (now in the code)** | 0 / 0 | 57,951 / 1,085,351 |
| 2″ | 0 / 0 | 40,300 / 393,246 |

5″ leaves room for errors larger than the simulated ones. A narrower strip alone saves no time; the new lookup does. `season_gpu.reach` now sorts each night into cells, predicts a start once per night and opens only the cells its strip crosses. Before, it checked every group of detections for every start.

**The rule that passed the joined test is unchanged in effect:** the old and new code made exactly the same links on all eight used areas, 9,663 with simulated bodies and 1 in 24 scrambled skies. The code of the test itself is kept in `work/south-dwarf/joined_code/`.

| Seconds for one sky, old → new | Scrambled | With 2,000 simulated bodies |
|---|---:|---:|
| Quiet (`sparse_c`) | 0.5 → 0.2 | 8 → 8 |
| Busy (`sparse_d`) | 4.9 → 1.6 | 25 → 10 |
| Slowest patch (`fresh_b`) | 13 → 4 | 34 → 12 |
| Joined block, 64 deg² | 54 → 14 | 85 → 22 |

The download was running at the same time. The old and new lookups can differ by rounding for detections on the very edge of the strip, about 1 in 1,000; none changed a link.

## The search of the west

Written 25 December 2026, about 01:30, before any link of the whole area was seen. The rule is the one that passed the joined test. Since then only the speed changed: the links were identical on eight used areas, and the starts identical up to rounding.

**One sky.** All sparse-sky patches and tiles are linked together ([`area.py`](../scripts/south/area.py)): about 418 deg² of detections, 326 of them counted as searched. The area is too wide for one flat map, so there are four, each with every detection within 17° of its centre. A link may only start on the map whose centre is nearest to its first detection.

**Order** ([`run.py`](../scripts/south/run.py)):

1. `clean`, then `control`: simulated bodies over the whole area, and 20 scrambled skies. These measure the search and have no pass limit, except that the code is repaired first if it links less than 95% of the simulated bodies with enough nights.
2. **Freeze:** checksums and a copy of the code.
3. `link` writes the links to a file and shows nothing.
4. `known`: JPL Horizons gives the places of the 17 known bodies on the exposures that may show them. A detection within 2″ is the body's. **Limit: at least 80% of the blind bodies with enough nights are linked.** A body counts as linked if a link holds only its detections. If fewer than three blind bodies have enough nights, the test says little, and the result is reported that way.
5. Only after a pass are the links opened and [checked](#checking-a-find). After a fail they stay closed and this sky becomes development sky.

**What counts as a lead:** every link of five or more nights beyond 35 AU that is not a known object. Links are listed with their brightness, distance, and how many nights should have shown them but did not.

### Results before opening the links

- **Simulated bodies:** 594 / 720 / 762 / 768 of 1,000 linked at 40 / 60 / 90 / 130 AU, which is 98.7 / 98.9 / 99.5 / 99.0% of those with enough nights. 8 of 1,430 links mixed bodies.
- **The blind test could not be made.** None of the ten blind bodies has enough nights; nine have no detection at all. They were a poor choice: most were found in 2026 and followed for a few weeks, so their places in 2013–2019 are unknown by up to degrees, or they are fainter than V 22.7, where the download stops.
- **What known bodies do say:** all four distant bodies in the area with good orbits and V below 22 (Dziewanna, 2010 EL139, 2010 FX86, 2011 HO60) are in the catalogue, within 0.1″ of their predicted places, on 15 of the 18 nights that should show them. The simulation loses 20% of nights. Only Dziewanna has enough nights, and it is linked.
- **Decision:** the test neither passed nor failed, so the links are opened, on the strength of the joined test. The search is therefore not confirmed on blind known bodies, and any null result has to say so.

### Result

**25 December 2026: nothing new.** The real sky has two links, both of real bodies:

| Link | Nights | Distance | V | H | What it is |
|---|---:|---:|---:|---:|---|
| 1 | 7, over 312 days | 41.1 AU | 21.9 | 5.8 | GCT0229 on [Skydex](https://skydex.org/gct-archive-407-tnos), the same orbit within its error and the same first night. A clean point source in the pictures of all seven nights |
| 2 | 6, over 3.6 years | 36.4 AU | 20.0 | 4.4 | Dziewanna |

- No body posted by others or in the MPC catalogue has enough nights here and was missed.
- **Chance links were more frequent than the joined test predicted:** 18 in 20 scrambled skies, 0.9 per search and at most 1.33 at 95%, against 0.34 and at most 0.78. That would have failed the limit of one. All 18 have five nights, and the real sky has no five-night link, so the result does not depend on it.
- **Link 1 also tested the pictures:** eight other nights were chosen from its orbit; seven had a chip there, and all seven show it within 0.9″ of the predicted place (2013–2018). None of 2,000 displaced searches did as well.
- **Fewer nights would not help:** in the simulation, asking for four instead of five nights adds 1–4 points of reach. Sky is the limit, not nights.
- **Compare orbits with Skydex tables too:** GCT0229 has no positions there, only an orbit, so the comparison by position missed it.

## Around the Milky Way

Written 25 December 2026, about 02:30, before any detection of the search tiles was looked at.

**Why here.** Orbits of the 136 known bodies with H < 5 were given random phases, dropped where older surveys would have found them, and followed through the catalogue's exposures. About 1.9–2.7 undiscovered ones could be found in the far south outside the searched west, against 0.3–0.5 inside it. More than half lie within 15° of the Galactic plane, where older surveys stopped at brighter limits. Both 2026 ED138 and DTN0001 lie there. The ranges assume that older surveys were complete to V 20.8 or V 21.4 away from the plane, and 0.9–1.6 mag less near it.

**Sky:** the 300 most promising square degrees of RA 222–290°, Dec −52° to −28° ([`plane_tiles.csv`](../scripts/south/plane_tiles.csv), [`plane.py`](../scripts/south/plane.py)). 18 of them, in two blocks picked by a fixed seed, are for development. The other 282 are the search and should hold about 1.0 findable body, 0.7 by the cautious estimate.

**Rule:** that of the west, with two changes tuned on the development blocks:

- **Only detections brighter than V 22.** That keeps about 90% of the findable bodies.
- **A lead needs six nights or more.** This costs about 5% of the findable bodies, which mostly have 9–11 nights. Five-night links are listed apart and mean nothing without pictures.

| Development block | Exposures over a place | Bodies with five nights that are in a link | Mixed links | Chance links per sky, five nights | six or more |
|---|---:|---|---:|---:|---:|
| RA 260.6° Dec −39.5° | 37 | 98–100% | 6% | 0.1 | 0 in 20 skies |
| RA 273.0° Dec −31.5° | 93 | 98–100% | 7% | 12 | 0 in 5 skies |

The numbers are for the noise limit of 60 one-night detections per CCD, as in the west. Limits of 100 and 300 reach slightly more bodies but give 3 to 14 times more chance links.

**Faster starts:** three detections now also need magnitudes that can belong to one body (each pair within 3.3 sigma, with 0.2 mag for rotation and colour). It halves the time of the dense block, 34 to 19 s, and changes no simulated body's link.

A mixed link is a body plus, as a rule, one stray detection. It still leads to the body, so it counts as found here.

**Test, on the 282 search tiles as one sky, before the real links are opened. Pass, both:**

1. At least 90% of the simulated bodies with six nights, three of them spanning 5–200 days, are in a link with at least five of their own detections, at each of 40, 60, 90 and 130 AU.
2. Fewer than one chance link of six or more nights per search, at 95%, from at least 10 scrambled skies.

After a pass the links are opened and [checked](#checking-a-find). After a fail they stay closed.

**Seen before the test:** a dry run at 02:34 linked one scrambled copy of the first 106 search tiles, to find bugs. It gave two five-night chance links and none of six. No simulated body and no real link of these tiles was looked at, and the rule did not change afterwards.

### First run, spoiled by a loading error

**25 December, 03:25–04:15.** The run passed both parts (98–100% of the bodies linked, no six-night chance link in 10 skies) and the real sky gave no link of six nights. It gave 120 five-night links, as many as chance (103–138 per scrambled sky). None matches a known body.

**The error:** the downloaded tiles and the joined file lay in one folder, and the loader read both. Most detections entered twice. An exposure then looked twice as noisy as it was, so good exposures were left out, and a flash seen by one of several exposures passed as seen twice. 1.00 million different detections were used instead of 1.31 million. The west and the development blocks have no copies.

**The repeat** (written 04:34, before it ran) uses the same rule, tiles and pass limits. Only the folder changed, and the loader now refuses copies. The test on simulated bodies and scrambled skies is repeated before the links are opened again. This sky has been seen once, so it is no longer untouched; since the first run gave no lead, nothing in it could steer the rule.

### Result

**25 December, 04:45: nothing found.** The repeat passed its test, and the real sky has no link of six nights.

| | Spoiled first run | Repeat |
|---|---:|---:|
| Different detections used | 1.00 million | 1.31 million |
| Simulated bodies linked at 40 / 60 / 90 / 130 AU | 24 / 21 / 28 / 31% | 27 / 25 / 34 / 37% |
| ... of those with six nights | 99 / 100 / 100 / 98% | 98 / 98 / 99 / 97% |
| Mixed links | 26 of 542 | 43 of 653 |
| Chance links of six nights, 10 scrambled skies | 0 (at most 0.3 per search) | 0 (at most 0.3 per search) |
| Chance links of five nights per sky | 118 | 14 |
| Time per sky | 6 min | 1 min |

**Five-night links:** 17, against 8–19 in scrambled skies. Four have orbits like those of real distant bodies (perihelion beyond 25 AU, inclination below 45°). Pictures from 7–8 other nights each, deep enough to show them easily, are empty at all four predicted places. None is real.

### The catalogue leaves moving bodies out

**This makes the null result near the Milky Way much weaker than its test says.** Ixion and 2026 ED138 (both V 19.6) crossed the searched tiles on five or six nights each. The catalogue lists them on only three and one of those nights. Both are plain in the pictures, at 70–110 sigma.

**Cause:** where a field has several exposures, the archive's pipeline masks whatever only one of them shows ("transient": mask code 7, or flag 128 in files of pipeline versions before 3.5, from 2013 to mid-2014). The catalogue skips masked pixels. A slow body has moved between the exposures, so it is masked like a cosmic ray.

**How much is lost,** from known asteroids that [SkyBoT](https://ssp.imcce.fr/webservices/skybot/) places in a random sample of exposures, at least 0.5 mag above each exposure's limit:

| | West | Milky Way |
|---|---:|---:|
| Asteroids checked, in 92 exposures each | 806 | 1,386 |
| In the catalogue | 70% | 30% |
| Average exposure (of 72 and 81 with three asteroids or more) without another of its filter within 3 days | 87% | 64% |
| Average exposure with others | 53% | 34% |

**What it means for the searches.** The simulation kept about 87% per exposure and dropped 20% of nights whole, an allowance for [missing nights](#is-the-simulation-realistic) whose cause was unknown. This is the cause. With the measured losses in place of that allowance, the share of simulated bodies linked, averaged over the four distances, is:

| | As tested | With the measured losses |
|---|---:|---:|
| West | 70% | 74% |
| Milky Way, first 282 square degrees | 28% | **15%** |

The west result stands. The Milky Way search was about half as good as its test says, so a body there may well have been missed. Losses are drawn for each exposure alone; if neighbouring exposures lose the same bodies, the shares are lower.

**The masks could fill the gap.** They mark just the sources seen once.

- **Right places:** six of nine pictures of Ixion and ED138 mask the body, with the centre of the mark within 0.02–0.21″ of its true place.
- **What the catalogue lacks:** in 50 of the Milky Way exposures, with 840 known asteroids, the catalogue has 27% and the masks mark 38%. Together they have 59%. A random place is marked in 0.6% of cases, 4% in the old masks. (First counted without the old flag as 31% marked and 57% together. The catalogue keeps most bodies that the old flag marks, so the old masks add little.)
- **Reach near the Milky Way:** 24% with both (computed before the old flag was counted), against 15% with the catalogue alone.
- **Cost:** a mask file is about 10 MB per exposure, against 350 MB for its picture. All exposures of the west and the Milky Way tiles come to about 0.2 TB of masks, against 7 TB of pictures.
- **Open problem:** masked chips have about 20 round marks each at the median of 90 or so, most of them not asteroids. That is several times denser than the cleaned catalogue, and a mask has no brightness. The marked places need to be measured in the pictures before linking.

Measured with [`kept_asteroids.py`](../scripts/south/kept_asteroids.py).

### Pilot: measuring the masked marks

Written and run on 25 December 2026. The rule for a starlike mark was fixed before the run. Nothing was linked.

**Result: the marks work in masks made since August 2014, and not in older ones.** Known asteroids of the block brighter than V 20.8 and at least 0.5 mag above the exposure's limit, against SkyBoT. [Fainter ones are rarely marked](#linking-with-the-marks):

| Pictures taken | Asteroids | In the catalogue | Starlike mark | Either | Starlike marks per marked chip |
|---|---:|---:|---:|---:|---:|
| August 2014 or later | 754 | 41% | 29% | **70%** | median 1, mean 1.6 |
| Before (mostly June 2014) | 583 | 67% | 52% | 73% | median 56, mean 277 |

- **New masks:** no asteroid was both in the catalogue and marked in the first 494 checked, so the marks are pure gain. They are also cleaner than the catalogue, which has 14 starlike one-night detections per chip there on average.
- **Old masks:** they add 6 points for hundreds of false marks per chip. Leave them out.
- **Ten exposures are missing:** their pictures failed the archive's checksum twice (eight from June 2014, two from 27 April 2015).
- **What it took:** 17 minutes, 42.8 GB read, $0.53. The estimate had been $0.40.
- **Places:** asteroids lie a median of 1.7″ from the computed place, which includes SkyBoT's own error.

- **All of the first 282 square degrees:** 4,682 exposures since August 2014, at most 1.3 TB to read. At the pilot's rates that is about $12–16 and 6–8 hours. Two things need changing first: the 90-minute limit of a worker, and `mark_jobs.py`, which runs out of memory on an area this large because it loads every detection to find noisy exposures.

[`mark_results.py`](../scripts/south/mark_results.py) repeats the count. What follows was written before the run.

**What it does.** For each exposure of the practice block `develop_a` (9 square degrees), a Modal worker reads the header, then the mask, then the pictures of only those chips whose mask has marks. It measures each mark's place, brightness and shape, and up to 60 stars per chip the same way, to tie both to the catalogue. Only these tables come back, about 0.1 MB per exposure. Nothing is linked.

| | |
|---|---|
| Exposures | 279 with 7,224 chips over the block, none of them on this Mac or on Drive. The 415 named before counted all exposures near the block |
| Read from the archive | about 40 GB expected, at most 58 GB; a cap of 70 GB includes retries |
| Workers | 4, each with 4 cores and 6 GiB, in US West |
| Time | about 10 to 35 minutes |
| Cost | about $0.40 expected, $1 with a slow archive, just under $3 if all workers ran into their 90-minute limit |

Prices are [Modal's](https://modal.com/pricing) of 25 December: $0.0000131 per core and second, $0.00000222 per GiB and second, times 1.75 for US West.

**Checked on this Mac:**

- **Known bodies:** in 57 of the 77 pictures already here, for which SkyBoT answered, nine known bodies lie under a mark. All nine are measured within 2″ of their computed places, Ixion within 0.3″, with the width of a star (0.98–1.03 of it) and S/N of 50 or more.
- **Junk:** marked chips have 29 marks at the median. One of them is shaped like a star (mean 10, because a few chips are crowded). Those shape limits were chosen on these same pictures.
- **The worker itself:** packed as Modal packs it and run in a clean environment on 38 real chips from a stand-in archive. Workers, network and prices on Modal are untested.

**To run it:**

```bash
PYTHONPATH=scripts/common .venv/bin/python -B -m scripts.south.mark_jobs develop_a
uv run --no-project --with modal==1.6.3 python -B scripts/south/marks_modal.py data/south_dwarf/marks/develop_a/jobs.json data/south_dwarf/marks/develop_a 70
```

**What the pilot has to show** before a larger run: how many known asteroids of the block are measured at their places, and how many starlike marks per chip are left for the linker.

### Linking with the marks

**Result, 25 December 2026: worth a full run by all three measures.** The marks add about four found bodies to every nine that the catalogue gives alone, and no false links.

| | Catalogue alone | With marks |
|---|---:|---:|
| Simulated bodies in a link of six nights or more, 40 / 60 / 90 / 130 AU | 1.6 / 4.8 / 12.1 / 17.5% | 4.0 / 8.2 / 17.7 / 21.2% |
| ... mean of 8,000 bodies | 9.0% | **12.8%** (1.42 times; 1.37–1.48 at 95%) |
| Bodies with enough nights that are linked, lowest distance | 99% | 99% |
| Chance links of six nights in 1,000 scrambled skies | 0 | 0 (at most 0.1 per search of 282 square degrees at 95%) |
| Chance links of five nights in the same skies | 44 | 44 |

- **Over the first 282 square degrees** the same losses give 14% and **23%** (2,000 bodies, linked without the real detections). The practice block is poorer because it has fewer good nights.
- **What a full run could add:** about 0.3 undiscovered body with H < 5, or 0.2 by the cautious estimate. This scales the 1.0 (0.7) of [the plan](#around-the-milky-way), which assumed 28% found, by the 9 points gained.
- **Where the gain is:** 40 AU, and bodies brighter than V 20, of which 17% instead of 4% are found in the block. Between V 21.5 and 22 it is 8% instead of 6%.
- **Real bodies:** marks from the few pictures already on this Mac raise Ixion and 2026 ED138 from one usable night to three each. All four new nights lie within 0.2″ of the computed place. Three nights are too few for a link, so no real body has been linked with marks yet. No known distant body crossed the practice block.
- **The real block** has no link of five nights or more, with or without marks.
- **Assumed:** a slow body is lost like an asteroid of the same brightness, and each exposure loses it independently of the others.

What follows was written about 11:40, before anything was linked with marks. Runs on this Mac on the practice block `develop_a`, with [`mark_links.py`](../scripts/south/mark_links.py).

**Seen while preparing it: only bright bodies are marked.** The pipeline masks what stands far above the noise, S/N of about 40 or more. The 70% above is for asteroids brighter than V 20.8, most of them far above the limit of their exposure. In masks since August 2014, asteroids brighter than V 21.5:

| Magnitudes above the exposure's limit | Asteroids | In the catalogue | Starlike mark | Either |
|---|---:|---:|---:|---:|
| more than 3 | 220 | 39% | 42% | 81% |
| 2.5–3 | 107 | 39% | 41% | 80% |
| 2–2.5 | 164 | 37% | 37% | 74% |
| 1.5–2 | 254 | 47% | 17% | 64% |
| 1–1.5 | 335 | 51% | 10% | 61% |
| 0.5–1 | 205 | 35% | 0% | 35% |

Half of the simulated bodies at 60 AU and beyond are fainter than V 21.4, and the best exposures here reach V 22.5–22.7. So the gain may be small there.

**The marks fit the catalogue:** measured stars lie within 0.1″ of the catalogue's places in every exposure that could be compared (0.02″ of scatter within one). Brightness is tied by each exposure's catalogue depth, to 0.12 mag in 19 exposures.

**Test:**

- Starlike marks of the exposures since August 2014 join the catalogue's one-night detections. The Milky Way rule is unchanged: V < 22, a lead needs six nights.
- Simulated bodies are lost as real asteroids of the same period, similar brightness and, where possible, the same exposure or night were lost. The same bodies are linked with the catalogue alone and with the marks.
- Chance links come from scrambled copies of the block, with and without marks.

**Worth a full run if all three hold:**

1. The share of simulated bodies in a link of six nights or more, averaged over 40, 60, 90 and 130 AU, rises by at least a quarter.
2. At least 90% of the bodies with enough nights are linked at each distance.
3. Fewer than one chance link of six or more nights per search at 95%, scaled from this block to 282 square degrees.

### The next 300 tiles

Written 25 December, 06:10, before any detection of these tiles was looked at. 296 of the 300 next most promising square degrees are searched together with the first 282, because a body may cross from one to the other. Rule, test and pass limits are those above. Expect little: the first search showed that the catalogue [leaves out most moving bodies here](#the-catalogue-leaves-moving-bodies-out).

**Result, 06:25: nothing found.** The rule passed its test on 578 square degrees: 98–100% of the simulated bodies with six nights were linked, and 10 scrambled skies gave one six-night chance link (at most 0.47 per search). The real sky has none.

It has 67 five-night links, somewhat more than the 40–60 of the scrambled skies. Six have orbits like those of real distant bodies. Three are links already ruled out above; the other three are absent from pictures of 6–8 other nights as well. The rest have orbits real distant bodies rarely have, and were not looked at in pictures.

## The sparse southern fields

Written 26 December 2026, before any detection of these tiles was looked at. Downloaded for a later search with the [multi-pass linker](../scripts/README.md#southern-catalogue-linking). Each patch gets its rule and test written down before it is linked. [Around RA 80°](#fields-around-ra-80-rule-and-test) is the first.

**Sky:** 2,238 tiles of 1 square degree south of Dec −20° ([`sparse_south_tiles.csv`](../scripts/south/sparse_south_tiles.csv), [`sparse_south.py`](../scripts/south/sparse_south.py)). They were chosen from the exposure list alone:

- outside the Dark Energy Survey and the searched areas, and more than 15° from E2,
- a median exposure under 180,000 sources, as in the west and east,
- at least five nights that show V 22, or six within 15° of the Galactic plane, spaced so that the linker can start at 60 AU.

**Downloaded:** all 2,238 tiles on 26 December 2026, 33.7 million detections, 3.3 GB over the network and 1.7 GB on disk in `data/south_dwarf/sparse_south_tiles/`. Every file opens, with the same columns and no repeated rows. A tile is chosen by the catalogue's average position of an object, so single detections can lie just outside it. 77 lie more than 1″ outside, up to 0.4°, and 75 of those are next to RA 0°.

**Not chosen:** about 2,200 square degrees that pass the night rule but are crowded. The nights are counted at tile centres, which gives a few points more sky than a finer map.

**May overlap** the [10,902 deg² search](https://skydex.org/decam-nsc-highlat-tnos-mpc-2026-11-17) of the same catalogue, whose footprint is not published.

### Fields around RA 80°: rule and test

Written 26 December 2026, 19:55, before any simulated body, scrambled sky or real link of this patch was seen. Known by then: detection counts, and that one scrambled plane needs about 5 minutes and 11 GB.

**Sky:** the 708 sparse tiles at RA 50–135°, Dec −64 to −20° (`ra80` in [`area.py`](../scripts/south/area.py)), on six tangent planes. 10.9 million detections, 2.7 million after cleaning, on 485 nights. Half of the tiles have 21 or more nights that show V 22, against 11 in the west, so chance links should be more frequent. The number of nights a lead needs is therefore measured, not assumed.

**Linker:** the [multi-pass search](../scripts/README.md#southern-catalogue-linking) with its settings unchanged, from a frozen copy of the code in `work/south-dwarf/ra80_code/`. Star losses come from the joined test's star table, as in the west and east.

**Order and limits:**

1. **Simulated bodies** ([`run.py`](../scripts/south/run.py) `ra80 bodies`): at least 95% of those with enough nights are linked at each of 40, 60, 90 and 130 AU, and at most 2% of the links are mixed. If this fails, the real sky is not linked.
2. **Five scrambled skies** (`ra80 chance`). They set the lead threshold: the smallest number of nights, from five up, at which the one-sided 95% upper limit on false links per search is below 1. With five skies that allows one false link in all.
3. **The real sky** (`ra80 link`), once, after both.

**What counts as a lead:** a link with at least that many nights that is not a known object. Within 15° of the Galactic plane (27 tiles) it needs at least six. Shorter links are counted but not followed up.

**Real bodies as a check:** known distant objects with good orbits, V below 22 and enough nights should be linked. This is reported and has no limit, because the number of such bodies is unknown.

**Amendment, 26 December 2026, 20:24: the local starts are left out.** The user decided this to save time. The limits and everything else stay as written, including the final choice between competing links, which belongs to the same step. The first run was stopped on its second plane of simulated bodies and starts again from the beginning. Seen by then: link counts only, 574 before and after the local starts on the first plane, where they took 471 of 746 seconds. The timing run, one scrambled plane outside the test, gave no links. No recovery rate, scrambled sky of the test or real link had been seen. The local starts find bodies with few nights spread over 1–4 years, so some of those may now be missed, and the simulated bodies will show how many.

**Simulated bodies, 26 December 2026: passed.** 99.7 / 99.2 / 99.5 / 99.3% of those with enough nights are linked at 40 / 60 / 90 / 130 AU, which is 73.8 / 75.0 / 79.6 / 85.2% of all. 3 of 1,593 links are mixed.

**Real sky, 26 December 2026: three links, no new body.** One scrambled sky was run and gave one false link, of five nights.

| Link | Nights | Result |
|---|---|---|
| 1 | 22, over 3.0 years | The known object (768325) 2015 BP519: same orbit size, tilt and node |
| 2 | 5, over 4.9 years | False. 16 nights have images on its path at least 0.5 mag deep enough, and 14 of them show no source there. Its orbit is also unlikely (inclination 103°, perihelion 2.4 AU) |
| 3 | 5, over 2.7 years | False, from images. The r exposure of 19 February 2017 should show it clearly and shows nothing |

2015 BP519 is the only MPC object beyond 30 AU and brighter than V 22.3 that has usable images here.

**Link 3 on images, 26 December 2026.** Seven DECam detectors, 40 MB. The rule was written before the download (`data/south_dwarf/pictures/ra80_2/rule.json`).

- **Main test, failed by the link:** at the predicted place in `c4d_170219_043511` there is no source. All 300 stars of the expected brightness planted on the same detector were found.
- **Two of the five linked detections are fixed sources:** those of 17 and 22 February 2017 are also at the same sky place on other nights.
- **The other three look like cosmic rays:** those of 12 May, 13 and 14 November 2019 are short, sharp streaks, not star-shaped (judged by eye, `seven.png` in the same folder).
- **No verdict from the g exposure** of 22 February 2017: it is too shallow, and only 158 of 300 planted stars were found.

### Fields around the West: rule and test

Written 26 December 2026, 21:26, before any simulated body, test sky or real link of this patch was seen. Known by then: detection counts, and one scrambled plane outside the test, run for timing (38 seconds, 3.7 GB, one five-night link).

**Sky:** the 937 sparse tiles at RA 135–250°, Dec −64 to −20° (`west_fields` in [`area.py`](../scripts/south/area.py)), on seven tangent planes. They surround the searched west and Milky Way blocks, whose detections are not loaded, so a body that crosses the border keeps only its nights inside the tiles. 13.8 million detections, 2.3 million after cleaning, on 410 nights. Half of the sky has 8 or more nights that show V 22, and 842 deg² have at least five.

**Linker:** the [multi-pass search](../scripts/README.md#southern-catalogue-linking) with its settings unchanged and all passes on, from a frozen copy of the code in `work/south-dwarf/west_fields_code/`. Star losses come from the joined test's star table, as in the west and east.

**Order and limits:**

1. **Simulated bodies** (`run.py west_fields bodies`): at least 95% of those with enough nights are linked at each of 40, 60, 90 and 130 AU, and at most 2% of the links are mixed. If this fails, the real sky is not linked.
2. **Ten scrambled skies** (`west_fields chance`). They set the lead threshold: the smallest number of nights, from five up, at which the one-sided 95% upper limit on false links per search is below 1. With ten skies that allows four false links in all.
3. **The real sky** (`west_fields link`), once, after both.

**What counts as a lead:** a link with at least that many nights that is not a known object. Within 15° of the Galactic plane (44 tiles) it needs at least six. Shorter links are counted and compared with known objects, but are not leads.

**Real bodies as a check:** known distant objects with good orbits, V below 22 and enough nights should be linked. This is reported and has no limit.

**Simulated bodies, 26 December 2026: failed on mixed links.** 98.2 / 98.0 / 99.3 / 98.5% of those with enough nights are linked at 40 / 60 / 90 / 130 AU, which passes and is 45.2 / 50.2 / 58.0 / 55.2% of all. But 24 of 1,057 links are mixed, 2.3% against the limit of 2%. The real sky has not been linked.

- **What the 24 are:** each is one simulated body with one or two stray real detections (one in 20, two in 4). None joins two bodies.
- **Where:** 23 have five to seven nights, out of 528 links that short. The other has 12, and 529 links have eight or more.

**Decision, 26 December 2026, 21:48: the real sky is linked despite the failed limit.** The user decided this before any real link was seen. The limit is unchanged and the test stays failed. Every single detection of a link that is followed up is checked, because a short link can hold a wrong one.

**Scrambled skies, 26 December 2026: a lead needs six nights.** Ten skies gave 55 false links of five nights (5.5 per search, at most 6.9 at 95%) and none of six or more (at most 0.3).

**Real sky, 26 December 2026: no lead, and one unmatched body on three nights.** 22 links:

| Links | Nights | What they are |
|---|---|---|
| 12 | 7–16 | All known: 2012 JH67, 2025 MX351, 2025 MD398, 2014 EZ51, Goibniu, 2015 KJ176, 2000 GP183, 2012 HG84, 2011 JF31, 2026 HM18, 2014 HF200 and 2012 HX87 |
| 3 | 5 | Known bodies with one or two stray nights: 2026 GS23 (four nights), 2013 JU63 and 2002 GJ32 (three each) |
| 1 | 5 | An unmatched body on three nights, [confirmed on images](#fields-around-the-west-rule-and-test), with two nights that are probably strays |
| 6 | 5 | False: absent from deep exposures of other nights, and 13 of 16 other deep exposures of the linked nights show nothing |

- **2025 MX351 and 2025 MD398** were settled by their positions on SkyDex: all 18 of each lie within 0.2″ of the link's orbit.
- **Known bodies as a check:** all eight numbered objects beyond 35 AU, V below 22.3, with at least five usable nights are linked. The search starts at 35 AU.
- **The unmatched body** has five VR exposures on each of 28 April, 29 April and 2 May 2014 (UTC), V 22.4, and moves as predicted within 0.25″. The three nights alone give 35–43 AU. The two later nights force an orbit with i = 70° and q = 8 AU, and four other exposures on one of them show nothing. No MPC orbit beyond 1.5 AU, unlinked MPC detection, SkyDex position or Giorgi detection moves with it. By the rule it is not a lead: three nights in five days do not fix an orbit. On other years' nights its place is uncertain by degrees. Its images were checked next.
- **Not covered:** nights in the neighbouring west and Milky Way blocks were not loaded.

**The unmatched body on images, 26 December 2026: a detection, not ready to report.** The [standard](detection-standard.md) grades it so: all three nights prove themselves, but there is no second season and the arc is four days.

- **Seen in all 14 images** that could be used, as sharp as the stars. Each night's place was predicted from the other two nights. The same spots are empty on the other nights, and none of 2,000 displaced tracks shows a source in more than 5 of the 14. The archive's file of the 15th image (`c4d_140429_051956`) is damaged.
- **The check as first coded failed, for reasons that have nothing to do with the body.** It skipped pixels flagged 128, the archive's mark for transients, and took the header's brightness scale, which is 0.70 mag fainter than the catalogue's. It recognised 1% of 206 other one-night sources in these images. With both fixed, after the pixels were seen, it recognises 86%.
- **One written limit is still not met:** on a single night 0.4–2.4% of displaced places pass, against 0.1%, because fixed stars lie there. The empty places and the track over three nights rule fixed stars out.
- **Distance:** 35–43 AU from Earth (95% of the orbits bound to the Sun that fit the three nights), H about 6–7. The orbit's size, shape and class are not known.
- **No other image of it is known from February to August 2014:** none of 10,101 public DECam exposures in this part of the sky covers its path. Rule, measurements and pictures are local, in `data/south_dwarf/pictures/west_16/`.

**The same body in other years, 26 December 2026: not found.** Every catalogue detection of 2013, 2015 and 2016 near a place it could have was fitted together with the three nights, and each orbit was extended to all other nights through 2019. This used the detections of these fields, the west and the Milky Way block, without downloads.

| Nights outside 2014 on one orbit | The body | 200 copies moved to other places | 60 simulated bodies, all nights correct |
|---|---|---|---|
| 1 or more | yes | 199 | 48% |
| 2 or more | no | 7 | 43% |
| 3 or more | no | 0 | 18% |

- **Bar:** three nights, the first score that at most 1% of the moved copies reach. The body reached one, like nearly every copy.
- **The search works where there are nights:** all 25 simulated bodies with at least two usable nights in one of those years were found. The others had one or none.
- **What it excludes:** roughly the 43% of possible orbits that would have shown two nights. The simulation gives a deep night an 80% chance to have the body in the catalogue, which is assumed, not measured.
- **Status:** still a detection with a four-day arc, and not reportable by our standard.

## Checking a find

Every link is a lead until all of these pass, in this order:

1. **Known object?** Compare by orbit, on this Mac, with the MPC catalogue, the MPC's unlinked detections, Skydex and the Huang et al. release. Make a fresh Skydex copy first, because the update command no longer works.
2. **Bound orbit and steady brightness** across bands.
3. **Pictures** of every linked detection, and of the same spots on other nights. Reject stars, artifacts and bright-star halos.
4. **Independent images,** from November 2019 onwards. Write down the predicted place and the rule before downloading. Confirmed means a source at the predicted place on at least two nights, with no more than 1 of 1,000 displaced searches scoring as well.

Follow up H < 5.5 first. Keep fainter real links as a list. Keep all leads local. Ask before reporting anything to the MPC or Skydex.

## When to stop

- The overlap check shows the west was already searched to this depth.
- The pilot cannot reach the limits above.
- The west fails a test. Then its sky becomes development sky, and a new method needs a new plan.

If the west passes and finds nothing, publish the limit in [status](status.md) and go on to the east.

**Later, only if the east is still worth it:** newer images could raise its searchable area from about 290 to about 630 deg². That means detecting sources ourselves in many images, so size it as a separate plan.

## Approvals needed

| Step | What | Size |
|---|---|---|
| 2 | Catalogue detections for the pilot | about 0.1 GB |
| 4 | Catalogue detections for the west | about 1.4 GB, cap 3 GB |
| Joined test | Catalogue detections for the 8° × 8° block | about 144 MB, cap 200 MB |
| Rest of the search area | Catalogue detections, [`west.py`](../scripts/south/west.py), approved 25 December 2026 | about 0.61 GB, stops at 0.7 GB |
| 5 | DECam images for each lead | sized per lead |
| 6 | Catalogue detections for the east | about 2.2 GB, cap 5 GB |

Queries go to Astro Data Lab as plain sky boxes. They must never contain the position of a lead.

## Not checked

- How often the catalogue misses a real body at V 21–22.5, or merges it with a star.
- Whether the server allows queries this large without an account.
- The sky covered by the 10,902 deg² search.

The scripts behind the numbers are local in `work/south-dwarf/`, with a short README.
