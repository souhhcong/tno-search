# Subaru deep-field search: DEEP2-3, October–December 2019

The pilot passed on 24 December 2026 ([results](#pilot-results)). The rest of the season is not downloaded. This plan replaces the idea of searching COSMOS, and is separate
from the [Planet X2 search](hsc-deep-plan.md) that was stopped on 16 December.

## Why not COSMOS

COSMOS has the best nights (31 in *griz* from November 2016 to April 2017), but they have been searched already. The MPC
catalogue puts 57 objects beyond 25 AU within 1.5° of its centre in February 2017, 50 of them named in 2017 and most at
V 25–25.7. The six looked up at the MPC were measured only by Subaru, on 4–11 of these same nights.

Known objects beyond 25 AU within 1.5° of each centre (7 deg²), in the best-covered season:

| Field | Date | V < 25 | V 25–25.5 | V > 25.5 |
|---|---|---|---|---|
| COSMOS | February 2017 | 18 | 25 | 14 |
| **DEEP2-3** (RA 352.3°, Dec −0.2°) | November 2019 | 16 | **1** | **0** |

DEEP2-3 is nearer the ecliptic (3° against 9°), so it should hold at least as many. The gap at V 25–25.5 is the target.

## What the pictures can show

Pictures: 144 in *griz* on 12 nights, 4 October to 28 December 2019 (13,055 CCDs). A simulation used the real times, pointings
and seeing, and depths measured on 353 Subaru visits already here (300 s, 0.7″ seeing: *g* 26.2, *r* 26.0, *i* 25.4, *z* 24.5).
It takes 15% off for chip gaps and lost sources. A night counts if it shows the object twice, at least 25 minutes apart.

| Brightness | Area with 3 nights in 20 days | ... and 5 nights in all |
|---|---|---|
| r 24.5 | 6.1 deg² | 5.7 deg² |
| r 25.0 | 3.9 deg² | 3.5 deg² |
| r 25.5 | 0.3 deg² | 0.1 deg² |

These are for 45 AU; 130 AU gives nearly the same. So it reaches about one magnitude deeper than Rubin's alerts, not two.

**Expected finds:** a handful at ordinary distances, possibly none. The COSMOS density (3.5 per deg² at V 25–25.5) would give
10–15, but that assumes the field had not been searched, and it has. Beyond 80 AU there is no good estimate; expect few.

## Who has searched it already

Checked on 23 December 2026.

- **The Taiwan HSC team searched the Subaru deep fields**, by linking source lists as planned here. Their 2022 paper
  ([arXiv:2209.13089](https://arxiv.org/abs/2209.13089)) mentions 178 objects from the Deep and UltraDeep fields, "in
  preparation". No later paper was found. A 2021 National Central University thesis covers the same layers for 2014–2019; its
  sites did not answer, so it is unread.
- **They used these nights.** Of 18 known objects within 1.6° in November 2019, 17 have Subaru positions from
  October–December 2019 at the MPC, as faint as V 25.4 in the catalogue. Subaru detections were sent in for 10 of the 12 nights,
  mostly asteroids.
- **Most of their finds look reported.** The MPC has 179 objects beyond 25 AU named 2014–2020 in these deep fields. That is
  close to 178, but the two lists were not compared.
- **Skydex** has no position here from 2014–2020. No sign was found that volunteers (COIAS) or an image-stacking search
  covered this field.

**What their method would miss.** Their method paper ([arXiv:1705.01722](https://arxiv.org/abs/1705.01722), on the Wide layer; the
deep search may differ) calls a source fixed if it is seen twice within 0.5″ more than 20 minutes apart. It also needs three
detections a night on two nights, and was tested at 1–15″ an hour. So it can lose:

- objects beyond about 100 AU, which move under 1.5″ an hour even at best, in COSMOS as well. The farthest known in these
  fields is at 64 AU;
- any object near its turning point: on 29 November 2019 one at 45 AU moved 0.5″ an hour;
- faint objects seen only twice a night.

These are the targets here. Fixed sources are therefore removed by comparing nights days apart, never within a night.

## Risks

- **Mostly searched ground.** See above. Any lead must also be compared with the Subaru detections in the MPC's unlinked file.
- **Short orbits.** Three months of data give a rough orbit. An object at 45 AU moves over 1° a year, so the 2016 nights of this
  field do not help. Subaru's wide survey around it might. Objects this faint are below Rubin's alerts.
- **Slow motion.** The field is near its turning point in late November, when objects barely move within a night.

## Steps

1. **Code, no download.** Done on 24 December: [`deep_search.py`](../scripts/hsc/deep_search.py). It drops sources seen at the same
   place on other nights, joins each night's sightings, and links nights by their place and drift on the GPU at 25–2,000 AU.
   On a made-up sky of five clean nights with 20,000 junk sources per square degree and night, it made no false link of
   four nights or more, but hundreds of three.
2. **Pilot:** 23 November to 2 December, done and passed. [Rules](../scripts/hsc/plans/deep23_pilot.md). Go on only if the slid skies give fewer than one link of four nights each, and the search finds
   - at least 80% of the artificial objects of r ≤ 24.5 that were seen on three nights, and
   - at least 80% of the known objects seen on three nights.
3. **Full season**, with the same rules, artificial objects and scrambled skies as the chance level.
4. **Check each lead:** orbit fit, the MPC catalogue and its unlinked detections, Skydex, then the pictures themselves (about
   57 MB per CCD, a separate approval).

## Pilot results

24 December 2026, all 56 pictures. The rules were locked before any real source was linked.

| Check | Needed | Got |
|---|---|---|
| Artificial objects of r ≤ 24.5 with three full nights, 35–400 AU | 80% at each distance | 94–98% |
| Known objects with three full nights | 80%, at least five | 9 of 9 |
| Links of four nights or more on ten slid skies | under 1 per sky | none |

- **Four candidates match nothing in the MPC catalogue or on Skydex.** All were also seen on nights that did not go into the pilot:
  others reported them from Subaru in October or November 2019, and the MPC never linked those reports. Distances are 36–46 AU.
  One has a stretched orbit.
  - The locked search found two of them.
  - One was lost by a fault: from two nights the orbit solver could settle on a wrong, far orbit. It now starts from two distances.
  - One came from joining the pilot with the MPC's unlinked reports ([rules](../scripts/hsc/plans/deep23_joined_1.md)).
- **Looked at in the pictures** (12 CCDs, 0.7 GB, 24 December). Each place was predicted from an orbit fitted without that night,
  and compared with the same sky on the other nights and with 700 random spots per picture.
  - **Three are real moving objects.** They sit within 0.2″ of the predicted place on three nights at S/N 10–35, look like points,
    have no camera flaw, and are gone from the same sky on other nights.
  - **The fourth is probably real, but its orbit is loose** (24 December). It passed a locked test in three earlier Subaru images of the same season: none
    of 4,000 empty places scored as high. A later pair passed too but is not counted, because a bright galaxy lies beside it. A search of late 2018 did not
    find it, but found only about 20% of planted copies, so that says little. In the pilot's i band it is at the predicted place at S/N 8. In the r band it is only S/N 5–6, beside a
    faint galaxy, and about one random spot in 200 does as well.
  - These are the pictures the detections came from, so they rule out artifacts but are not new sightings.
- **Looked for on other telescopes** (24 December, 0.3 GB from DECam and 2.6 GB from VST). The limits were 2,000 searches of empty sky.
  - **DECam, two nights in September 2019:** two of the three real objects are there on both nights, better than all empty places.
    The third is too faint for these pictures: only a third of planted copies were found.
  - **VST, December 2020:** the object with the stretched orbit is there again, 14 months after the first report. Its average distance is now about
    173 AU. This test was not fully blind, because a design run had already shown the spot. The other two are too faint or too uncertain there.
  - **DECam, July 2017 to September 2018:** the same object again, in a blind test on eight public pictures. Seven are usable, together S/N 14,
    against 4.6 for the best of 2,000 empty places. This confirms the VST night, and the sightings now span more than three years.
  - **DECam, September 2018:** the third object, missed in 2019, is there in six public pictures: S/N 7.6 without its best picture, against 3.9 for
    the best of 2,000 empty places. So all three real objects have been seen by a second telescope.
  - **DECam, 2016 and 2017:** searched one season at a time with a refit in between. The third object is there in November 2017 and September 2016,
    so its sightings now span 3.2 years. The first was not found in 2017, in a search that finds 58% of planted copies. The second has one
    usable picture from 2016, too little to count alone.
  - **DECam, 2023 and 2025:** neither the second nor the third object is seen, but the pictures are short: the search for the third finds only
    16% (2023) and 25% (2025) of planted copies.
  - **Subaru itself, on nights outside the pilot:** source lists of 114 CCDs of the public survey, and six pictures. The second and third objects pass
    a rule fixed beforehand, the third also in June 2017 and July 2016 at S/N 7–28. The first fails that rule, which cannot count
    nights of one or two exposures, but 19 of its 24 exposures match against 0.9 expected by chance. Spans are now 98 days (15 nights),
    3.4 years (21) and 3.5 years (22).
  - **Second look for the first object** with its better orbit, in the VST pictures of 2020 and DECam's of 2017, at a stricter bar: not found.
    The searches find 29% and 73% of planted copies. Its span stays at 98 days.
  - **First object found in DECam, September and October 2021.** The first look at DECam's listings had kept only broad filters. Four pictures of
    14 September (N708) show it at 13.2 without its best picture, against 3.4 for the best of 2,000 empty places, moving as predicted. Five fainter
    pictures of 12–15 October (N673) then show it at the refitted place: 4.7 against 2.7. **Its span is now 754 days (2.1 years).** Both rules were
    fixed before the download.
  - **First object found in CFHT pictures of 10 and 11 September 2015** at the place the longer orbit predicts, 14.5 on its weaker night against
    5.1 for the best of 2,000 empty places. The rule was fixed before the download; a fault in the star matching was corrected before the test.
    **Its span is now 6.1 years (20 nights).** Its 2015 and 2021 places went to Skydex on
    24 December (PR 3475), not yet to the MPC.
  - **First object, independent checks.** Find_Orb, an outside program, gets the same orbit from the same measurements (0.09″ mean
    residual), and rejects a night moved by 1″ on purpose. SkyBoT, the MPC catalogue and Skydex list no object that fits. The other two pass the same checks. All three were submitted to the MPC on 24 December. Find_Orb needs
    a JPL planet file (`LINUX_JPL_FILENAME`): without one its places are off by up to 0.6″. It is built in `data/tools/find_orb/`.
  - **Times:** the survey lists give the start of an exposure, and the pilot took it as the middle. The orbits were refitted with the
    right times and hardly changed. Any report must use the corrected times.
  - The other object found by DECam now has an ordinary Kuiper belt orbit.
- The full run takes about 25 seconds.

## The MPC's unlinked Subaru reports

The same linker was run on all slow Subaru reports in the MPC's file of unlinked detections: 22,088 one-night groups, no
download. Rules: [version 1](../scripts/hsc/plans/unlinked_1.md), [version 2](../scripts/hsc/plans/unlinked_2.md).

- **Checks:** 98–99% of artificial objects at 30–400 AU found. Slid skies give about two links of three nights and none of four.
- **Result:** 68 links at 30–70 AU. None matches the MPC catalogue.
- **Already on Skydex:** 16, published by others in December 2026. They are an independent test of the method.
- **Not on Skydex:** 52. Seven are strong (four nights or more), 24 are probable (three nights over ten days or more, clean orbit;
  one of these has a doubtful fourth night five years later). 21 are weak (short, badly fitting or odd orbits) and are not claimed.
- **Test on unused detections:** 10 links fit further reports from other nights or years, against 1 on a shifted sky.
- **Still in the file:** 587 pairs of nights up to 15 days apart fit one orbit, against about 50 by chance. So roughly 500 more real
  objects seem to have two nights only. Each needs a third, which Subaru's source lists of those fields could give.
- Short-arc catalogue orbits are years out of date by some of these nights, so a few objects may turn out to be known.

## Cost

Source lists only, about 1.9 MB per CCD. The archive is slow per file: four connections gave 970 CCDs an hour on 16 December.

| Stage | Pictures | CCDs | Download | Time | Kept |
|---|---|---|---|---|---|
| Pilot | 56 | 5,039 | 10 GB | 5 h | 0.3 GB |
| Whole season, pilot included | 144 | 13,055 | 25 GB | 14 h | 0.9 GB |

- None of these files are on this Mac or in the Drive listing.
- The downloader stops below 22 GB of free disk.
- The archive needs the user's login, so this runs from this Mac, not from Modal.

## If it works

1. **COSMOS beyond 80 AU**, with the nights of November 2016 to April 2017. Its near objects are taken, but its far ones may have
   been removed as fixed. It has the best coverage: 236 chosen pictures see 6.4 deg² at r 25 on five nights at 130 AU.
2. The July–September 2016 nights of DEEP2-3: 4.7 deg² at r 24.5 and 1.8 deg² at r 25.

Going fainter than r 25.5 means adding up the pictures themselves, at terabytes per field.
