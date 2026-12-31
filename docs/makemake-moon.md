# Is the new orbit of Makemake's moon right?

31 December 2026

**Yes. An independent refit gives the same orbit: 18.0432 days, 23,084 km, and the same one of the two possible tilts. Makemake and its moon crossed in front of each other from about 2010 to 2016, and will not do so again until about 2174.** No image was measured again, so an error shared by all the published positions would not show here.

The moon, S/2015 (136472) 1 or MK2, was found by [Parker et al.](https://doi.org/10.3847/2041-8205/825/1/L9) in Hubble images of April 2015. [Bamberger](https://arxiv.org/abs/2509.05880v3) fitted the 2015–19 images and could not tell the two tilts apart. [Wentao Li](https://github.com/macrogrants/skydex/pull/3715) added four public Hubble visits of December 2025 to April 2026, taken by Benjamin Proudfoot's team ([program 18006](https://www.stsci.edu/hst-program-info/download/hst/pdf/18006/)) for this very orbit. The team has published no orbit from them that I could find.

## Orbit

Eleven positions of 2018–26 measured by Li, with his errors (9 mas, 5 mas for the late ones):

| | This refit | Li | Bamberger |
|---|---:|---:|---:|
| Period (days) | 18.04318 ± 0.00025 | 18.04318 ± 0.00025 | 18.023 ± 0.017 |
| Semi-major axis (km) | 23,084 ± 88 | 23,084 ± 88 | 22,250 ± 780 |
| System mass (10²¹ kg) | 2.994 ± 0.034 | 2.994 ± 0.034 | 2.69 ± 0.20 |
| Pole (RA, Dec) | 275.44°, −10.90° | 275.44°, −10.90° | not settled |

- **No other orbit fits.** The search covers every period from 5 to 100 days and every tilt, and eccentricities up to 0.65. The best has χ² 3.4, the opposite tilt 297.5, and the next period 850.
- **The orbit is close to circular.** A free eccentricity comes out at 0.005 and hardly improves the fit (χ² 2.8).
- **The errors are too generous.** χ² 3.4 for 17 degrees of freedom means the real scatter is about half of what is quoted.
- **Density: 1.96 ± 0.12 g/cm³** for a radius of 715 ± 15 km. The radius sets almost all of that error, so a better orbit will not improve it.

## Tests

| Test | Chosen tilt | Opposite tilt |
|---|---:|---:|
| 2018–19 positions alone, predicting the four of 2025–26 (Li, separate reference images) | 5–10 mas | 26–103 mas |
| The same from Bamberger's own 2018–19 measurements | 15–49 mas | 46–110 mas |
| Predicting 27 April 2015 from Li's 2018–19 positions | 12 mas | 39 mas |
| χ² if the late positions share an unknown shift, scale and rotation | 1.9 | 253.6 |
| χ² if the orbit pole may drift by 0.2° a year in each direction | 2.5 | 232.5 |

- **Bamberger's measurements are the most independent check.** They were made by another person with another method, and are about three times less precise. They alone give 18.045 ± 0.007 days. They cannot choose the tilt (χ² 5.4 against 6.4) until the late positions are added.
- **A turning orbit cannot save the opposite tilt.** Li left this open. It would need a drift of about 1.5° a year. Makemake's flattening can turn the pole by at most about 0.03° a year for its 22.8-hour day, or 0.11° if the day is 11.4 hours. Both assume a uniform fluid body, the flattest case.
- **Leaving out any one position** moves the period by less than 0.0001 days. The missing position is then predicted to 10 mas or better.

## Crossings and shadows

A crossing counts here when the disks can touch, for radii of 715 and 125 km, the largest published size of the moon.

| | Last season | Next season | Closest approach in 2023–27 |
|---|---|---|---:|
| Crossing seen from Earth | 2009.9 to 2016.6 | 2174 to 2178 | 3,008 km |
| Shadow cast by the Sun | 2010.6 to 2015.6 | 2175 to 2178 | 3,296 km |

The fit errors and the unknown sizes move each end of the last season by about a year. A drifting pole at the 0.11° limit could add one or two more. For a moon 184 km across and a fixed orbit, the next shadows fall between January 2175 and July 2177, 52 of them, the most central on 28 April 2176. The period's error makes each date uncertain by 0.7 days, and a pole drift of 0.03° to 0.11° a year could move the whole season by up to about 3 to 10 years (`data/binaries/makemake/next_shadows.py`). Bamberger's guess was a season centred 7 ± 2 years before or after January 2018. The earlier one was right, so there is nothing to catch now.

## Did anyone catch a crossing?

**Probably yes.** Makemake was too faint in all six predicted crossings measured in public data, three of them new nights judged by a [rule frozen beforehand](makemake-moon-all-plan.md). Together the dip is **0.84 ± 0.18 times the predicted size, 4.6 times its error**, and the test **passed**. On the control nights, with the moon behind, nothing significant is seen. The images of the new crossings are clean. It is good evidence and not a certain detection, because the new nights alone reach only 2.3 times their error.

Only passages in front of Makemake matter, once every 18 days: behind it, the moon hides less than 0.1% of the light. A passage lasts up to 4.8 hours from first to last touch. (Bamberger's 140 minutes is about half of that, as if only the radii had been counted.) The moon blocks 1.5% of the light if it is 175 km across, or 3% if 250 km. Its shadow blocks as much again, so both together can reach 3–6%. [makemake-moon-events.csv](makemake-moon-events.csv) lists the 149 passages of 2009–18 with at least a 2% chance of touching (for a moon 175 km across), timed to about 1 to 1.5 hours.

| Record, 2009–17 | What it covers | Result |
|---|---|---|
| Pan-STARRS, 117 exposures | 29 March 2012, within an hour of the middle, i band; 95% chance that a dip was under way | **3.8% fainter than expected** |
| Palomar (PTF), 130 exposures of 2013 | 25 March 2013, around the middle, 92–98% chance; compared with 29 other nights | **4.6 ± 1.7% fainter than expected** |
| CFHT, 41 exposures | 1 June 2014, 1.2 hours before the middle, about 90% chance; compared with 22–23 June | **3.4 ± 1.2% fainter than expected** |
| Gaia DR4, 71 passes | one near a passage, 10 May 2015, 2.8 hours after the middle | 12% too faint, see below |
| [Hromakina et al.](https://arxiv.org/abs/1904.03679), 53 nights | 26 February 2015, a grazing passage at best | too noisy (0.019 mag a frame) |
| ESO, INT, CTIO, DECam, WISE, Hubble | none during a passage | – |

**CFHT.** The [plan](makemake-moon-cfht-plan.md) was frozen before the download. Six of the ten frames are usable; in the others Makemake falls on a detector border or in a gap.

| Aperture | 1 June, three frames (mmag fainter) | 22–23 June, three frames | Difference | Verdict |
|---|---|---|---:|---|
| **12 pixels (the test)** | 38, 39, 24 | −1, 8, −7 | 33.8 ± 11.8 | **inconclusive** (2.9 times the error) |
| 8 pixels | 40, 40, 26 | 4, 5, −9 | 35.0 ± 11.0 | would pass |
| 16 pixels | 32, 27, 33 | 7, 4, −11 | 30.7 ± 8.9 | would pass |

- **What is measured and what is modelled.** Makemake really was 0.012 mag fainter on 1 June. It should have been 0.022 mag brighter: 0.013 from its distance, which is certain, and about 0.009 from its spin, which rests on the fit to Gaia and Pan-STARRS.
- **The images are clean.** Nothing lies within 3″ of Makemake in Pan-STARRS or in the frames, and its shape matches the stars.
- **Two repairs were made after the frozen plan,** on field stars only and before Makemake was measured. A star cut was wrong and kept almost no stars, and a check for cosmic rays was added. Without the second, the error would have been just over the limit.

**Pan-STARRS.** Two good points on that night, 18 minutes apart. Distance, phase angle and Makemake's spin (±1.4%) are removed with a fit to Gaia and 28 other Pan-STARRS nights. Each exposure is calibrated on the stars around it.

| Brightness from | Crossing night fainter by | Scatter of the 28 other nights | Ratio |
|---|---:|---:|---:|
| Star profile | 0.038 mag | 0.014 mag | 2.7 |
| Aperture | 0.038 mag | 0.017 mag | 2.3 |

- **For it:** the date was chosen by the orbit and not by the brightness, the size of the dip fits, and both points agree.
- **Against it:** it is one night, one other night is as faint in the aperture values, and the analysis was settled while looking at the result. The images, looked at on 31 December, are clean (below).
- **Corrected on 31 December:** the same wrong star cut had been used here. With the right one, each exposure has 14 to 53 stars and not 4 to 25, and the ratios moved from 3.1 and 2.1 to 2.7 and 2.3.

**Palomar.** The [plan](makemake-moon-ptf-plan.md) was frozen before Makemake was measured, and nothing had to be mended. The rule allowed an error of 0.012 mag; it came out at 0.017, so the test is **inconclusive** whatever the dip.

| Aperture | One-wave spin fitted here | Spin from Gaia and Pan-STARRS | Other nights as faint (of 29) |
|---|---:|---:|---:|
| **5 pixels (the test)** | **46 ± 17 mmag** | 34 ± 18 | 0 |
| 8 pixels | 38 ± 14 | 33 ± 14 | 0 |
| 10 pixels | 22 ± 15 | 20 ± 15 | 1 to 2 |

- **For it:** all three frames are fainter than the fit (35, 59 and 46 mmag), and no other night is as faint in the deciding aperture. In the cut-outs Makemake is clean, and the nearest catalogued source is 20″ away.
- **Against it:** only about 0.021 mag of the dip is measured directly, against the other nights on the same detector. The rest comes from the fitted spin, whose swing (0.027 mag either way) is about twice the one Gaia and Pan-STARRS give. So 46 mmag is probably too much. The dip also shrinks in the widest aperture.
- **Also against it, from a comparison not in the plan:** on 16 March 2013, half an orbit earlier, the moon was behind Makemake, so nothing should dim. Makemake then showed the same face (19 turns of 11.4 hours earlier), at the same phase angle and on the same detector. The crossing night is fainter than that night by only 16, 11 and −4 mmag in the three apertures, each by about ± 20. The fitted spin makes 16 March look 30 mmag too faint as well, so part of the 46 mmag probably belongs to the spin fit. 16 March was cloudy (0.3 to 0.6 mag lost). Makemake has no usable measurement on 3 April, the matching night after the crossing.
- **Why the error is larger than planned:** 42 of the 130 frames were lost, 29 to stars near Makemake's path and 13 to blends or bad pixels. Some of the other nights were cloudy. Field stars posing as Makemake had promised 0.008 mag.

**All telescopes together.** One fit to 158 nightly means (one per telescope, band and detector, on 126 different dates of May 2009 to December 2019) of Gaia, Pan-STARRS, Palomar and CFHT. A dip of 1 is the size that the orbit predicts, 0 is no moon.

| | Dip | Times its error | Rule |
|---|---:|---:|---|
| **All nights, moon in front** | 0.84 ± 0.18 | 4.6 | at least 4 |
| **New crossing nights alone** | 0.90 ± 0.39 | 2.3 | at least 2 |
| **Control, moon behind** (2 nights) | 0.34 ± 0.30 | 1.1 | below 2 |
| **Moon at 49 wrong places** | – | at most 2.3 | below the true place |

| New night | Moon | Expected loss (mmag) | Fainter by (mmag) |
|---|---|---:|---:|
| 21 January 2011 | in front | 29 | 49 |
| 16 March 2011 | in front | 23 | 25 |
| 14 May 2014 | in front | 43 | 37 |
| 30 March 2014 | behind | 0 | −7 |

- **By chance:** in 1,000 made-up data sets without a moon, the new nights did as well in 11 and all nights together in none. The 4.6 includes three nights on which the method was settled, so about 1% is the fairer number for new evidence. It assumes Gaussian noise and the adopted brightness model, and the new nights share that model with the old ones.
- **More controls:** ZTF and Gaia saw no dip after 2016, when the moon passes the same places of its orbit without touching Makemake ([rule and result](makemake-moon-controls.md)). They were added after the test and do not change it.
- **With the older orbit there is no dip.** Bamberger's 18.023 ± 0.017 days, fitted to his own positions, puts the six faint nights 1.6 to 2.9 days before a crossing. No night was measured inside its crossings, and the four nights within 12 hours of one are not faint on average (3 ± 10 mmag), though the closest one, 3 hours away, is about 3% faint. His error of 0.017 days grows to about two days by 2012, so his orbit is not contradicted, only too rough. With the opposite tilt there is no crossing in 2009–18.
- **The brightness prefers the new period by itself.** With the moon's place taken from Bamberger's positions of 2018–19 and the period left free from 17.94 to 18.12 days, the dip is clearest at 18.0425 days (4.5 times its error). No period more than 0.003 days away reaches more than 2.4. Hubble gives 18.0432. Without CFHT, Pan-STARRS or Palomar the best is 18.0430, 18.0425 and 18.0420. The tilt and size of the orbit are still the new ones. This look was not planned, and uses `data/binaries/makemake/old_orbit_check.py`.
- **Moon and shadow cannot be told apart.** On the six nights the two dark patches are 216 to 429 km apart, so they start and end at most about 1.3 hours apart, about the error of the predicted times. No night has more than a 3% chance of showing the shadow alone, and the best chance of the moon alone is 46% (21 January 2011, the roughest night). With a free factor for each, the fit gives 3.5 ± 2.0 for the moon and −1.6 ± 2.4 for the shadow, almost perfectly mixed (correlation −0.97). Either one alone explains the dips only with a moon about 240 to 260 km across; both together need 180. For a 184 km moon the patches do not overlap, so the loss is not counted twice. Unplanned (`data/binaries/makemake/split_check.py`).
- **Repairs:** two faults were mended after the field-star step and before Makemake was measured ([list](makemake-moon-all-plan.md#changes-after-the-field-star-step)). The code without them passes too (4.8 and 2.9), but it loses detector 6 and so has only two new crossings.
- **What it survives:** apertures of 8 and 10 pixels give 0.87 and 0.86, two waves of spin 0.82. Without any single crossing night the result for all nights stays between 3.97 and 4.49; it falls just below 4 without 29 March 2012 or 1 June 2014.
- **What it does not survive:** the new nights alone fall to 1.8–1.9 without 16 March 2011 or 14 May 2014, to 2.0 if Palomar gets its own spin or its own phase slope, and to 1.6 if it gets both. In the 10-pixel aperture the control reaches its limit of 2.0. Palomar alone gives 3.1.
- **Catalogue shapes are normal.** In all six new crossing frames Makemake is as sharp and round as the stars, and the nearest catalogued source is 12″ away.
- **The images are clean.** In 4′ cut-outs of all six new crossing frames nothing lies on or beside Makemake: no star, satellite trail, cosmic ray or bad column. After subtracting the shape of nearby stars only noise is left. The sky around it is flat, to about 1% of Makemake's light or better, and 2% in the blurred first frame of January 2011. On 14 May 2014 it lay near the detector's edge, but on 12, 13 and 15 May it was near the same place and not faint.
- **The Pan-STARRS images of 2012 are clean too,** checked after the test. Two of the four exposures are usable (08:26 and 08:44 UT); in the others Makemake falls in a detector gap. In the usable ones it is a single source as sharp as the stars (0.80″), and the leftover after subtracting the star shape is no larger than for field stars. Measured from the pixels it is 16.889 and 16.886 mag, against 16.896 and 16.887 in the catalogue. In both it lies 5.6″ from a gap, but stars as close to one are off by only +4.5 ± 3.1 and −5.0 ± 3.1 mmag, and the dip is 40. The frozen result is unchanged.
- **Size of the moon: 184 km across, 160 to 208 km (68%), 132 to 228 km (95%),** if the dips are crossings. Every size from 0 to 450 km was tried with 400 orbits drawn from the fit, so errors in the time and path of the crossings are included. The three new events alone allow 32 to 296 km (95%). A disk of even brightness and the one-wave spin are assumed. With 7.8 mag between the two ([Parker et al.](https://doi.org/10.3847/2041-8205/825/1/L9)) the albedo is 0.03 to 0.05, and with Wasserbaech's mass the density is 1.1 to 2.4 g/cm³. This look was not planned (`data/binaries/makemake/size_check.py`). It replaces an earlier 195 ± 20 km that took the predicted path as exact.

**Corrected after an audit on 31 December.** Codex checked this work and its points hold up. The numbers above, in the two tables and under them, are those of the frozen test unless a line says it was not planned; those lines use the corrected distances.

- **Wrong distances for 19 Gaia points.** The table of Makemake's distance ended on 1 January 2019, and for the 19 passes of 2019 its last value was used again. They were off by −34 to +25 mmag. None is near a crossing, but all count in the common baseline. The code now has a longer table and refuses times outside it. The code of the frozen test is kept in `data/binaries/makemake/frozen_code/`.

| | Frozen test | Corrected, not a second test |
|---|---:|---:|
| All nights, moon in front | 0.84 ± 0.18 (4.6) | 0.85 ± 0.18 (4.6) |
| New crossing nights alone | 0.90 ± 0.39 (2.3) | 0.96 ± 0.39 (2.5) |
| Moon behind | 0.34 ± 0.30 (1.1) | 0.31 ± 0.30 (1.0) |
| Highest of 49 wrong places | 2.3 | 2.5 |
| Scatter of the Gaia points | 13.4 mmag | 7.4 mmag |

- **Average dip: 30.8 ± 7.5 mmag.** The error of 6.0 given before left out the baseline fit and the offset that nights on one detector share. 30 April 2013 is 35 ± 13 mmag fainter than the other nights predict, with 2.5 mmag expected.
- **Two orbits were used.** The orbit in the first table comes from 11 positions. The crossings use a fit with the position of April 2015 added (18.04311 days, 23,105 km). With the 11 the six crossings come 19 to 26 minutes earlier, and the dip is 0.86 ± 0.18 (4.7), or 2.4 for the new nights.
- **The check on field stars was not strictly blind.** It also read Makemake's own values in the 58 new files, then dropped them without printing them. Nobody saw them. The two steps are now separate, with a test.
- **The planned 70% chance of passing** left out the rule about wrong places. With it, on the real nights, the rule passes 82% of the time if the moon is there and never if it is not.

**Gaia's faint pass of 10 May 2015** was noticed by [Haden Wasserbaech](https://skydex.org/makemake-moon-mass). It is probably not a crossing. The loss of 12% is twice the most that the moon and its shadow can take, and the pass came after the end of the passage in the best orbit (about a 20% chance that it was still under way). The BP and RP values are too noisy to decide.

**What is left in public data.** Every public crossing night that I found has been used, but that is six of the 113 passages of 2009–16 with at least an even chance of a dip. The rest were not observed, or not in the archives searched. Still open:

- **Catalina Sky Survey, 2009–13:** not checked. Its public photometry server answered one of 80 queries on 31 December and then no more, so nothing can be concluded. Its own notes give zero points good to 0.06–0.08 mag per field, so even a good night would add little to a dip of 0.03 mag.
- **Nordic Optical Telescope:** its archive refused the query. **Gemini:** seen only through the Canadian copy of its list.
- **Unreleased Palomar images:** 36 of the 56 Palomar positions of 2014 at the Minor Planet Center have no public image, among them one near the passage of 21 March 2014.

**Are there sharper images?** Not of a crossing. A second search of listings on 31 December covered NOIRLab, ESO, Keck, Las Cumbres, Subaru (Suprime-Cam, HSC), the Italian telescope TNG, the Isaac Newton Group and Calar Alto. Many of them observed Makemake in 2010–16, but never during a passage in front. Gemini's own archive needs a login; the Canadian copy of its list shows no such frame. The Nordic Optical Telescope's archive did not answer the query, so it is unchecked. Two better sources exist for other parts of the test:

- **Control:** the 2.5 m Isaac Newton Telescope took B, V, R and I images on 26 January 2012, when the moon was probably behind (57% chance), and 20 frames two nights earlier. The combined plan leaves this night out without saying so. It is a control, so no crossing is missing there.
- **Pan-STARRS, 29 March 2012:** the test uses catalogue values of two exposures. The images show that the other two missed Makemake (detector gap), so nothing more can be gained there.

## What others have found since

These SkyDex posts are not peer reviewed, and I have not checked their measurements.

- **Mass of the moon:** [Wasserbaech](https://skydex.org/makemake-moon-mass) sees Makemake's light swing by 40 km in Gaia DR4, which gives (5.2 ± 0.6) × 10¹⁸ kg if the moon's pull is the cause. The post warns that this may be too high.
- **Surface:** [David Jiménez Alba](https://skydex.org/makemake-mk2-jwst-g395h-spectral-distinction) finds the moon in Webb spectra of February and June 2026. Its methane ice absorption looks much weaker than Makemake's. The moon is within about 10 mas of the place given by Li's orbit, which supports the orbit too.

## Files

Positions of all three sets are in [makemake-moon-positions.csv](makemake-moon-positions.csv). Run [moon_orbit.py](../scripts/binaries/moon_orbit.py), which takes directions and distances from JPL Horizons and uses none of Li's code. It takes 25 seconds. [moon_events.py](../scripts/binaries/moon_events.py) lists the passages, [moon_dip.py](../scripts/binaries/moon_dip.py) repeats the Pan-STARRS test [moon_cfht.py](../scripts/binaries/moon_cfht.py) the CFHT one and [moon_ptf.py](../scripts/binaries/moon_ptf.py) the Palomar one, and [moon_all.py](../scripts/binaries/moon_all.py) runs the joint test, from files in `data/binaries/makemake/`. There, `frozen.txt` and `frozen_ptf.txt` hold the fingerprints and times of the plans and code, and `cfht_result.txt` and `ptf_result.txt` the output of the tests. The CFHT test used the first Pan-STARRS calibration (`stars_first.json`); the corrected one gives 34.0 ± 11.8 mmag. The tests recover artificial orbits of both tilts, an eccentric one and a planted dip.
