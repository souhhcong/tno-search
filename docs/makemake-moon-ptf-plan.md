# Did Palomar see Makemake dimmed by its moon on 25 March 2013?

31 December 2026. **Frozen before Makemake's brightness was read in any of this data.** One star catalogue (13 April 2013) had been opened for its column layout and field stars. The user approved the test and download the same day.

**Question.** Makemake looked 3–4% too faint in two predicted crossings, Pan-STARRS in 2012 and CFHT in 2014, but [neither proves one](makemake-moon.md#did-anyone-catch-a-crossing). Both lean on the same model of its spin. Was it also fainter at Palomar on 25 March 2013, judged against Palomar's own nights?

## Data

- **Catalogues:** the 130 public PTF star catalogues that cover Makemake between 3 March and 20 June 2013, R filter, 60 s, 45 nights, 221 MB.
- **Crossing night:** 25 March 2013, three frames between 05:37 and 07:03 UT. The orbit gives a 92–98% chance that a dip was under way, of 3–6%.
- **Left out:** 30 April 2013, when the next crossing may have begun in the last frame.
- **Images:** small cut-outs around Makemake from the three crossing frames, looked at only after the test.

## Method

[moon_ptf.py](../scripts/binaries/moon_ptf.py), tested on artificial catalogues only.

1. Each frame is calibrated on Pan-STARRS stars of r 15.0–18.5 within 0.3° of Makemake. A star keeps one brightness per detector. A frame has a zero point, a colour slope and slopes along RA and Dec.
2. A Makemake frame counts only if its source is unblended, unsaturated and free of bad pixels, and no Pan-STARRS source brighter than 22 in r or i lies within 6″.
3. Frames are averaged per night. Nights need two frames.
4. All other nights are fitted with one constant per detector, a phase-angle slope and one wave of spin. Only the spin period, 11.4132 h, comes from Gaia and Pan-STARRS.
5. The dip is how much fainter the crossing night is than that fit. Its error is the scatter of the other nights around the fit, plus the fit's own uncertainty. No night is rejected for its brightness.
6. **Aperture:** 5, 8 or 10 pixels across (1.01″ each). The one with the smallest median error for stars of r 16.5–17.5 posing as Makemake decides. It is chosen before Makemake is measured.

## Rule

| Result | Condition |
|---|---|
| **Pass** | fainter by at least 3 times the error and by 0.010–0.080 mag, with each crossing frame fainter than the fit |
| **Fail** | below 0.010 mag, and below 0.025 mag even with twice the error added |
| **Inconclusive** | anything else, an error above 0.012 mag, or fewer than two crossing frames |

- **Also reported:** the other apertures, two waves of spin, the spin from Gaia and Pan-STARRS, and the crossing night's own detector alone. If any of them changes a pass to something else, the result is called fragile.
- **Field stars first:** `moon_ptf.py stars` shows only field stars, and how often a star posing as Makemake passes with and without a planted 3% dip. If the code must be mended after that, the change is written here.
- **A fail counts against the crossing idea.** The orbit gives at most an 8% chance that this night had no dip.
- A pass is not called a detection without a look at the images.
