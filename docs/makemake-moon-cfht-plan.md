# Did CFHT see Makemake dimmed by its moon on 1 June 2014?

31 December 2026. **Frozen before any of these images was downloaded.** The user approved the download the same day.

**Question.** Pan-STARRS catalogue values are 3.5–4.4% too faint during the predicted crossing of 29 March 2012 ([lead](makemake-moon.md#did-anyone-catch-a-crossing)). CFHT took images of Makemake during another predicted crossing. Was it fainter then?

## Data

| Frames | Date (UT) | Role |
|---|---|---|
| 1717083 (ccd03), 1717084 (ccd12), 1717085 (ccd12) | 1 June 2014, 05:59–06:02 | crossing, about 1.2 hours before its middle |
| 1721567 (ccd13), 1721568 (ccd22), 1721778 (ccd17) | 22 and 23 June 2014 | comparison, 3 and 4 days after the next crossing |

All are 45 s in the same r filter. Four more frames of the same series are unusable by their header positions: in 1717081, 1717086 and 1717087 Makemake falls on the blank border of the detector, and in 1721777 in a gap. The first three are dropped even if the header is off by 13 pixels.

**Expected.** The best orbit gives a loss of 2–5%. Its errors allow anything from 0 to 6%, with about a 1 in 10 chance that the crossing had not yet begun. So a missing dip would not rule out the crossing season.

## Method

[moon_cfht.py](../scripts/binaries/moon_cfht.py), tested on artificial frames only.

1. Light within 12 pixels (2.2″), sky from 20 to 35 pixels.
2. Each frame is calibrated on its own Pan-STARRS stars, r 15.0–18.5, single, without neighbours, with one colour slope for all frames.
3. The change expected without a crossing is removed: distance, phase angle and spin, fitted to Gaia and Pan-STARRS without the night of 29 March 2012. It predicts Makemake about 0.021 mag **brighter** on 1 June.
4. Difference: mean of the three crossing frames minus mean of the three others. Its error comes from the scatter of single stars, plus 0.004 mag for the spin model.

## Rule

| Result | Condition |
|---|---|
| **Pass** | fainter by at least 3 times the error and by 0.010–0.080 mag, with each crossing frame fainter than the mean of the others |
| **Fail** | below 0.010 mag, and below 0.025 mag even with twice the error added |
| **Inconclusive** | anything else, or an error above 0.012 mag |

- The 12-pixel aperture and the one-wave spin decide. Apertures of 8 and 16 pixels and the two-wave spin are reported. If any of them changes a pass to something else, the result is called fragile.
- A frame is dropped only if Makemake cannot be measured (edge, bad pixel, saturation), or if a star or galaxy brighter than 1% of it (r 22) lies within 3″ in Pan-STARRS or deeper images. Each side needs at least two frames.
- `moon_cfht.py stars` runs first and shows only the field stars. If the code must be mended after that, the change is written here.
- A pass makes the crossings a supported result from two independent telescopes, still from two nights. It is not called a detection without a look at the images.

## Changes after the field-star step

31 December 2026, before Makemake was measured in any frame.

- **Star selection.** The first run kept only one or two stars per frame. The limit on the difference between the Pan-STARRS star-profile and Kron magnitudes was ±0.05, but for real stars this difference is about −0.06. It is now −0.15 to +0.05, which still removes galaxies. Nothing else changed.
- **Shape check.** With enough stars, one star in 1717084 was 3.5% too bright, all of it more than 4 pixels from its centre: other light, such as a cosmic ray, in the aperture. A star is now dropped if its light between 4 and 12 pixels differs by more than 0.02 mag from the frame's usual star. The same check drops a frame in which Makemake fails it. Without this change the error would have been about 0.0123 mag, just over the 0.012 limit, so the change matters.
- **Nothing more is changed after this.** The next run measures Makemake.
