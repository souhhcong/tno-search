# More controls for the crossings of Makemake's moon

31 December 2026. **Rule written before the brightnesses were looked at; only the times had been counted.** This stands beside the [frozen test](makemake-moon-all-plan.md), which has run and gets no more nights.

**Question.** Does Makemake also look fainter at the same places of the moon's orbit when no crossing can happen? If so, something else makes the dips.

**Data, all without a crossing.** Since 2017 the moon passes at least 1,400 km from Makemake's centre, and it needs about 840 km to touch.

| Record | Points | Moon on the near side, within 12 h | Moon on the far side, within 12 h |
|---|---:|---:|---:|
| ZTF alerts of 2019–26, from Fink | 502 | 25 | 26 |
| Gaia DR4, after November 2016 | – | 4 | 5 |

The window is 12 hours and not the 2.4 of a real crossing, because only 4 and 2 ZTF points lie that close, with errors of 0.05 mag each.

**Method.** [moon_controls.py](../scripts/binaries/moon_controls.py) fits ZTF and Gaia separately on the points outside the windows: an offset and phase slope per band, and one wave of spin. ZTF points need a real-bogus score of 0.65, an error below 0.08 mag and no star brighter than 20 within 3″. The number is how much fainter the points in a window are. Its error is the larger of two: the one from the single points, and the spread of the same number at wrong places of the orbit. (Changed after a test on made-up brightness showed the spread alone can be too small, before the real ones were used.)

**Rule.** The real dips average 30 mmag. A control is

- **clean** if it is below 2 times its error and 30 mmag lies more than 2 errors above it,
- **bad** if it is at least 3 times its error and at least 10 mmag,
- **too weak** otherwise.

## Result

31 December 2026. **No control shows a dip.** Positive means fainter.

| Control | Fainter by (mmag) | Points | Verdict |
|---|---:|---:|---|
| ZTF, moon on the near side | 2.7 ± 10.5 | 23 | clean |
| ZTF, moon on the far side | −5.8 ± 10.8 | 25 | clean |
| Gaia, moon on the near side | −13.6 ± 4.9 | 3 | too weak |
| Gaia, moon on the far side | −1.4 ± 3.8 | 5 | clean |

- **Gaia's near side is brighter by 2.8 times its error,** not fainter. It rests on 3 points of 2 nights, so either their errors are too small or the fitted spin is a little off. It is no sign of a false dip.
- **What this excludes:** a false dip of 30 mmag that comes back every 18 days. It says nothing about errors of single nights at Palomar, Pan-STARRS or CFHT, because these are other telescopes.
