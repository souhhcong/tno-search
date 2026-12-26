# Search for the two vanished AKARI sources, 23 December 2026

**Question:** is there a distant planet in public 2013–2018 DECam images on any bound orbit through one of the two Planet Nine candidates of [Chen et al. 2025](https://arxiv.org/abs/2506.12854)?

**Why:** AKARI saw each source twice within a day (J0250422−150114 on 28 July 2007, J0301112−164240 on 30 July 2006) and not six months later. We found no deep optical search for them. The [IRAS–AKARI search](precovery-iras-akari-plan.md) found nothing, and its method works with one position if the motion is left free.

These rules were written before any map, control or real search of these fields was looked at.

## Search

- **Orbits:** every bound orbit at 400–900 au within 3.3 × 6″ of the AKARI position on its date, either direction. Nearer planets would be bright enough for the single-exposure surveys.
- **Images:** public g, r, i, z and Y exposures to the end of 2018 that hold at least 0.3% of the orbits: 125 exposures (795 chips) for J0250 and 112 (924 chips) for J0301. One more J0301 exposure, `c4d_161103_070519`, was left out because the archive's reply timed out. One J0250 exposure had too few stars to calibrate.
- **Maps, stack and refinement:** as in the IRAS–AKARI search, solar colours, with a grid slip of 0.5″. Squares of 12″ with over 15% of pixels beyond 4 sigma are dropped (satellite trails, amplifier steps). That could hide an object only if it is brighter than about r = 20.

## Rules

1. **Cutoff:** 0.01 false alarms expected per source, from 10 searches in which exposures less than two days apart are displaced together by 10–30″. The start of the fitted tail is chosen from the controls alone. (The first draft said 20 searches. Each takes about 10 minutes, so this was cut before any had run.)
2. **Depth:** 600 artificial objects per source, r 23–26, each on a random bound orbit in displaced maps. Found means a peak above the cutoff within 1.5″ RMS of the true track. The share of orbits with too few images counts against the depth.
3. **A peak above the cutoff is only a lead.** It must have at least 10 exposures, stay above 5 without its strongest exposure, have positive flux in at least two seasons and two bands, agree in brightness between exposures (p > 0.001) and look like a point source in the stack. Known objects are checked next. For J0301, images from 2021–2024 are held back and used only to test a lead. For J0250 a lead needs other data.
4. **The real search is run once per source.** Peaks below the cutoff are not followed up.

## Limits

Solar colours only. Artificial objects are added to the filtered maps, not to raw pixels. The AKARI sources may be noise or transients: a null result limits a planet at these positions, not the sources themselves.
