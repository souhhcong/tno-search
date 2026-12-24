# Precovery of the IRAS–AKARI candidate, 23 December 2026

**Question:** is there an object in public 2013–2018 DECam images on any orbit through the two far-infrared positions of [Phan et al. 2025](https://arxiv.org/abs/2504.17288)?

**Why:** the only published test, a [catalogue search of the same images](https://github.com/papexlabs/iras-akari-candidate-search), needs single-exposure detections on seven nights and reaches r = 23.34 (50%). Stacking along each allowed orbit should go deeper.

These rules were written before the real search was run. Only displaced (signal-free) maps were examined.

## Search

- **Orbits:** through IRAS (18″ × 7″ error, any date 26 June to 1 September 1983) and AKARI (15″, 26 December 2006), joint chi-square up to 13.3. Distance 300–900 au, radial speed up to 2.5 km/s, bound or unbound. December is used because Phan et al. report almost no detection in the June scans and two in December.
- **Images:** 55 public exposures (g, r, i, z, Y) from 13 September 2013 to 1 December 2018, 96 chips. Two had too few stars to calibrate and are left out.
- **Maps:** tied to DES DR2 stars. The fixed sky is the median of at least three other nights in the band. Pixels under fixed sources above 8 sigma are dropped.
- **Stack:** solar colours. No exposure adds more than 4 sigma. The scan runs on the GPU and agrees with the earlier CPU version to 0.003 in score. The best 6,000 places are refined with 20,000 random steps each. Both changes were made after three control searches and before any real one, and the controls were started again.

## Rules

1. **Cutoff:** 0.01 false alarms expected per search, from 20 searches with the exposures displaced by a random 10–30″. Exposures less than two days apart move together, so star light left at the same place on neighbouring nights adds up as it would in the real search. The tail of their peaks above 6.4 is fitted as exponential in score²/2.
2. **Depth:** 600 artificial objects, r 23–26 and 300–900 au, one at a time in displaced maps. Found means a peak above the cutoff within 1.5″ RMS of the true track.
3. **A real peak above the cutoff is only a lead.** It must also have at least 10 exposures, stay above 5 without its strongest exposure, have a positive flux in at least two seasons and two bands, agree in brightness between exposures (p > 0.001), and look like a point source in the stack. Then it is checked against known objects. All public images are used up, so confirming it needs other data.
4. **No peak above the cutoff** means no detection to the measured depth. The strongest peaks are compared with the controls and not followed up.

## Limits

Artificial objects are added to the filtered maps with each exposure's own star profile, not to the raw pixels. Only solar colours are tried. The June 2006 date, other distances and larger position errors are not covered.

## Second search: methane colours, 23 December 2026

The solar search found nothing ([result](status.md)). A planet with Neptune's methane bands is up to 2 mag fainter in i, z and Y than assumed there, so those images diluted it. This search repeats rules 1 to 4 on the same images with Neptune's colours relative to the Sun: g −0.55, i +1.4, z +2.2, Y +2.2 mag, relative to r. It gets its own 20 controls, cutoff and 600 artificial objects, and the same 0.01 expected false alarms. These rules were written before any methane stack, real or control, was run. It is a second look at the same images, so the two searches together expect 0.02 false alarms.
