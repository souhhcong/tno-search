# The S/N standard, by telescope and depth

The S/N one image needs at a place the orbit predicts, set from real objects and empty places. Measured on 25 December 2026 from images and alerts on this Mac. The [detection standard](detection-standard.md) uses these marks. Keep them out of reports.

| Data | S/N needed | Std of real objects | Empty places where both of two images reach it | Images | Empty places | Real sources |
|---|---|---|---|---|---|---|
| DECam short, 30–50 s | **3.5** | ± 1.1 | 0.007% | 22 | 359,000 | 1,309 |
| DECam survey, 60–110 s | **3.5** | ± 1.1 | 0.012% | 28 | 499,000 | 4,858 |
| DECam deep, 160–600 s | **4.0** | ± 1.4 | 0.010% | 24 | 392,000 | 2,607 |
| Subaru HSC short, 50 s | **4.0** | ± 1.0 | 0.004% | 6 | 73,000 | 213 |
| Subaru HSC survey, 150–200 s | **4.5** | ± 0.9 | 0.006% | 22 | 267,000 | 2,547 |
| Subaru HSC deep coadd | **6.5** | not measured | not measured | 7 | 93,000 | – |
| CFHT short, 60 s | **4.0** | ± 1.0 | 0.003% | 6 | 95,000 | 443 |
| CFHT survey, 180 s | **5.0** | ± 1.8 | 0.009% | 13 | 200,000 | 1,868 |
| CFHT Milky Way, 300 s | **9.5** | ± 2.1 | none in 19,000 | 9 | 65,000 | 2,536 |
| CFHT Milky Way deep, 570–1,070 s | **11.5** | ± 1.1 | none in 11,000 | 6 | 39,000 | 1,747 |
| VST sharp night, 0.7″ | **4.5** | ± 1.3 | 0.022% | 8 | 135,000 | 2,014 |
| VST blurred night, 1.3″ | **4.5** | ± 1.9 | 0.041% | 8 | 125,000 | 832 |
| Hubble infrared | **8.0** | ± 1.8 | none in 16,000 | 4 | 60,000 | 486 |
| Hubble optical | one image proves nothing | – | – | 8 | 91,000 | – |
| Rubin alerts | **5.0**, Rubin's own limit | ± 0.8 | not measured | 7,009 visits | – | 5,800 pairs |

- **S/N needed:** the lowest S/N, in steps of 0.5, that at most 1 in 100 empty places reach. The 1% is the random-place limit of the detection standard.
- **Std:** how much the measured S/N of a real object scatters around its true S/N, for objects from the mark to 2 above it. An object of true S/N 4.5 in DECam survey images is read with a scatter of ± 1.1 from image to image.
- **Two images** are for one place. A search tries many: multiply by the number of independent places inside the error region.

`snr_intervals.py standard` prints the marks. A test compares them with `ORBIT_SNR` in the grader, so measuring again shows if one moved.

## What to take from it

- **Use a mark only where an orbit says to look.** A blind search tries many places, so 1 in 100 is far too often there.
- **The image itself decides.** In images of the same field, filter and depth, strong noise can be up to ten times as common. A random-place test on the very image beats this table.
- **Ask for a second image rather than a stronger one.** Both of two images reach the mark at no more than 0.04% of empty places. A stack is weaker, because one bad image can carry it: 0.2–0.9% of empty places reach the mark in a stack of three.
- **Near the mark an object looks brighter than it is,** by about 0.5–1.2 from the ground and 2.2 in Hubble infrared, because we take the best value within 0.3″.
- **Brighter objects scatter more:** ± 1–3 at S/N 16–30 and ± 2–8 at 40–80. Small errors in the star shape then matter more than noise.
- **A coadd cannot confirm a mover.** It averages many nights, so a moving object is smeared out or clipped. Use it to show that a place is empty. Its noise is 1.3 times wider than its S/N says.
- **Hubble optical exposures** (about 500 s, cosmic rays kept) prove nothing alone or in pairs: 1 in 100 empty places reach S/N 500. Use the infrared ones, or ask for four or more.
- **Rubin** alerts scatter the same in the deep fields and the wide survey, and in all six filters.

## How it was measured

[`snr_intervals.py`](../scripts/common/snr_intervals.py) does it; results are local in `data/common/snr_intervals/`.

- **Noise:** 20,000 random places per image that read below S/N 3 in another image, at least three star widths from any source there. Counting places beside sources too, noise reaches the mark 1.3–2.8 times as often. For coadds the other image is another filter, so some of these places hold real, strongly coloured galaxies.
- **Real sources:** stars and galaxies found in one image, with the true S/N from the remaining images. The image under test never picks its own sources.
- **Std:** half the range that holds the middle 68%, so a few wild values do not set it. The error of the true S/N is taken out.
- **Real moving objects:** 61 DECam positions of known TNOs at their JPL places. The std is 0.8 at S/N 4–8 (24 positions) and 1.6 at 8–16 (27), close to the stars although the bodies change in brightness. All 51 reach the DECam marks. Known movers were not measured on the other telescopes.
- **Rubin:** 676,000 pairs of detections of known objects within one hour. Rubin sends nothing below its limit, which makes the std there too small; at S/N 8–12 it is 1.0.

**Limits:** few fields each, and the classes differ in filter and field as well as depth, so a difference of 0.5 between them means little. The Subaru survey mark came out as 5.0 from 16 images and as 4.5 from all 22. Trailed, fast objects were not tested. The stacks our own searches build have their own false-alarm tests and are not here. Pan-STARRS is missing: only 22 small cutouts are on this Mac.
