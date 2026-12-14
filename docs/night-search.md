# Night searches

## Night search with `v13_d180`, 14 December 2026 — nothing convincing

It was queued before the evaluation verdict, so treat the results as leads only. `scripts/multiseason_search.py run` searched 100 tiles (E1 76, X2 11, X1 8, C3 3, X3 2; 2.33 deg²) in 108 minutes with no failures. Results are in `data/multiseason/` and stay on this Mac.

- 18 detections, about 12 false alarms expected (p = 0.05). All are within 0.36 of their tile's cutoff.
- In the cutouts, the strongest nights of several of the highest-ranked ones lie on star glow or streaks. The rest have mostly clean backgrounds and cannot be judged by eye: an object this faint (about magnitude 25.5) gives only about 1.8σ per night, so looking like noise on single nights is expected and does not count against it. The case against them is that chance alone predicts about this many.
- 57 of the 100 tiles have three seasons on less than 60% of their area, where this search is nearly blind.

**The archive has far more images than we use.** `scripts/bench/unused_images.py` compares field-wide archive lists (`data/multiseason/archive/`) with the images searched. At the nine detections with clean backgrounds, the search used 51–82 exposures, while 211–276 more public DES r, i and z exposures from 2015–2017 cover the same spots, on 19–30 further nights in 2016 alone. Our lists kept only the sharpest nights of each season. Together the unused ones should give a real object of that brightness a signal of 14–17, so about 30 exposures per detection can test each one independently. Most depths are estimated from similar exposures, but the same estimate reproduces the measured scores within 25%.

**Fresh-image test of those nine, 14 December 2026: none confirmed.** `scripts/bench/fresh_images.py` tested each on 46 exposures from 14–15 nights of 2016 that no search had used. The exposures and rule were fixed before download (`data/multiseason/fresh/freeze.json`) and it ran once. To pass, a detection needed 5; they scored 1.9–2.9, the same as empty sky (median 2.4–2.6), while fakes of the same brightness had medians of 4.2–7.4. By the rule, #8, #10, #12, #14 and #17 are rejected. #6, #9, #11 and #15 stay open only because fewer than the required 80% of fakes (62–79%) reached 3.5 there. They are not candidates. The nine others were judged probable defects by eye and were not tested.
