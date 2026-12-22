# Season matching at 130–180 AU, 22 December 2026

**Status: [stage 0](status.md#season-matching-simulation--22-december-2026) and the [noise check](status.md#season-matching-noise-on-real-2017-pixels--22-december-2026) passed. [Stage 1](status.md#season-matching-on-e1-frozen-test--22-december-2026) passed too. [Stage 2](status.md#season-matching-on-c1-frozen-test--22-december-2026), on C1, failed. [Stage 3](#stage-3-a-cutoff-for-each-field) sets the cutoff for each field and [passed on new shuffles of C1](status.md#a-cutoff-for-each-field-new-shuffles-of-c1--22-december-2026).** Each stage is frozen by a commit before it starts. After its results are seen, its rules do not change.

**Main goal, changed on 22 December after stage 0:** at least 10 times fewer false alarms than the 2016 search alone (5 per square degree), while finding at least as many objects. Extra depth is secondary.

**Question:** does searching 2016 and 2017 separately in E1, then matching peaks on orbit and brightness, find more faint objects than the 2016 search alone at the same false alarm rate?

**Why:** a longer time span needs many more trial orbits ([Geringer-Sameth et al. 2025](https://arxiv.org/abs/2509.25428v1)). Two short searches add their costs instead of multiplying them, and a chance pair must agree in position, drift and distance.

## Method

1. Search each season alone with the 130–180 AU detector, sixteen nights each. Keep peaks down to 5.5.
2. Start from every peak in either season. Take all bound orbits it allows, including the unknown line-of-sight speed, and carry them to the other season.
3. Search only along those orbits in the other season's maps. Start with a floor of 4.0.
4. Score each pair with **one orbit and one brightness** over all 32 nights, allowing for colour and rotation. Refine the orbit locally. Never add the best scores of separate orbits.
5. Merge duplicates, including pairs found from both sides.
6. Set the cutoff at 5 false alarms per square degree on night shuffles that go through steps 1–5. Shuffle each season independently.

An object drifts a median of 570″ in a year, and up to about 1,200″, in our simulated population. A tile is about 510″ wide, so matching runs across the field. Objects that leave the field count as lost.

## Stage 0: simulation, no downloads

Use the real 2016 and 2017 night dates and Gaussian noise. Compare 2016 alone, this method, and requiring a 5.5 peak in both seasons. Use the same injected objects and measure each cutoff on noise.

**Go on only if** the method gains at least 0.10 mag in 50% depth over 2016 alone, and the lower end of the 95% interval is above 0.05. This is an optimistic case, so a failure here ends the experiment.

**Frozen settings:** `.venv/bin/python -B scripts/decam_multi_season/evaluate/season_match_sim.py work/season-match/stage_0.json --seed 2026122201 --fakes 4000 --area 6 --trials 20000`. The decision uses `gain.match`.

- **Noise:** Gaussian on every night. The scores of the noise peaks that start a match are drawn from the 6,426 real E1 shuffle peaks above 5.5 (2,394 per square degree). The 2017 search gets more of them, in proportion to the orbits it must try.
- **Nights:** the sixteen of the E1 search, and the sixteen deepest of nineteen measured in 2017, each with its measured depth.
- **2016 alone:** the live field cutoff, 6.77, on the same objects and noise.
- **Lost objects:** a recovered pair must follow the true path within 1.5″ RMS. Objects outside the E1 tiles in 2017 count as lost.
- **Also reported, not used to decide:** starting from 2016 only, and requiring a peak in both seasons.
- **Still optimistic:** no artifacts, star halos, gaps between CCDs, colours or errors in lining up the seasons.
- **Tried before freezing:** seeds 1 and 11 on small samples, to test the code and the number of trial orbits. Both showed a gain above the limit.

## Noise check on real 2017 pixels, no downloads

In a second simulation (seed 77, 40 square degrees, chosen after seeing stage 0), a joint score of 8.24 found as many objects as 2016 alone, with 0.15 false pairs per square degree instead of 5. Real pixels can be worse. This check measures that for matches that start from 2016.

**Frozen settings:** `.venv/bin/python -B scripts/decam_multi_season/evaluate/season_match_pixels.py work/season-match/pixels.json --seed 2026122202 --peaks 200000 --fakes 4000`

- **2017 pixels:** the nightly maps already built around `t+02-05`, `t+05-01`, `t-03+05` and `t+03-04`, which hold 13 to 16 of the sixteen nights. Orbits are placed at least 150 pixels from the peak each set was built for, with data on at least 8 nights. Half of the placements shuffle the nights.
- **2016 side:** Gaussian noise with real shuffled peak scores.
- **Checks:** the 2017 nights must pass the live search's tests for enough nights, no single dominant night, and an even brightness. No night counts for more than 4 sigma.
- **Comparison:** the same number of peaks on Gaussian noise with the same gaps and depths.

**Pass:** the upper 95% limit of the false pair rate at 8.24, on real pixels with the checks (`pixels.checked.all`), is at most 0.5 per square degree, and the fakes found there are at least 95% of those on Gaussian noise. **Fail:** the lower limit is above 0.5, or too few fakes are found. Anything else is inconclusive. The limits resample the four tiles.

**Not covered:** matches that start from 2017, artifacts in the 2016 images beyond their effect on peak scores, and sky outside these four places. Only simulated noise on these maps was examined before freezing.

## Stage 1: E1 images

E1 is development sky. Use the same gravity fakes with KBO colours in both seasons' raw images, r 23–26 and 130–180 AU. Tune on one half of the field and report the other half once. Before that report, commit the settings, tiles, seeds and number of fakes.

The method now also keeps the 2016-only search, because 12% of simulated objects left the field by 2017. The match and the 2016-only search share the 5 false alarms per square degree. Fix the split on the tuning half.

**Pass:** at least as many fakes recovered as by 2016 alone at 5 false alarms per square degree, with the upper 95% limit of the measured false alarm rate, resampled over tiles, at most 0.5. Also report the gain in 50% depth at equal false alarm rates. Report gains, losses, run time and objects that left the field. Also compare with 2016 alone followed by the other-season search, to show whether starting from 2017 helps.

### Frozen for the southern half, 22 December 2026

An object is found by **a pair with a joint score of 9.0 or more, or a 2016 peak of 7.4 or more**. On 40 northern shuffles (60 deg²), 9.0 gave 0.03 false pairs per square degree and 8.8 gave 0.13, for one fake fewer of 1,776. Both searches use the live 3″ tracks. The pass rule is the one above, with 6.768, the live cutoff, for 2016 alone.

```bash
O=work/season-match
E=scripts/decam_multi_season/evaluate
SOUTH=($(.venv/bin/python -c "import json;print(*[r['tile'] for r in json.load(open('work/near-field/tiles.json')) if r['tile'][-3]=='-'])"))
.venv/bin/python -B $E/season_match_maps.py $O/noise_south 2016 noise --shuffles 40 --seed 52000 $SOUTH
.venv/bin/python -B $E/season_match_test.py $O/e1 south $O/south.json --shuffles 40 --seed 52001
.venv/bin/python -B $E/season_match_report.py $O/south.json $O/noise_south/noise_2016
```

- **North, same procedure:** 1,113 of 1,776 fakes against 922 by 2016 alone. 50% depth 25.39 against 25.10. False alarms 0.03 per square degree, upper limit 0.54, because only 5 shuffles of 2016 (7.5 deg², none false) were made. Hence 40 for the south.
- **Tiles:** the 61 with a negative last number. 24 fakes each (1,464), seed 20301300, already in the maps.
- **False alarms:** pairs from 40 shuffles of the other season, and 2016 peaks from 40 new shuffles. The two rates add. The upper limit is the end of the two-sided 95% interval, from resampled tiles or from the counts alone, whichever is higher.
- **Not entirely fresh:** the 7.4 was first chosen on 31 shuffles of 56 tiles that all lie in the south. Northern noise alone predicts 0.07 to 0.15 per square degree there, so it stays. The test uses other shuffles. The live 6.768 also used noise from the whole field. The 2016 search of these tiles, with other fakes, is in [status](status.md). No southern fake or pair of this test was used.
- **Real sky:** any southern pair is an unverified lead.

## Stage 2: C1, a second field

The fixed cutoffs of stages 1 and 2 are in the report script of commit `8e31d6d`.

Chosen on 22 December 2026: 29 sharp nights in 2017, and the 2016 images are here. The rules are those of stage 1, unchanged: a pair with a joint score of 9.0 or more, or a 2016 peak of 7.4 or more. E2 stays sealed.

**Pass:** at least as many fakes as 2016 alone at C1's live cutoff, 6.73, with the upper 95% limit of the false alarm rate at most 0.5 per square degree.

```bash
O=work/season-match/c1
E=scripts/decam_multi_season/evaluate
for KIND in clean fake; do for YEAR in 2016 2017; do .venv/bin/python -B $E/season_match_maps.py $O $YEAR $KIND --field c1; done; done
.venv/bin/python -B $E/season_match_maps.py $O 2016 noise --field c1 --shuffles 20 --seed 62000
.venv/bin/python -B $E/season_match_test.py $O all $O/result.json --field c1 --shuffles 20 --seed 62001
.venv/bin/python -B $E/season_match_report.py $O/result.json $O/noise_2016 --maps $O
```

- **Tiles:** all 135, with 24 fakes each (3,240), seed 20301300, on the same exposures of both years.
- **Nights of 2016:** the sixteen of the [earlier C1 search](status.md#c1-c2-and-c3-at-130180-au--22-december-2026). Its 18 peaks are known, so the 2016 side is not fresh sky. Matching with 2017 is.
- **Nights of 2017:** the sixteen with the most signal within 120 days, at most four exposures a night, seeing 1.6″ or better: 63 exposures. One more, `c4d_171027_025545`, was left out because the archive's file does not match its own MD5. Zero points come from stars shared with 2016, as for E1.
- **Maps:** 6524 × 4624 pixels for 2016 and 7936 × 5800 for 2017, which hold every orbit's path. The earlier C1 search used 4408 rows, which cut the most extreme ones.
- **Real sky:** any signal is an unverified lead.

## Stage 3: a cutoff for each field

Stage 2 failed because the 9.0 of E1 is too low for C1. Now each field sets both cutoffs on its first 10 shuffles, for 0.05 false alarms per square degree each: an exponential fit in score²/2 to pairs above 8 and to 2016 peaks above 6 (`season_match_report.py`). Only the other shuffles measure the false alarms.

**Development, on results already seen:** C1 gets 9.48 for pairs and 7.58 for 2016 peaks, finds 1,776 fakes against 1,478 by 2016 alone, and has 0.04 false alarms per square degree, upper limit 0.27. E1 south gets 9.10 and 7.57, finds the same 949, and has none in 35 deg², upper limit 0.16.

### Fewer shuffles, after 3a

The cutoffs now use only as many shuffles as hold 100 scores in the tail: 1 on C1 and 2 on the whole of E1 for pairs, and the shuffle saved by the clean search for 2016 peaks. In 300 random choices from saved shuffles, 97.5% let through at most 0.1 false pairs per square degree of the others. That was chosen on shuffles already seen, so 3b has to confirm it. The extra 2016 shuffles of a test come from the clean search itself (`season_match_maps.py ... clean --shuffles N`), with identical results.

A real search needs no fakes or extra shuffles:

```bash
.venv/bin/python -B scripts/decam_multi_season/evaluate/season_match_search.py work/season-match/c1 --field c1
```

On C1 and E1, once both years are searched, it takes about a minute: 67 and 61 s. With the searches, about 18 minutes on C1. Neither field has a lead.

### 3a: new shuffles of C1, frozen 22 December 2026

Run with the scripts of commit `a2e3016`, where ten shuffles set the cutoffs.

This checks the rule on noise it has not seen, but on the same images and fakes. It cannot replace a test on another field (3b), which needs its own approval for downloads.

**Pass:** as in stage 2: at least as many fakes as 2016 alone at 6.73, and the upper 95% limit of the false alarm rate at most 0.5 per square degree.

```bash
O=work/season-match/c1
E=scripts/decam_multi_season/evaluate
.venv/bin/python -B $E/season_match_maps.py $O/fresh 2016 noise --field c1 --shuffles 20 --seed 63000
.venv/bin/python -B $E/season_match_test.py $O all $O/fresh/result.json --field c1 --shuffles 20 --seed 63001
.venv/bin/python -B $E/season_match_report.py $O/fresh/result.json $O/fresh/noise_2016 --maps $O
```

## Images

The archive has 104 r, i and z exposures of E1 on 26 nights of 2017, four per night. No CCD has more than 15 of those nights in our copies, and the detector needs exactly sixteen.

| Sixteen nights of 2017, all 60 CCDs | |
|---|---|
| Chips needed | 3,840 |
| Already on this Mac or Drive, image and mask | 1,061 |
| Missing | 2,779 |
| Archive transfer | 21.14 GB, without retries |

**Downloaded on 22 December**, 21.2 GB with the matching masks. The first list mixed the archive's two processed copies of each exposure. [What went wrong and the repair](status.md#searching-2017-alone--22-december-2026).

These are the sixteen nights of stage 0, 64 exposures, sized from the archive's file records on 22 December. The download needs approval. This Mac has 60 GB free after 27.9 GB of images that are also on Drive were deleted here. All E1 images were kept.

## Code

- `detect/near_des.py` and `maps/strip_tiles.py`: take the season and reference date as inputs. 2016 results must stay identical.
- `detect/season_match.py`: allowed orbits, matching and the joint score, with tests.
- `evaluate/season_match_maps.py`, `season_match_test.py`, `season_match_report.py`: the search of each year, the matching, and pass or fail.
- `evaluate/season_match_search.py`: a real search of a field, without fakes.
- `evaluate/season_match_dev.py`: 12 tiles of E1 and C1 in 35 s, to compare a change of the matching with an earlier version. With `--search` it takes about 17 minutes, mostly to build maps.
- Results stay local in `work/season-match/`.

A failure removes the new scripts and leaves the result in [status](status.md). Any peak on real sky is only a lead until checked on independent images. The 15 E1 peaks already examined cannot serve as a fresh test.
