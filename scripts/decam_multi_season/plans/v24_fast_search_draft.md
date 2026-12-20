# v24: a 5x faster night search — draft plan, not frozen, nothing run

Status: draft, 19 Dec 2026. Nothing in this plan has been run. Parameters marked TBD are chosen on retired
development tiles before freezing (section 4). After the freeze, the plan, code and criteria do not change.

## 1. Starting point (exact, already checked)

Baseline: v17_fast with the v23 anchor scan, which gives the same outputs as v17 (parity set 15/15,
`bench/parity_set/check_20261219_123335.json`). The profile was taken on retired tile c2_t-04+00 with kept maps,
all 31 controls, 32 searches and no stage timers (`bench/v17_profile/c2_t-04+00_0_fast_v23_nostage_*.json`).

| Part | s per tile | Share |
|---|---:|---:|
| Linker (Metal call) | 24.6 | 68% |
| — stage1a coarse velocity scan (about 40k cells x 13 inner nights per seed) | ~15 | |
| — stage1a top-8 refinement | ~6 | |
| — stage1b + stage2/3 | ~3.5 | |
| Anchor scan (Metal call, v23) | 7.5 | 21% |
| Everything else on the calling thread | ~4 | 11% |
| Search total | 36 | |

Exact headroom left, measured: the coarse scan is about two-thirds memory-bound, and overlapping CPU work with
the GPU saves at most about 4 s. Together that is about 1.1–1.25x, so 5x (about 7 s per tile) needs changes to
outputs.

Arithmetic for 5x: the linker must drop to about 3 s (8x) and the anchor scan to about 2.5 s (3x), with the
remaining 4 s halved by overlap. Linker cost scales with the number of seeds, 17k–25k per search now (cap 26,000).

## 2. Candidate changes (knobs)

| Knob | What changes | Expected effect on time | Risk to sensitivity |
|---|---|---|---|
| K1 seed budget | `max_seeds` 26,000 → N, keeping the highest anchor scores (the existing ordering) | linker ∝ N | faint movers whose anchor score is low but whose other seasons are strong |
| K2 seed floor | seeds need `best >= eff_thr + d` instead of `eff_thr` | as K1, adapts to the tile | as K1 |
| K3 link grid | stage1a parallax steps 5 → 3, or keep k0 = 4 instead of 8 per thread | stage1a about 0.6x, refinement about 0.5x | velocity or distance coverage between grid points |
| K4 anchor track grid | thinner track grid in the anchor scan (fewer of its 179k tracks), finer only near seeds | anchor about 0.3–0.5x | peaks between thinned tracks score lower |
| K5 overlap (exact) | next control's anchor scan runs while this one's CPU work finishes | up to −4 s | none, checked by the parity set |

K1/K2 and K4 are expected to carry most of the gain. K5 needs only the parity set.

## 3. Criteria (to be frozen unchanged)

Paired test, same fakes and noise in both arms, each arm cutting at its own 5 false alarms per deg²:

- `main_no_loss`: v24 finds at least 98% as many of the main-band fakes as the baseline, and the paired
  one-sided p_worse is at least 0.05.
- `near_no_loss`: the same for 180–250 AU fakes.
- `clean_sky`: on real sky, v24 has at most baseline + 1 detections above its cutoff per tile.
- `speed`: the median per-tile search wall time is at most 0.2x the baseline's, measured paired on the same
  machine with kept maps, real search plus all 31 controls.

All four must pass. Losses and failures are reported as they come out.

## 4. Choosing the knobs (development tiles only, before the freeze)

On retired development tiles only (C2, E1 development rows), never E2, and nothing that will be validation or
evaluation sky:

1. For 2 retired tiles with 600 raw-image fakes each (gravity orbits, KBO colours, light-time, empirical star
   shapes), log for every baseline candidate above cutoff its seed's anchor score and rank. This gives the
   K1/K2 loss curve with no extra search runs.
2. Time K3 and K4 settings with `v23_link_bench.py` and `v23_anchor_bench.py`.
3. Choose the cheapest combination that keeps at least 99.5% of the development fakes the baseline finds and
   reaches the speed target. Record all settings tried. These tiles are then development tiles for good.

## 5. Validation, then evaluation

- Validation: fresh tiles not used above (TBD, needs your choice and possibly downloads, which need a yes).
  600 raw-image fakes per tile with fixed seeds (not Python's `hash()`), the same 30 shuffles plus the
  anti-parallax control in both arms, paired with `harness.py plan / freeze / run / report`.
- Evaluation: only after validation passes, on separate fresh tiles with the same frozen criteria.
- Only an evaluated, passing v24 is eligible for production, and starting production needs your approval.

## 6. Open decisions

- Which tiles are validation and evaluation sky, and the download budget for them.
- Whether K4 (changing the anchor track grid) is acceptable in scope, or only K1–K3 and K5.

## 7. Development results so far (19 Dec 2026, exploratory, retired tiles only)

Tiles c2_t-04+00, c2_t+02+06 (edge tile, 34% coverage) and c3_t+03-03. 600 raw-image fakes per tile in 4 rounds
of 150 (gravity orbits, KBO colours, 250-2000 AU), each setting cut at its own 5 false alarms per deg² from its
own real search plus 31 controls. Results under `data/decam_multi_season/bench/v24_dev/`.

Exact first: v23 now also prunes with a Cauchy–Schwarz snr² window bound, which matters where windows reach
uncovered sky. Parity set 15/15 (`check_20261219_145208.json`). All 31 controls, seconds per tile:

| | c2_t-04+00 | c2_t+02+06 | c3_t+03-03 | Total | vs v17 |
|---|---:|---:|---:|---:|---:|
| v17 | 44.2 | 88.1 | 89.1 | 221.4 | 1.00x |
| v23 (exact) | 38.0 | 18.0 | 61.2 | 117.2 | 1.89x |
| step3 | 20.6 | 7.3 | 19.7 | 47.5 | 4.66x |
| s8k_step3 | 13.7 | 6.9 | 18.7 | 39.3 | 5.63x |

Fakes found out of 1,800, against the exact baseline's 934:
- seeds8k 928 (p_worse 0.016)
- k0_4 933 (no loss, but only 1.05x)
- step3 908 (−2.8%, Δm50 −0.06 mag)
- s8k_step3 903 (−3.3%)
- s4k_step3 885 (−5.2%)

Lowering the seed threshold with step 3 recovered none of the lost fakes. 25 of the 46 lost fakes have no
candidate within 2 arcsec, some of them bright. So the coarser seed grid misplaces seeds; faint scores are not
the cause. Next candidate knob, K6: scan at step 3, then refine each seed's position on the step-2 grid with its
best track before linking.

Further step-3 tests on the same three tiles, fakes found out of 1,800 against the baseline's 934:
- Seed re-centring on the full-resolution maps, ±2 px with each seed's own track: 913 (−2.2%, p_worse 0.005,
  3.87x vs v17). With an 8k seed cap: 904.
- Finer velocity grid at step 3 (tol 1.0): 901. With re-centring: 905.

Neither seed position nor velocity resolution explains the step-3 loss. The remaining explanation is
undersampling: the anchor reads every 3rd map pixel, so a fake's peak can fall between samples. The next test
would be a step-3 anchor that keeps the brightest pixel of each 3x3 block instead of one fixed pixel. That is a
Metal kernel change. No setting tested so far found more fakes than the baseline.

### Later development sweeps (19 December, exploratory, same three retired tiles)

Reference is exact v23 (search plus 31 controls about 129 s over the three tiles; v17 about 221 s). Speed is the
median per-tile ratio against v23. Fakes found of 1,800, 250–2,000 AU unless stated. Folders under bench/.

- v25_pool: step-3 anchor keeping the best-SNR pixel of each 3x3 block: 917 of 934 (p_worse 0.021), 1.43x. It
  fixes part of the undersampling but is slower than plain step 3 and still fails the loss criterion.
- v26_search: a physical motion bank on a triangular lattice, a dense 2x2-per-thread Metal anchor, three dp
  planes in the linker, and a local 81-trial rescoring of a wider shortlist. Best arm "deep" 930 (p_worse 0.34) at
  2.94x; "local" 912 at 7.0x.
- v27_bands: three independent anchor shortlists by distance (≤350, ≤750, ≤2,000 AU), each rescored locally,
  then one common linker. "three": 948 (+14, p_worse 0.97) at 5.98x, real-sky detections above cut 0,1,0 vs 2,2,0.
  At 180–250 AU (v27_near, same controls) "three" found 910 of the baseline's 924 (p_worse 0.046), so it fails
  the near criterion narrowly. The interior C2 tile accounts for most of the near loss.
- v28_radial (bench/v28_radial/20261219_164041, near: bench/v28_near/20261219_164922): v27 "three" plus a v18
  radial refit of linked peaks nearer than 450 AU with score ≥6.6 ("radial"), and the same with a wider nearest
  band, 9,500 rescored and 2,450 linked ("wide"). The "three" arm reproduced v27 exactly (948 / 910).

  | Arm | 250–2,000 AU | p_worse | 180–250 AU | p_worse | Median speed vs v23 | Per-tile speed |
  |---|---:|---:|---:|---:|---:|---|
  | v23 | 934 | – | 924 | – | 1.00x | – |
  | three | 948 | 0.97 | 910 | 0.046 | 5.14x | 5.1, 3.6, 8.7 |
  | radial | 939 | 0.78 | 914 | 0.13 | 4.17x | 4.2, 3.5, 9.5 |
  | wide | 939 | 0.78 | 917 | 0.22 | 4.75x | 4.8, 3.3, 8.5 |

  Real-sky detections above cut were 0,1,0 for every arm against 2,2,0. The refit also lifts control scores, so
  cutoffs rise by 0.2–0.3 and the main band loses 9 fakes against "three". "wide" passes both loss criteria but
  misses the speed criterion (4.75x). "three" passes speed but misses near_no_loss (p 0.046). The edge tile
  c2_t+02+06 limits the median at about 6 s per arm. Neither meets the 99.5% development selection rule at
  180–250 AU (917 of 924 is 99.2%). Timing varies by about 15% between runs ("three" was 5.98x in v27).

## 8. Validation of v27 "three" (frozen 19 Dec 2026, plans/v27_three_validation.json): FAILED

Fresh tiles e1_t-03+02 (5 seasons), e1_t-01+02 and x3_t-03-04, chosen by the user before any run. 1,800 fakes per
band, paired against exact v23. Results in bench/validate_v27_three/report.json.

| Criterion | Result | Pass |
|---|---|---|
| main_no_loss (250-2,000 AU) | 1,326 vs 1,294 (+2.5%, gained 47, lost 15, dm50 +0.07) | yes |
| near_no_loss (180-250 AU) | 1,257 vs 1,301 (−3.4%, gained 22, lost 66, p_worse 1.4e-6, dm50 −0.08) | no |
| clean_sky | 0 real-sky detections above cut on every tile, both arms | yes |
| speed | 5.41, 3.93, 5.99 per tile, median 5.41x | yes |

The near loss is on every tile (−22, −14, −8). v27_three is not eligible for evaluation. A pre-freeze smoke run on
the retired tuning tile e1_t-04+02 (clean round only) gave 3.9x. These three tiles are now used; any diagnosis on
them must first add them to development.json.

## 9. Near-band diagnosis after the failed validation (development only)

The three validation tiles were added to development.json first. On them, three's 66 lost near fakes were half
without any candidate and half below cut, spread evenly over 180-250 AU, 30 of them bright (v23 score > 9). Six
development tiles (c2_t-04+00, c2_t+02+06, c3_t+03-03, e1_t-03+02, e1_t-01+02, x3_t-03-04), 3,600 fakes per band.
Runs bench/v29_near/20261219_173403 and bench/v30_near/20261219_180452.

| Arm | 250-2,000 AU (v23 2,228) | 180-250 AU (v23 2,225) | near p_worse | Median speed vs v23 |
|---|---:|---:|---:|---:|
| three | 2,274 | 2,167 | 1e-6 | 5.28x |
| five linker planes (p5 / p5k8) | 2,261 / 2,278 | 2,156 / 2,166 | <=1e-6 | 4.87x / 4.67x |
| near band 2x budget | 2,278 | 2,184 | 4e-4 | 4.27x |
| near band 2.4" | 2,275 | 2,185 | 4e-4 | 4.50x |
| near band velocity 2", curvature 3" | 2,285 | 2,183 | 2e-4 | 3.88x |
| near band velocity 3", curvature 2" | 2,281 | 2,179 | 7e-5 | 5.15x |
| near band split 180-250 at 2", 250-350 at 2.5" | 2,276 | 2,201 | 0.027 | 3.62x |
| near band 2" (near_fine) | 2,285 | 2,205 | 0.049 | 3.56x |

The linker is not the cause. Motion resolution in the 180-350 AU anchor band is: both velocity and curvature
spacing matter, and only 2" in both comes close to v23 at 180-250 AU, still marginally short. 2" triples that band's
tracks (4.3k to 13.4k on c3_t+03-03) and doubles the anchor time, which dominates (profile: anchor 11.0 s, linker
1.8 s of 13.4 s for 32 searches).

v20 streaming map builder: byte-identical to the v17_fast worker on five-season e1_t-03+02, clean and one fake
round (bench/v20_parity/20261219_183014.json), 1.3x faster. Development sweeps now use it.

## 10. Validation 2 of v27 "three" (frozen 19 Dec 2026, plans/v31_three_validation.json): PASSED

The user accepted up to a 5% loss at 180-250 AU before this run. The search code is unchanged from validation 1.
Fresh tiles e1_t+04+01 (5 seasons), e1_t-01-02 and x3_t-02+03, chosen by a rule fixed before any run.
Results in bench/validate_v27_three_2/report.json.

| Criterion | Result | Pass |
|---|---|---|
| main_no_loss (250-2,000 AU) | 1,248 vs 1,228 (+1.6%, gained 51, lost 31, p_worse 0.99, dm50 +0.04) | yes |
| near_bounded_loss (180-250 AU, >= 95%) | 1,186 vs 1,213 (97.8%, gained 29, lost 56, p_worse 0.002, dm50 −0.05) | yes |
| clean_sky | real-sky detections above cut 0,0,1 vs 0,0,0 | yes |
| speed | 5.57, 3.33, 7.47 per tile, median 5.57x | yes |

The 180-250 AU loss is real here too (p_worse 0.002), as accepted. v27_three is now eligible for evaluation on
separate fresh tiles with the same criteria.

## 11. Evaluation of v27 "three" (frozen 19 Dec 2026, plans/v32_three_evaluation.json): FAILED on speed

Same criteria and code as validation 2. Six fresh tiles: e1_t-05+02, e1_t-03+03 (five seasons), e1_t+00+00,
e1_t-02+00, c3_t-03+01, c3_t-05+03. Results in bench/evaluate_v27_three/report.json.

| Criterion | Result | Pass |
|---|---|---|
| main_no_loss | 2,519 vs 2,464 (+2.2%, gained 109, lost 54, dm50 +0.08) | yes |
| near_bounded_loss (>= 95%) | 2,290 vs 2,341 (97.8%, gained 61, lost 112, p_worse 6e-5, dm50 −0.05) | yes |
| clean_sky | 0,0,0,1,0,0 vs all 0 | yes |
| speed (median >= 5x) | 4.89, 5.01, 3.79, 4.48, 6.93, 5.74; median 4.95x | no |

The speed median missed by 1%. Run-to-run timing varies by about 15%, but the criterion is frozen and is not
revised. v27_three is not eligible for production. Three-season E1 tiles are the slowest case (3.3-3.9x).

## 12. User exception (19 Dec 2026)

After the failed evaluation the user chose to use v27_three anyway, as an explicit exception
(plans/v27_three_exception.json). Night runner: multiseason_search_v27.py, results in
data/decam_multi_season/multiseason_v27/. Smoke run on retired e1_t-04+02: 28.8 s for the whole tile (map build
about 20 s), early stop after 7 controls, no detections. Production runs still need the user's approval.
