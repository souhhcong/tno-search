# Pooled Multi-Field Benchmark Report: v10_baseline

- **Fields:** s1, c2 (300 realistic fakes total)
- **Total sky area:** 0.0504 deg² · **Total positive-control area:** 0.3023 deg²
- **Positive-sign controls:** anti-parallax max = `7.8191` · time-shuffle max = `8.5361` · pooled max = `8.5361`
- **Total search runtime:** 281.1 s

## Pooled Operating Points (Matched FAR)

| Operating point | Threshold | Ctrl FAR (FP/deg²) | Ctrl FP | Clean peaks | m50 | Overall recall | Track recall | Eligible (≥5n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_ctrl` | 8.536 | 0.0 | 0 | 0 | 24.57 | 179/300 (59.7%) | 179/300 (59.7%) | 179/282 (63.5%) |
| `far_5` | 7.974 | 3.3 | 1 | 0 | 24.71 | 189/300 (63.0%) | 189/300 (63.0%) | 189/282 (67.0%) |
| `far_10` | 7.843 | 9.9 | 3 | 0 | 24.74 | 192/300 (64.0%) | 192/300 (64.0%) | 192/282 (68.1%) |
| `far_30` | 7.524 | 29.8 | 9 | 2 | 24.82 | 198/300 (66.0%) | 198/300 (66.0%) | 198/282 (70.2%) |
| `legacy_neg` | per-field | 29.8 | 9 | 0 | 24.79 | 196/300 (65.3%) | 196/300 (65.3%) | 196/282 (69.5%) |

## Pooled Breakdown at `zero_ctrl` (0 FP on all positive controls)

### By Magnitude

| mag_r | Recall | 95% CI |
|---|---:|---:|
| 22.5-23.0 | 37/41 (90.2%) | 76.9–97.3% |
| 23.0-23.5 | 33/40 (82.5%) | 67.2–92.7% |
| 23.5-24.0 | 46/53 (86.8%) | 74.7–94.5% |
| 24.0-24.5 | 35/42 (83.3%) | 68.6–93.0% |
| 24.5-25.0 | 24/44 (54.5%) | 38.9–69.6% |
| 25.0-25.5 | 4/42 (9.5%) | 2.7–22.6% |
| 25.5-26.0 | 0/38 (0.0%) | 0.0–9.2% |

### By Distance (AU), Color, and Rotation

| Slice | Recall | m50 |
|---|---:|---:|
| 250-400 AU | 31/68 (45.6%) | 24.14 |
| 400-800 AU | 54/91 (59.3%) | 24.57 |
| 800-2000 AU | 94/141 (66.7%) | 24.77 |
| neutral (r-i<0.4) | 71/116 (61.2%) | — |
| red (r-i>=0.4) | 108/184 (58.7%) | — |
| steady (amp<0.2) | 72/124 (58.1%) | — |
| variable (amp>=0.2) | 107/176 (60.8%) | — |

## Per-Field Summary

| Field | Legacy `-psi` max | Anti-parallax max | Shuffle max | `zero_ctrl` m50 | `zero_ctrl` recall | Clean peaks | PSF fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1` | 7.7161 | 7.8191 | 8.5361 | 24.36 | 53.3% | 0 | 0 |
| `c2` | 7.4729 | 7.6254 | 7.974 | 24.83 | 68.0% | 0 | 0 |

## Bright Eligible Misses (`mag_r < 24.0`, ≥5 nights on CCD, missed at `zero_ctrl`)

- **Missed:** 10/126
- **DQ-masked (<5 unmasked nights):** 2
- **Red (`r-i >= 0.4`):** 6 · **Variable (`amp >= 0.2`):** 6 · **Distant (`800–2000 AU`):** 4
