# Pooled Multi-Field Benchmark Report: v10_baseline

- **Fields:** s1, c2 (300 realistic fakes total)
- **Total sky area:** 0.0508 deg² · **Total positive-control area:** 0.3048 deg²
- **Positive-sign controls:** anti-parallax max = `6.9548` · time-shuffle max = `7.9196` · pooled max = `7.9196`
- **Total search runtime:** 171.6 s

## Pooled Operating Points (Matched FAR)

| Operating point | Threshold | Ctrl FAR (FP/deg²) | Ctrl FP | Clean peaks | m50 | Overall recall | Track recall | Eligible (≥5n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_ctrl` | 7.920 | 0.0 | 0 | 0 | 24.55 | 177/300 (59.0%) | 177/300 (59.0%) | 177/282 (62.8%) |
| `far_5` | 7.697 | 3.3 | 1 | 0 | 24.59 | 180/300 (60.0%) | 180/300 (60.0%) | 180/282 (63.8%) |
| `far_10` | 7.582 | 9.8 | 3 | 1 | 24.62 | 182/300 (60.7%) | 182/300 (60.7%) | 182/282 (64.5%) |
| `far_30` | 7.103 | 29.5 | 9 | 3 | 24.75 | 191/300 (63.7%) | 191/300 (63.7%) | 191/282 (67.7%) |
| `legacy_neg` | per-field | 32.8 | 10 | 3 | 24.77 | 192/300 (64.0%) | 192/300 (64.0%) | 192/282 (68.1%) |

## Pooled Breakdown at `zero_ctrl` (0 FP on all positive controls)

### By Magnitude

| mag_r | Recall | 95% CI |
|---|---:|---:|
| 22.5-23.0 | 36/41 (87.8%) | 73.8–95.9% |
| 23.0-23.5 | 34/40 (85.0%) | 70.2–94.3% |
| 23.5-24.0 | 44/53 (83.0%) | 70.2–91.9% |
| 24.0-24.5 | 36/42 (85.7%) | 71.5–94.6% |
| 24.5-25.0 | 23/44 (52.3%) | 36.7–67.5% |
| 25.0-25.5 | 4/42 (9.5%) | 2.7–22.6% |
| 25.5-26.0 | 0/38 (0.0%) | 0.0–9.2% |

### By Distance (AU), Color, and Rotation

| Slice | Recall | m50 |
|---|---:|---:|
| 250-400 AU | 35/68 (51.5%) | 24.37 |
| 400-800 AU | 51/91 (56.0%) | 24.45 |
| 800-2000 AU | 91/141 (64.5%) | 24.70 |
| neutral (r-i<0.4) | 70/116 (60.3%) | — |
| red (r-i>=0.4) | 107/184 (58.1%) | — |
| steady (amp<0.2) | 72/124 (58.1%) | — |
| variable (amp>=0.2) | 105/176 (59.7%) | — |

## Per-Field Summary

| Field | Legacy `-psi` max | Anti-parallax max | Shuffle max | `zero_ctrl` m50 | `zero_ctrl` recall | Clean peaks | PSF fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1` | 6.5214 | 6.9548 | 7.9196 | 24.36 | 53.3% | 0 | 0 |
| `c2` | 7.0272 | 6.883 | 7.6975 | 24.74 | 65.3% | 0 | 0 |

## Bright Eligible Misses (`mag_r < 24.0`, ≥5 nights on CCD, missed at `zero_ctrl`)

- **Missed:** 12/126
- **DQ-masked (<5 unmasked nights):** 2
- **Red (`r-i >= 0.4`):** 7 · **Variable (`amp >= 0.2`):** 8 · **Distant (`800–2000 AU`):** 5
