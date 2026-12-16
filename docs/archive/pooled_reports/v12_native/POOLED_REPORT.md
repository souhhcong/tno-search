# Pooled Multi-Field Benchmark Report: v10_baseline

- **Fields:** s1, c2 (300 realistic fakes total)
- **Total sky area:** 0.0504 deg² · **Total positive-control area:** 0.3023 deg²
- **Positive-sign controls:** anti-parallax max = `7.6737` · time-shuffle max = `7.9209` · pooled max = `7.9209`
- **Total search runtime:** 205.2 s

## Pooled Operating Points (Matched FAR)

| Operating point | Threshold | Ctrl FAR (FP/deg²) | Ctrl FP | Clean peaks | m50 | Overall recall | Track recall | Eligible (≥5n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_ctrl` | 7.921 | 0.0 | 0 | 0 | 24.55 | 178/300 (59.3%) | 178/300 (59.3%) | 178/282 (63.1%) |
| `far_5` | 7.674 | 3.3 | 1 | 0 | 24.65 | 186/300 (62.0%) | 186/300 (62.0%) | 186/282 (66.0%) |
| `far_10` | 7.520 | 9.9 | 3 | 0 | 24.69 | 189/300 (63.0%) | 189/300 (63.0%) | 189/282 (67.0%) |
| `far_30` | 7.259 | 29.8 | 9 | 1 | 24.73 | 192/300 (64.0%) | 192/300 (64.0%) | 192/282 (68.1%) |
| `legacy_neg` | per-field | 16.5 | 5 | 0 | 24.71 | 190/300 (63.3%) | 190/300 (63.3%) | 190/282 (67.4%) |

## Pooled Breakdown at `zero_ctrl` (0 FP on all positive controls)

### By Magnitude

| mag_r | Recall | 95% CI |
|---|---:|---:|
| 22.5-23.0 | 38/41 (92.7%) | 80.1–98.5% |
| 23.0-23.5 | 33/40 (82.5%) | 67.2–92.7% |
| 23.5-24.0 | 46/53 (86.8%) | 74.7–94.5% |
| 24.0-24.5 | 34/42 (81.0%) | 65.9–91.4% |
| 24.5-25.0 | 24/44 (54.5%) | 38.9–69.6% |
| 25.0-25.5 | 3/42 (7.1%) | 1.5–19.5% |
| 25.5-26.0 | 0/38 (0.0%) | 0.0–9.2% |

### By Distance (AU), Color, and Rotation

| Slice | Recall | m50 |
|---|---:|---:|
| 250-400 AU | 34/68 (50.0%) | 24.30 |
| 400-800 AU | 54/91 (59.3%) | 24.57 |
| 800-2000 AU | 90/141 (63.8%) | 24.65 |
| neutral (r-i<0.4) | 71/116 (61.2%) | — |
| red (r-i>=0.4) | 107/184 (58.1%) | — |
| steady (amp<0.2) | 72/124 (58.1%) | — |
| variable (amp>=0.2) | 106/176 (60.2%) | — |

## Per-Field Summary

| Field | Legacy `-psi` max | Anti-parallax max | Shuffle max | `zero_ctrl` m50 | `zero_ctrl` recall | Clean peaks | PSF fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1` | 7.4894 | 7.6737 | 7.6666 | 24.54 | 58.0% | 0 | 0 |
| `c2` | 7.1762 | 7.0214 | 7.9209 | 24.67 | 64.0% | 0 | 0 |

## Bright Eligible Misses (`mag_r < 24.0`, ≥5 nights on CCD, missed at `zero_ctrl`)

- **Missed:** 9/126
- **DQ-masked (<5 unmasked nights):** 2
- **Red (`r-i >= 0.4`):** 6 · **Variable (`amp >= 0.2`):** 5 · **Distant (`800–2000 AU`):** 3
