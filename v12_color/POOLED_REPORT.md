# Pooled Multi-Field Benchmark Report: v10_baseline

- **Fields:** s1, c2 (300 realistic fakes total)
- **Total sky area:** 0.0504 deg² · **Total positive-control area:** 0.3023 deg²
- **Positive-sign controls:** anti-parallax max = `7.8808` · time-shuffle max = `8.4732` · pooled max = `8.4732`
- **Total search runtime:** 878.0 s

## Pooled Operating Points (Matched FAR)

| Operating point | Threshold | Ctrl FAR (FP/deg²) | Ctrl FP | Clean peaks | m50 | Overall recall | Track recall | Eligible (≥5n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_ctrl` | 8.473 | 0.0 | 0 | 0 | 24.63 | 183/300 (61.0%) | 182/300 (60.7%) | 183/282 (64.9%) |
| `far_5` | 8.298 | 3.3 | 1 | 0 | 24.73 | 190/300 (63.3%) | 189/300 (63.0%) | 190/282 (67.4%) |
| `far_10` | 8.113 | 9.9 | 3 | 0 | 24.78 | 193/300 (64.3%) | 192/300 (64.0%) | 193/282 (68.4%) |
| `far_30` | 7.767 | 29.8 | 9 | 1 | 24.84 | 199/300 (66.3%) | 198/300 (66.0%) | 199/282 (70.6%) |
| `legacy_neg` | per-field | 59.5 | 18 | 1 | 24.88 | 201/300 (67.0%) | 200/300 (66.7%) | 201/282 (71.3%) |

## Pooled Breakdown at `zero_ctrl` (0 FP on all positive controls)

### By Magnitude

| mag_r | Recall | 95% CI |
|---|---:|---:|
| 22.5-23.0 | 36/41 (87.8%) | 73.8–95.9% |
| 23.0-23.5 | 33/40 (82.5%) | 67.2–92.7% |
| 23.5-24.0 | 46/53 (86.8%) | 74.7–94.5% |
| 24.0-24.5 | 35/42 (83.3%) | 68.6–93.0% |
| 24.5-25.0 | 28/44 (63.6%) | 47.8–77.6% |
| 25.0-25.5 | 5/42 (11.9%) | 4.0–25.6% |
| 25.5-26.0 | 0/38 (0.0%) | 0.0–9.2% |

### By Distance (AU), Color, and Rotation

| Slice | Recall | m50 |
|---|---:|---:|
| 250-400 AU | 32/68 (47.1%) | 24.18 |
| 400-800 AU | 56/91 (61.5%) | 24.67 |
| 800-2000 AU | 95/141 (67.4%) | 24.80 |
| neutral (r-i<0.4) | 73/116 (62.9%) | — |
| red (r-i>=0.4) | 110/184 (59.8%) | — |
| steady (amp<0.2) | 74/124 (59.7%) | — |
| variable (amp>=0.2) | 109/176 (61.9%) | — |

## Per-Field Summary

| Field | Legacy `-psi` max | Anti-parallax max | Shuffle max | `zero_ctrl` m50 | `zero_ctrl` recall | Clean peaks | PSF fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1` | 7.6815 | 7.8808 | 8.4732 | 24.47 | 56.0% | 0 | 0 |
| `c2` | 7.5243 | 7.5628 | 8.298 | 24.89 | 68.7% | 0 | 0 |

## Bright Eligible Misses (`mag_r < 24.0`, ≥5 nights on CCD, missed at `zero_ctrl`)

- **Missed:** 11/126
- **DQ-masked (<5 unmasked nights):** 2
- **Red (`r-i >= 0.4`):** 7 · **Variable (`amp >= 0.2`):** 6 · **Distant (`800–2000 AU`):** 4
