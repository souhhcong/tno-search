# Pooled Multi-Field Benchmark Report: v10_baseline

- **Fields:** s1, c2 (300 realistic fakes total)
- **Total sky area:** 0.0508 deg² · **Total positive-control area:** 0.3048 deg²
- **Positive-sign controls:** anti-parallax max = `6.8095` · time-shuffle max = `7.6975` · pooled max = `7.6975`
- **Total search runtime:** 173.8 s

## Pooled Operating Points (Matched FAR)

| Operating point | Threshold | Ctrl FAR (FP/deg²) | Ctrl FP | Clean peaks | m50 | Overall recall | Track recall | Eligible (≥5n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_ctrl` | 7.697 | 0.0 | 0 | 0 | 24.49 | 173/300 (57.7%) | 173/300 (57.7%) | 173/282 (61.4%) |
| `far_5` | 7.481 | 3.3 | 1 | 0 | 24.53 | 176/300 (58.7%) | 176/300 (58.7%) | 176/282 (62.4%) |
| `far_10` | 7.317 | 9.8 | 3 | 0 | 24.55 | 177/300 (59.0%) | 177/300 (59.0%) | 177/282 (62.8%) |
| `far_30` | 6.877 | 29.5 | 9 | 3 | 24.70 | 188/300 (62.7%) | 188/300 (62.7%) | 188/282 (66.7%) |
| `legacy_neg` | per-field | 16.4 | 5 | 0 | 24.55 | 177/300 (59.0%) | 177/300 (59.0%) | 177/282 (62.8%) |

## Pooled Breakdown at `zero_ctrl` (0 FP on all positive controls)

### By Magnitude

| mag_r | Recall | 95% CI |
|---|---:|---:|
| 22.5-23.0 | 37/41 (90.2%) | 76.9–97.3% |
| 23.0-23.5 | 34/40 (85.0%) | 70.2–94.3% |
| 23.5-24.0 | 44/53 (83.0%) | 70.2–91.9% |
| 24.0-24.5 | 35/42 (83.3%) | 68.6–93.0% |
| 24.5-25.0 | 20/44 (45.5%) | 30.4–61.2% |
| 25.0-25.5 | 3/42 (7.1%) | 1.5–19.5% |
| 25.5-26.0 | 0/38 (0.0%) | 0.0–9.2% |

### By Distance (AU), Color, and Rotation

| Slice | Recall | m50 |
|---|---:|---:|
| 250-400 AU | 36/68 (52.9%) | 24.42 |
| 400-800 AU | 50/91 (54.9%) | 24.41 |
| 800-2000 AU | 87/141 (61.7%) | 24.57 |
| neutral (r-i<0.4) | 68/116 (58.6%) | — |
| red (r-i>=0.4) | 105/184 (57.1%) | — |
| steady (amp<0.2) | 68/124 (54.8%) | — |
| variable (amp>=0.2) | 105/176 (59.7%) | — |

## Per-Field Summary

| Field | Legacy `-psi` max | Anti-parallax max | Shuffle max | `zero_ctrl` m50 | `zero_ctrl` recall | Clean peaks | PSF fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1` | 6.4903 | 6.8095 | 7.4806 | 24.39 | 54.0% | 0 | 0 |
| `c2` | 6.673 | 6.7066 | 7.6975 | 24.66 | 63.3% | 0 | 0 |

## Bright Eligible Misses (`mag_r < 24.0`, ≥5 nights on CCD, missed at `zero_ctrl`)

- **Missed:** 11/126
- **DQ-masked (<5 unmasked nights):** 2
- **Red (`r-i >= 0.4`):** 7 · **Variable (`amp >= 0.2`):** 7 · **Distant (`800–2000 AU`):** 4
