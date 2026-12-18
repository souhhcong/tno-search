# Two-night linking with a softer template veto — protocol (frozen 18 December 2026)

Frozen before any soft-veto candidate, link or control was computed. **Exploratory and tuned on the test set**: the
rule was chosen after looking at why [two-night linking](known_link.md) lost 2014 WL509 and 2015 TP362 (bright
movers, z 9–16, vetoed by template peaks at z 3.0–3.8 within 1.3″). No downloads.

## The only change

In each night's candidate screen, a template peak within 1.3″ vetoes a candidate only if its z is at least
**max(3, 0.5 × the candidate's z)** (previously: z ≥ 3). A faint candidate (z < 6) is screened exactly as before; a
bright one survives a faint static source but not a static source of comparable brightness. The same-night repeat
test, region, orbits, draws, seeds, linking gates, controls and scoring are unchanged (`--veto soft`, outputs
`data/rubin/known_decam/link_soft/`). The default path of `known_link.py` is unchanged.

## Criteria

1. Lowest-χ² link correct on both nights for ≥ 80% of eligible objects (visible on two nights), as before.
2. Chance guard: control links per trial at most twice the hard-veto value (0.233 → ≤ 0.466).

The soft veto is preferred only if both hold. Also reported: nights where the true position was kept, false links
per object and per-object changes against the hard veto.

Expected from the diagnosis, stated before running: WL509 and TP362 can now keep the true position on both nights;
2021 LD56 cannot, because its in-radius S/N comes from a bright star's wing (nearest peak 30 px away, z 278,
template z 791), not from the object.

## Hashes at freeze

```
47cbb2626d2b6e426953700d4caf1195efa423a7d6b26a43fccbe7d875cb20f1  scripts/rubin/known_link.py
05ef88f01243752b60048a960c4a892a88847b6e67076976d90b7b06ccddfcc2  scripts/rubin/known_decam.py
d78e93a8c5bd409452ab1bcc1f10b38d3f5659d95990c5c0889768c811d88f8c  scripts/rubin/rubin_backsearch.py
```
