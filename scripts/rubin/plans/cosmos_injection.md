# Completeness of the COSMOS lead screen — injection protocol (frozen 18 December 2026)

Frozen before any fake was scored. Exploratory measurement on retired development sky and the 48 COSMOS CCDs
already on disk (`data/rubin/cosmos_decam/`). No downloads. Code: [`cosmos_inject.py`](../cosmos_inject.py).

## Question

The final COSMOS screen (`cosmos_recenter` → `cosmos_score.analyze(lead, dense=True, prefix='aligned_')`) passed no
path for any of the four leads. How often would it have passed a real object on a bound orbit from the same fit, at
the lead's brightness?

## Fakes

- Per lead, **600 fakes**: bound orbits from the lead's own `rubin_backsearch.fit` (the fit the search used),
  `sample_directions` with seed `SeedSequence([20261219, lead])`. These include gravity and light time, like the
  searched draws, but are independent draws, so they fall between searched paths as a real object would.
- Magnitude in the searched band, uniform in [m − 1, m + 1] from the same seed, with m from the lead's Rubin
  detections in that band: 315 AU g 24.25, 245 AU g 24.64, 231 AU i 22.82, 185 AU i 22.32. Same band, so no colour
  term. Constant brightness (no rotation or phase variation).
- **Empirical star shapes**: per CCD, isolated unsaturated stars (peak S/N 50–1000, no other peak ≥ 5σ within 15 px,
  all pixels good in a 31×31 cutout), annulus-subtracted, centred and normalised. Each fake on each exposure uses a
  seeded random star from that CCD, shifted to its subpixel position. Flux from the image's MAGZERO.
- Position: the fake's sky position at the exposure midpoint, mapped through the image WCS plus the same
  registration shift (dx_px, dy_px) the aligned search used, so it lands where the search would look for that sky
  position.

## Measurement

The screen is linear in the image until scoring. Each fake's contribution is the same mask, narrow-minus-broad
Gaussian filter and normalisation as `cosmos_measure.sample`, applied to the masked stamp in a 121×121 cutout, and
added to the saved aligned flux banks at every dense path within 50 px (the stamp corners plus the broad filter; 30 px failed the check below), in every exposure and coordinate set (so
both the fake's own nights and the other nights' references change). The displaced controls and all standardisation
constants stay as measured without fakes. Fakes are scored one at a time.

Check before the run: the unchanged code must reproduce the saved aligned dense scores exactly, and for two fakes
per lead the linear prediction must agree with a full re-filtered image within 1% of the fake's flux at every
affected path.

## Reported (no pass/fail threshold; this is a measurement)

- **Completeness**: fraction of fakes for which at least one dense path passes the screen (combined score ≥ 5 and
  ≥ 3 nights with z ≥ 2), for the `difference` screen (the one reported) and `raw`.
- Completeness in 0.25 mag bins, and in m ± 0.25 for each lead.
- Fakes with fewer than three usable nights (masks, gaps, CCD edges) stay in the denominator; also reported separately.
- What the non-detection then implies: the chance a real object at the lead's brightness would have been missed.
