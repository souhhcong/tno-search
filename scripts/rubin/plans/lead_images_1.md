# The 41 AU lead on new DECam nights: rule, frozen 23 December 2026

Written before the lead's own positions were measured on these images. The design used shifted sky and fakes only.

- **Script:** [`lead_images.py`](../lead_images.py), SHA-256 `6b22116127c14e6af412764d5eacb347c1227747acd33809a9a04021923bafef`.
- **Data:** 48 public exposures on 18 nights, 24 December 2025 to 10 March 2026, none used before. Eleven have no usable
  images of the same sky on other nights and are left out, which leaves 37 on 15 nights. The 28 exposures of the first
  check serve only for subtraction.
- **Orbit:** fitted to the Rubin detections alone. Nothing from the first DECam check enters.
- **Score:** the best of 1,501 orbits drawn from the fit. No exposure adds more than 3σ.
- **Comparison:** 2,000 searches shifted by 8–60″, with a new random seed (20261223).

**Confirmed** if at most 1 of the 2,000 shifted searches scores as high, and the best orbit without its strongest night
is still in the top 1%.

**Not confirmed** otherwise. The share of fakes that pass then says how surely a body of that brightness is ruled out.
In the design run it was 95% at r 24.1, 94% at 24.4 and 84% at 24.7.

One run. The rule is not changed afterwards.
