# How to write a SkyDex post

For every page we post or update on [SkyDex](https://skydex.org). It adds to SkyDex's own
[guide](https://github.com/macrogrants/skydex/blob/main/report-astro-discovery.md), which sets the file format and lengths.

**The test:** an astronomer who reads only the title, the subtitle and the claim knows what the object is, what its orbit is,
what we did, and how sure it is, without opening the MPC or JPL pages.

## Always state

| What | How |
|---|---|
| Dynamical class | cold classical, hot classical, outer classical, resonant (give the resonance, such as 4:1), scattering, detached, or undecided (name the options) |
| Orbit | Barycentric a, e, i, perihelion q and aphelion Q, with the formal 1σ error in a, and in the others when it reaches the last digit shown |
| Distance | Heliocentric distance with its month and year, never "now" |
| Two different times | "observation arc" for how long it was observed, "orbital period" for one revolution. Never a bare "24-year" |
| Brightness | Apparent magnitude with its band, and H with its band, from the orbit in the post. Say if H has no phase correction. Never take H from an older, shorter arc |
| Size | A rounded diameter range, with the albedos and the colour assumed. It is an estimate, not a measurement |
| Evidence | Positions, nights and telescopes, and the RMS residual per axis. Count positions that others measured, and say if any image was not inspected |
| Status | "candidate" until someone independent confirms it. For a known object the new positions are the candidates, not the object. Say what is new, and who found what |

For a known object, also say what was known before: discovery, old arc, old orbit.

## Class needs a check

a, e and i alone do not show a resonance. Integrate test orbits for 10 Myr with the giant planets
(classes of Gladman et al. 2008), using the scripts in `data/skydex_rewrite/dynamics` (local only).

- Near a resonance, or with a short arc, draw the test orbits from the full covariance of the fit. Elsewhere it is enough to vary a. Say which was done.
- Two controls: the starting a matches the fitted orbit to well within its error, and Pluto stays in 3:2.
- Classical objects beyond the 2:1 resonance are "outer". The others are "cold" below 5° inclination to the ecliptic and "hot" above it. This split is a
  common convention, so state it in `notes.md`. If the test orbits cross 5°, say so.
- Look at the resonance angle over time. Slow circulation can pass a simple test.
- "Resonant" needs every test orbit to stay in the resonance. If only some do, write "near the 5:3 resonance" or "undecided", and give the counts.

## Same words every time

Readers follow objects by searching, so one thing has one name.

| Field or topic | Use |
|---|---|
| `name` | Designation, then the class or result in brackets: `SHCG001 (4:1 resonant TNO candidate)` |
| `kind` | `trans-neptunian-object`. "Candidate" goes in `status`, not here |
| `claim_type` | `new discovery`, `link`, `precovery` or `recovery` |
| `uat` | `Trans-Neptunian objects`, then the class: `Classical Kuiper belt objects`, `Resonant Kuiper belt objects`, `Scattered disk objects` or `Detached objects` (none if undecided), then `Orbit determination` |
| Kuiper belt object (KBO) | Classical objects only. All others, and mixed groups: trans-Neptunian object (TNO) |
| Two bodies in orbit around each other | "binary", also in the title, with the UAT term `Binary small Solar System bodies`. Not "moon", "satellite" or "companion". Until the pair is shown to be bound: "candidate binary" |
| `summary_rows`, and `evidence` in a follow-up | In this order, one row each: Class, Orbit, Perihelion and aphelion, Orbital period, Observation arc, Brightness and size |

## Style

- Use the astronomer's term, and explain it in the plain-language summary. Do not replace it with a vague phrase such as "faint icy world" or "tilted path".
- Lead with the result. Each sentence carries a fact or a limit. The claim is at most two sentences. Keep the title and subtitle short: orbit numbers belong in the claim and the rows.
- Control counts, calibration and left-out data go in `findings/code/<id>/notes.md`, listed under `reproduce.files`.
- **Shorter must not mean surer.** Whatever weakens the claim stays in the Discussion with its number: a failed test and its rate, a test that was not
  blind, an unexplained brightness, a test orbit that behaves differently.

## Before publishing

Compare every number in the text with the attached files, by script where possible: counts, magnitudes, arc, RMS. Look at the largest residual in
each table: an RA difference must be wrapped at 360°.
