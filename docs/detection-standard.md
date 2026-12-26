# Detection standard

What counts as a detection of a moving object, for every telescope. [`detection_standard.py`](../scripts/common/detection_standard.py) applies it: the same evidence always gives the same grade, and missing evidence fails. Set 25 December 2026. Changed twice the same day, see [below](#changes-on-25-december-2026).

```sh
.venv/bin/python -B scripts/common/detection_standard.py EVIDENCE.json
```

## The levels

| Level | Orbit | What it needs |
|---|---|---|
| **Lead** | No | It passed a search. Nothing more is claimed. |
| **Detection** | No | One night that proves itself |
| **Ready to report** | Yes | A detection, and an orbit that finds other nights again |

A position comes from one image or one stack. Two stacks count as two positions only if they share no image.

## Without an orbit: the night must prove itself

Nothing says where the object should be, so one night needs two positions from the same observatory, each with S/N ≥ 5 and each at a place that is empty at another time.

"Empty" means: in an image where the object has moved at least 3″ away, and which is deep enough to show it at S/N ≥ 5, the place reads below S/N 3 either way.

## With an orbit: the orbit must predict

The orbit says where to look, so a night counts with one position that reaches the [S/N mark](#the-sn-mark-on-an-orbit) of its observatory, and needs no empty-place image. What has to be shown instead is that the orbit is right:

1. **Fit:** one orbit fits every position, chi2 chance above 1%.
2. **Hidden seasons:** the season is hidden, predicted from the others and searched for again, with rules fixed before the test:
   - at least two nights measured, joint S/N ≥ 5, at 0.4–2.5 times the expected flux;
   - fewer than 1% of at least 1,000 random places do as well;
   - the nights agree in brightness, chi2 chance above 1%, allowing 20% real change. Without this, a bright source on one night pairs with noise on another;
   - it is tested once. Two tests of one season do not count.
3. **Which seasons count:** those that pass, and the one the orbit starts from. That one was never hidden and has a detection night. At least two must count. The others are left out: they neither help nor block. Seasons are split by gaps of more than 237 days.
4. **Arc:** at least 730 days over the seasons that count.
5. **MPC:** the nights of these seasons pass the MPC's [criteria for tracklets](mpc-criteria.md).

Report only positions that reach their mark, from seasons that count, without single positions at the start of the arc.

## The S/N mark on an orbit

| Observatory | `data` | S/N needed ± std of real objects |
|---|---|---|
| DECam (`W84`) | `short`, up to 55 s | 3.5 ± 1.1 |
| | `survey`, up to 2 min | 3.5 ± 1.1 |
| | `deep`, longer | 4.0 ± 1.4 |
| Subaru HSC (`T09`) | `short`, up to 70 s | 4.0 ± 1.0 |
| | `survey`, longer | 4.5 ± 0.9 |
| | `coadd` | 6.5 |
| CFHT (`T14`) | `short`, up to 70 s | 4.0 ± 1.0 |
| | `survey`, longer | 5.0 ± 1.8 |
| | `Milky Way`, up to 5 min | 9.5 ± 2.1 |
| | `Milky Way deep`, longer | 11.5 ± 1.1 |
| VST (`X11`) | `image` | 4.5 ± 1.3 to 1.9 |
| Hubble (`250`) | `infrared` | 8.0 ± 1.8 |
| | `optical` | never counts, because of cosmic rays |
| Rubin (`X05`) | `alert` | 5.0 ± 0.8, Rubin's own limit |
| Any other | | 5.0, not measured yet |

At most 1 in 100 empty places reach the mark, [measured](snr-intervals.md) on real objects and empty places. Strong noise can be up to ten times as common in one image as in the next, so for a position that matters, run the random-place test on that very image. A stack takes the mark of its images.

These marks are only for a place the orbit predicts, because a blind search tries many places.

## Not graded by the program

- Is it a known object? See the crossmatch rule in [AGENTS.md](../AGENTS.md).
- Were the rules really fixed first? The evidence only states it. Keep the plan file and its checksum.
- Planted objects: they show whether a miss means anything. They do not turn a miss into a pass.
- An image that should show the object and does not. Say so in the report.
- Nights with a single position count with an orbit, but the MPC generally returns batches that hold them. Point them out in the report, and ask the MPC first if a season has nothing else.
- The MPC plans to check that every reported position is empty at another time. Give that image where there is one.
- Links between tracklets or designations already at the MPC: check the file to be sent with [`mpc_criteria.py`](mpc-criteria.md).
- Sending anything needs the user's yes, and the MPC must have [verified the submitter](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-to-submit-archival-observations/).

## Against the MPC's rules

Read on 25 December 2026.

| | MPC | Here |
|---|---|---|
| Positions per night | [At least two](https://docs.minorplanetcenter.net/mpc-ops-docs/astrometry/discoveries-and-credit/), [three if possible](https://docs.minorplanetcenter.net/mpc-ops-docs/astrometry/reporting-observations/); batches with single positions are generally returned | Two without an orbit, one with |
| S/N | [Enough to withstand independent review](https://docs.minorplanetcenter.net/mpc-ops-docs/astrometry/getting-started/), no number | On an orbit, the measured mark of the observatory; without one 5, our choice |
| Moving | [Planned, for every position](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-archival-observations-are-validated/): the source is absent at another time | Without an orbit the same, with numbers; with one, hidden seasons |
| Seasons | [Three nights in one, two in the other](mpc-criteria.md); less for three or more seasons | The same |
| Arc | [At least 3 days](mpc-criteria.md), and at most 15 with only three nights | 730 days, our choice |
| Chance matches | Must be unlikely, no number | Hidden seasons |

The MPC's page on validation is a plan and may change. Read it again before a report.

## Changes on 25 December 2026

**Separate criteria with and without an orbit.** At first every night needed the proof of a night without an orbit, also when an orbit predicted it. That was stricter than the MPC and asked for the wrong thing. The user asked for separate criteria. The change was made after the grades of three objects were known, and it moved H370003 from detection to ready to report. H339081 and H358212 stayed ready. The limits themselves did not change.

**An S/N mark for each observatory.** On an orbit, S/N 5 applied everywhere, although it is worth different amounts. The user asked for a standard per observatory from real objects, and approved it after seeing that no grade changed. H370003 went from five nights to eight, with DECam positions down to S/N 3.6 and a Subaru one at 4.6. H358212 lost its Hubble optical positions and gained fainter DECam ones; it keeps eight nights.

## Evidence file

```json
{
  "object": "name",
  "positions": [
    {"time": "2020-01-15T07:20:00", "obscode": "T09", "data": "survey", "snr": 9.5, "images": ["HSC 123456"],
     "elsewhere": {"snr": -0.8, "expected_snr": 10.4, "moved_arcsec": 40.0}}
  ],
  "fit": {"chi2": 20.0, "degrees_of_freedom": 24},
  "hidden_seasons": [
    {"night": "2022-02-01", "rules_fixed_first": true, "random_places": 1000, "random_as_strong": 3,
     "night_fluxes": [{"flux": 1.1, "error": 0.15}, {"flux": 0.9, "error": 0.12}]}
  ]
}
```

`time` is the UTC middle of the exposure. `data` is the kind of image from [the table](#the-sn-mark-on-an-orbit); a measured position from those observatories must have it. `snr` or `elsewhere` is `null` if not measured. `night` is any night of the hidden season. Fluxes are divided by the expected flux, one per night, at the place the hidden search found. Keep evidence files local, under `data/`.
