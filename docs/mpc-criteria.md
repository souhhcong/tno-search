# MPC acceptance criteria

What the Minor Planet Center rejects automatically when someone sends it a link ("identification"). Source: its [criteria page](https://docs.minorplanetcenter.net/mpc-ops-docs/identifications/acceptance-criteria/), read on 25 December 2026. Read it again before sending anything.

[`mpc_criteria.py`](../scripts/common/mpc_criteria.py) checks the exact file that would be sent. It sends nothing. Missing evidence fails.

```sh
.venv/bin/python -B scripts/common/mpc_criteria.py SUBMISSION.json EVIDENCE.json
```

A link joins tracklets from the MPC's unlinked file (ITF), designated objects (DES), or both. For new positions from archives, the MPC [names the same criteria](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-archival-observations-are-validated/) as its present rules for linking tracklets, so the [detection standard](detection-standard.md) applies them too.

**Having an orbit** does not waive the night counts: the MPC checks those before it fits anything. But it shows which nights belong to the object, so nights without an empty-place image or with one position count too. The page sets no S/N limit and asks for no empty-place image.

## The criteria

A **tracklet** is one observatory's positions on one night. An **apparition** ends at a gap of more than 237 days.

| Link | Every one of these must hold |
|---|---|
| Any | The [format](https://docs.minorplanetcenter.net/mpc-ops-docs/identifications/submission-format/) is right; the orbit fit converged |
| Tracklets only | At least 3 nights and an arc of at least 3 days |
| | Exactly 3 nights: an arc of at most 15 days |
| | The arc does not both start and end with a single position |
| | Two apparitions: 3 nights in one and 2 in the other, and neither is a single tracklet |
| | Three or four apparitions: 3 nights in one |
| | Five or more: 3 nights in one, or 2 nights in each of two |
| | Short arc (3 nights under 15 days, or more nights under 10 days): RMS up to 0.25″, or a good orbit |
| One designation and tracklets | A one-apparition object that is not near-Earth gets its second apparition only from 2 nights or more |
| Two or more designations | No two of them are distant (perihelion beyond 5.5 au) with one opposition each |

A **good orbit** has eccentricity below 0.5 and 1σ errors below 0.05 au in semimajor axis, 0.05 au in perihelion distance, 0.5° in inclination and 0.05 in eccentricity.

For distant objects the last two rows matter most: two one-opposition objects cannot be joined directly, and one new night is not enough to extend one.

## Where the page leaves room

- **Distinct nights** hold positions more than 0.75 days apart, as on the MPC's [recovery page](https://minorplanetcenter.net/iau/recovery/recovery.html). That page also accepts 0.5 days with three observatories; the program does not.
- **Extending with one night:** the criteria page says "one single tracklet over one night"; the recovery page asks for two nights in the second apparition. The program asks for two nights. Single nights in two more apparitions pass, as on the recovery page.
- **Good orbit** is defined for three nights only. The program uses the same limits for more nights.
- **Several designations with tracklets** get the designation and convergence checks only.
- **NEOCP objects** are exempt from the tracklet criteria and have none of their own, so the program fails them and leaves them to a person.

Passing means no automatic rejection, not that the link is right. An object we found must also be [ready to report](detection-standard.md), and sending anything needs the user's yes.

## Evidence file

One entry per link name in the submission:

```json
{
  "link_0": {
    "tracklet_times": [["2016-03-07T03:00:00", "2016-03-07T04:00:00"]],
    "designations": {"K15A53T": {"oppositions": 1, "perihelion_au": 40.0, "near_earth": false,
                                 "first": "2015-01-10T03:00:00", "last": "2015-02-10T03:00:00"}},
    "fit": {"converged": true, "rms_arcsec": 0.12, "eccentricity": 0.1,
            "sigma": {"semimajor_axis": 0.01, "perihelion_distance": 0.01, "inclination": 0.1, "eccentricity": 0.01}}
  }
}
```

`tracklet_times` lists the UTC times of every position, in the order of the submission's `trksubs`. `first` and `last` are the ends of the designated object's published arc. Submissions hold a name and email: keep both files local, under `data/`.
