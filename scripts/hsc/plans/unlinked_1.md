# Rules for linking Subaru's unlinked detections, version 1

Written 24 December 2026 before any link was made, apart from two objects of the [pilot](deep23_pilot.md) whose reports of
October and November 2019 were found in the same file by hand. Code: [`unlinked_search.py`](../unlinked_search.py).

## Data

The MPC's file of unlinked detections of 23 December 2026 (`data/rubin/mpc/itf.txt.gz`), telescopes T09 and 568 on Maunakea.
Used: groups under one name and night with two detections or more, 12 minutes apart or more, slower than 6.5″ an hour.

## What counts as a link

- Three nights or more within one season (150 days) on one bound orbit at 25–2,000 AU. Both halves of each night count.
- Chance of the misfit above 0.001 with an error of 0.15″ per half night. Brightness must be possible for one object.
- Each group is used once. The link with the most nights wins.

## Pass marks, fixed now

| Check | Pass |
|---|---|
| Artificial objects placed on three nights or more, at the times of real groups nearby | at least 80% found at each distance from 30 to 400 AU |
| The same sky with each night slid 10′ to 30′ apart, ten times | the number of real links is at least five times the mean number of slid ones, for the same number of nights |

A number of nights that fails the second mark gives no leads.

## Leads

- Compared with the MPC catalogue, which also shows known objects whose reports were never attached, and with Skydex.
- An object is called confirmed only with a night that was not used to find it, or with images.
- Settings may change until the first real run, on artificial objects and slid skies only. After that a change needs a new plan.
- Nothing is sent to anyone.
