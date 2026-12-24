# Rules of the DEEP2-3 pilot (Subaru source lists, 23 November to 2 December 2019)

Written 24 December 2026, before any link of real sources was made. Background: [plan](../../../docs/hsc-deep2-3-search-plan.md).
Code: [`deep_search.py`](../deep_search.py).

## Data

56 pictures on five nights (23, 28 and 29 November, 1 and 2 December 2019), 5,039 CCD source lists of HSC-SSP PDR3, sources of
S/N 5 or more. Nothing is locked or searched until all 56 are complete.

## What counts as a link

- Sources within 0.6″ of a source of another night are fixed and dropped.
- A full night has two sightings, 15 minutes apart or more. Any other night with a sighting is a single night.
- Three full nights, or two full and one single, on one bound orbit at 25–2,000 AU, with a chance of the misfit above 0.001.
- Each sighting is used once. The link with the most nights wins.

Settings changed on 24 December, before the lock, after looking only at artificial objects and slid skies of 55 pictures:
single nights count, 15 minutes instead of 25, and tighter joining within a night. Of 4,000 artificial objects (many of them
too faint or outside the pictures) this finds 1,464. False links per slid sky: about one of two full nights and a single,
none of four nights or more.

## Pass marks, fixed now

| Check | Pass |
|---|---|
| Artificial objects of r ≤ 24.5 with three full nights or more | at least 80% found at each distance from 35 to 400 AU. 1,000 AU is reported, not judged |
| Known objects with three full nights or more | at least 80% found. Fewer than five such objects: no verdict |
| Ten skies with the nights slid apart | fewer than one link of four nights or more, full or single, per sky, on average |

All three must pass. If one fails, the rest of the season is not downloaded for this method.

## Order

1. Settings may still change while only slid skies and artificial objects have been looked at. The pass marks may not.
2. `lock` fixes the code, these rules and the list of pictures by checksum. `real` refuses to run without it.
3. After the lock, slid skies and artificial objects are run again with new random numbers. Those runs are the ones judged.
4. `real`, then `report`. No setting changes after this.

## Leads

- A link of four nights or more that is no known object is a lead, not a discovery.
- Links of three nights are counted against the slid skies. They are leads only if the slid skies give fewer than one per sky.
- Each lead is compared with the MPC catalogue, the MPC's file of unlinked detections and Skydex, then looked at in the
  images. Downloading images needs a separate yes.
- Positions stay on this Mac.

## Limits known beforehand

- Real astrometric errors, blends with galaxies and flags are only imitated in the artificial objects. The known objects test them.
- Objects slower than about 0.6″ a day (roughly 1,000 AU and beyond) are dropped as fixed sources.
- The five nights span nine days, so distances beyond 100 AU will be rough.
