# Rules for linking Subaru's unlinked detections, version 2

Written 24 December 2026, after [version 1](unlinked_1.md) had been run. Two changes:

- First orbits through two nights start from 38 and from 130 AU. From 130 AU alone the solver sometimes settled on a wrong,
  far orbit and missed the third night. A bright object of the pilot was lost that way.
- An orbit counts if its sideways motion is below escape speed. Weeks of data hardly fix the motion along the line of sight.

Both came from the pilot, not from this file.

- Data, linking, pass marks and handling of leads are those of version 1. Slid skies and artificial objects are run again.
- Only links that version 1 did not have are new here. The data are not fresh, so such a link is a lead only if it passes
  the full refit (`extend_arc`), and it is confirmed only by a night that did not make it.
