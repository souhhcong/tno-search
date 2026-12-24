# AKARI J0250 and J0301 with at least 10 exposures per orbit

Written 23 December 2026, after 10 control searches of J0250 and before any real search of either source. Everything not named here is as in [the first plan](precovery-akari-single-plan.md), which was stopped at its controls.

**Why.** In 2 of the 10 controls, one patch of leftover star light made 57 and 78 separate peaks near 7.8 sigma. The orbits left the images on every night but one, whose four consecutive exposures all held the patch. No exponential tail fitted, and the cutoff moved between 8.6 and 9.6 with the start of the fit. The first plan already refused leads with fewer than 10 exposures, but only after the cutoff.

**What changes**

1. An orbit counts only if at least 10 exposures see it, in the controls, the artificial objects and the real search alike. Orbits with fewer count against the depth.
2. The tail is fitted from 6.8, 7.0 and 7.2, and the highest of the three cutoffs is used.
3. New random numbers for the controls and artificial objects. The 10 old controls do not count.
4. Four J0301 exposures are left out in all: the one that timed out and three with too few stars to calibrate.

As before: 10 controls and 600 artificial objects per source, 0.01 false alarms expected per source, one real search per source, and rule 3 for any peak above the cutoff.
