# Rules for joining the DEEP2-3 pilot with unlinked reports of other nights, version 1

Written 24 December 2026 before the joined links were made. The [pilot](deep23_pilot.md) and the
[unlinked detections](unlinked_1.md) were each searched before. Two pilot objects are known to continue into October and
November; they are the positive control and do not count as new. Code: [`joined_search.py`](../joined_search.py).

- Data: the pilot's sightings of five nights, and the MPC's unlinked Subaru groups in the field from 1 September 2019 to
  31 January 2020, except on the pilot's own nights.
- A link has at least one group and at least one full pilot night. It has three full nights or more, or two full and two
  single ones. Orbit, misfit and brightness rules are the pilot's, with an error of 0.12″.
- Chance level: ten skies in which the groups' nights are slid 10′ to 30′ against the pilot's.
- Leads: only kinds of link (full and single nights) that chance gives less than one tenth as often.
- Each lead is refitted with the planets' pull (`extend_arc.Orbit`) through every single detection.
