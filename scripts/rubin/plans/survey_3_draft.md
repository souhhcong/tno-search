# Survey_3 approved Fink exports

The [frozen protocol](survey_3.md) and [machine-readable plan](survey_3.json) supersede the method draft.
The user approved the four monthly Fink exports on 18 December 2026. Reuse this approval within the dates, fields and cumulative budget below. No production authorization is implied.

## Approved scope

- **What:** the same 27 catalogue fields as the whole-survey export (`docs/fink-wide-a.yml`), all sky, no cuts.
- **Nights:** 18 December 2026 to 31 March 2027, taken as monthly jobs once each month's nights exist (the first in
  mid-January). Four nights in 20 days need about three weeks of data on a field, so validation can't start before
  mid-to-late January.
- **Size:** since 1 November Rubin has sent about 31,000 alerts a day (23 nights, 1.44 M alerts). At the measured 156 bytes
  per row, 3.5 months is about 3.3 M alerts and 0.5 GB. **Cap of 1,000,000,000 stored bytes across all monthly jobs**.
  [The monthly receiver](../fink_month.py) checks each encoded batch before writing, preserves 20 GiB free and
  resumes from local partition offsets. This measures export files, excluding Kafka traffic and protocol overhead.
  A strict network-byte budget would need a separate transfer limit before downloading.
- **Where:** `data/rubin/fink_transfer/new_{2026-12,2027-01,...}/`, checked like the wide export (unique ids, rows per
  night against Fink statistics, dates in range).
- **Who:** use the existing local Fink credentials for these jobs. Keep credentials private.

## Monthly portal configurations

- [2026-12](../../../docs/fink-new-2026-12.yml)
- [2027-01](../../../docs/fink-new-2027-01.yml)
- [2027-02](../../../docs/fink-new-2027-02.yml)
- [2027-03](../../../docs/fink-new-2027-03.yml)
