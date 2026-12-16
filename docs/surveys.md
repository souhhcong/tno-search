# Other surveys and archives

What other teams searched, and which public archives cover our fields. Moved here from `data.md` on 16 December 2026, unchanged.

## Huang et al. archive search, checked 14 December 2026

The local [release](https://huggingface.co/datasets/huangzs/decam-tno-candidates/tree/8a4843a7ce89b6bf69aca327899eda2b490d9e92) is in `data/decam-tno-candidates/` (7,174 tracked files, Git integrity checked). It has tables and evidence only. A shallow Git clone worked after per-file HF requests hit HTTP 429. Run `.venv/bin/python -B data/huang_distance_audit.py` locally to repeat the distance checks.

### How they moved the images

The [transfer log](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/download/fill/README.md) describes a NERSC mirror and 154.4 TB of gaps. They subtracted existing holdings from a manifest, split the remaining work among sites, and used [whole-file retrieval](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/download/fill/fetch.py) from NOIRLab via /api/retrieve/{md5}/ for calibrated science, weight and mask files. They checked sizes and hashes, with FITS data checks for stale hashes. Completed files survive restarts. The [pipeline](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/conveyor/PIPELINE.md) used Globus and rsync to relay files and a 200 GB Mac buffer. Their controller shared 5–10 streams per device, backed off on limits and increased slowly. One simultaneous reading was 105 MB/s at NERSC, 47 at Lonestar6 and 51 on the Mac. The reported 640 MB/s was between clusters. These are their measurements.

Our scripts/field_search.py already switches between streams and selected HDUs. scripts/cross_archive.py notes about 30 s staging for selected HDUs. Before changing policy, measure time to first byte, downloaded bytes, retries and total time per usable CCD on identical E1 tuning requests. Compare the current policy with one shared whole-exposure stream for dense requests. Keep sparse requests separate. No new image transfers or local throughput tests were made.

### What the search covered

The [small-field solver](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/rsi-loop/planet-search/rsi/REFERENCE_SOLVER.md) used night stacks and pixel scores. The [archive detector](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/nodes/detect/archive5/tacc/detect.py) extracted single-exposure peaks. The [gen067 linker](https://github.com/huangzesen/decam-rsi-pipeline/blob/main/programs/decam-big-tno/r2/gen067/finder.py#L5131-L5149) schedules 110–1,200 AU between the 38% and 42% deadlines of its pass budget. Unused time can carry over and late passes can be skipped. 263 candidate records mention gen067, including combined runs. Logs proving completed coverage or sensitivity above 180 AU are unavailable in the release.

Of 510 DECam rows, 499 have full elements. Using r = a(1−e²)/(1+e cos ν) at each listed epoch gives a maximum of 64.24 AU. The 13 with a > 180 AU have r ≤ 60.40 AU. Seven partial ellipses have aphelia below 180 AU. Three remaining records have field labels around 32–40 AU and one reports 44.43 AU in prose. Independently, propagating the 494 available fitted Cartesian states with solar gravity to 9,747 distinct (body, W84 time) pairs gives a maximum near 66.5 AU. This approximates the published fits and does not independently verify detections. The separate Rubin table has one of 346 fits beyond 180 AU, flagged doubtful by the authors. No evidence here establishes completeness for faint objects in our distance range.
