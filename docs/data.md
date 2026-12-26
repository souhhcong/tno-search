# Image preflight and storage

## Before reading DECam images

1. Preview each raw source with `.venv/bin/python -B scripts/common/image_cache.py need PATH --dry-run`. PATH can be a tile’s raw folder of links. Include `--archive` in the preview if public archive files are needed.
2. If files must transfer, follow [the approval rules](../AGENTS.md). Agree on source, scope and maximum bytes including retries. A real `need` can restore Drive files and evict verified copies under disk pressure. Archive downloads also require `--archive`.
3. Run `need PATH` with the approved options before reading, or use `with images(PATH):` to check and pin in one step. Check expected exposures and masks against the plan. A partial folder can silently thin a map. For other surveys verify the corresponding visit manifest and required files.
4. Release pins when finished. Leave verified copies available for reuse. Never clean up an evaluation by deleting raw files manually.

## Space and pins

The project minimum is 20 GB free. The cache targets 24 GB to leave room for processing. It evicts the least recently used eligible copies after checking local and Drive manifests. Local-only images, active inputs and candidate A stay here.

- Inspect with `image_cache.py status`. Preview a larger target with `image_cache.py free 30 --dry-run` before running `free 30`.
- An undeclared project process blocks eviction. Use `image_cache.py pin PATH --pid N` to identify its inputs. Omit PATH only when it uses no images.
- Keep `data/common/drive_manifest/`. Use `image_cache.py check` to compare Drive bundles with their manifests.

## CCDs to this Mac through Modal workers (19 December 2026)

Use [the shared dispatcher](../scripts/README.md#download-decam-images) for approved CCD requests. Transfers above 1 GB use the optimized Modal worker throughout. Pass the total estimated bytes to each batch and resume. If the worker fails, resolve the failure before resuming. The dispatcher runs the worker with `uv run --no-project --with modal==1.6.3`.

- **Workers:** pools of 8 Modal workers in US West probe the archive. Up to 4 with a median connect time of 20 ms or less are kept. Screening stops once the best is 10 ms or less, or after 4 pools. Each worker keeps 8 requests open, since the archive refuses more than about 9 from one address. All of them take files from one shared queue.
- **Per file:** when more than 20 of a file's 60 CCDs are wanted, the worker reads the whole file, checks the archive's MD5 and cuts the CCDs with `fits_stream.extract_stream`. Otherwise it asks for only those CCDs (`?hdus=`) and checks each one's data against its DATASUM, as `colab_worker.stream_ccds` does. One worker is used when every file is whole, and one per 12 per-CCD or header requests, rounded up, up to 4.
- **To the Mac:** each file's CCDs go into one bundle on a temporary Volume, 2 bundles per commit. The Mac pulls 4 bundles at a time while the workers continue, checks every CCD's MD5 and writes the stored format. A file failing its MD5 or a DATASUM twice is reported and left incomplete for investigation.
- **Same bytes:** 240 c2 CCDs fetched whole and 958 lead CCDs fetched per CCD matched the direct route's files byte for byte.
- **Measured on the c2 lead follow-up (about 23% of each file wanted):** whole files gave 83 MB/s from the archive but only 15.4 MB/s of kept CCDs to the Mac (7.2 GB in 469 s, 37.4 GB from the archive). Per CCD with 3 workers gave 27.0 MB/s to the Mac, startup included (2.6 GB in 97 s, 42.5 MB/s from the archive, no retries). The direct route had kept 3.6 MB/s on the same plan. For a whole field (c2, 99% of CCDs wanted) whole files are the right mode. The overnight whole-file benchmark ran at 38–46 MB/s end to end, capped by the Mac's Wi-Fi.
- **Masks come whole:** a file with a known size of 64 MB or less comes whole, whatever is wanted. A per-CCD request waits about 22–25 s (median; up to 45 s) while the archive prepares it, and a mask request kept only about 1.7 MB. With masks whole on the same 60 files, the workers' part fell from 61 s to 48–50 s (54–57 MB/s from the archive). Masks took 0.4 s to first byte and about 1 s in all; per-CCD images about 22 s to first byte and 25–30 s in all for 80 MB. The Mac still received 25–27 MB/s overall.
- **Where the time went** (`phases` in the summary; 60 files, 2.6 GB, 98 s): workers ready at 16 s, first bundle on the Mac at 35 s (the first per-CCD replies), archive done at 67 s, last CCD written at 98 s. Over its window the Mac pulled 41 MB/s, 4 bundles at once at about 11 MB/s each.
- **The Mac's Wi-Fi was the cap that morning:** pulling 80 MB files from a Modal Volume with no archive involved gave 38 MB/s at 2, 4 or 8 at once and 33 MB/s at 12. The link was at MCS 3, 576 Mbit/s, signal −69 dBm, against 816 Mbit/s the night before. So the route already fills the link, and a small plan pays about 35 s of fixed start (16 s of workers, about 20 s for the first per-CCD reply).
- **Damaged copy:** `c4d_151103_053401` (image) failed its MD5 twice on the worker. The direct route then fetched its 6 wanted CCDs, and all 6 match their DATASUM.

## New fields straight to Drive with Colab

For the [proposed Planet X2 fields](hsc-deep-plan.md#next-decam-fields-to-search-for-planet-x2-16-december-2026), images go from the NOIRLab archive to Drive through Google Colab, not through this Mac.

1. `scripts/planet_x2/colab_fetch.py plan` writes `data/planet_x2/colab/plan.json`; `notebook` also writes `fetch_fields.ipynb` with the plan inside.
2. Run the worker on a Colab machine signed in to the 5 TB account, in either of two ways:
   - **Colab command line (used on 16 December):**
     - `colab new -s px2fetch` starts a CPU machine. `colab upload` the files `common/fits_stream.py`, `planet_x2/colab_worker.py` and `plan.json` to `/content/tno_fetch/`.
     - `colab drivemount -s px2fetch` mounts Drive. It opens a Google consent page in your browser, and you must allow it.
     - Start the worker from the kernel with `subprocess.Popen(..., start_new_session=True)`, logging to `/content/fetch.log`. It calls `W.run(plan, fields, W.MountedDrive(), requests.Session(), workers=12)`. Check on it with `colab exec`.
     - Don't start it through `colab ssh`: the machine allows one ssh connection at a time, and a launch that leaves a process behind keeps that connection open.
     - `colab exec` stops waiting after 30 s of silence (`--timeout`), but the code keeps running in the kernel.
     - `colab stop -s px2fetch` when done.
   - **Notebook in a browser:** File → Upload notebook, set `FIELDS` and `MAX_GB`, turn off `DRY_RUN` and run all cells. It writes through the Drive API.
   - **Where files go:** both store `tno-search/planet_x2/fields/<field>/raw/<chunk>/<CCD>.tar`.
   - **Manifests:** only after Drive reports the same MD5 does the worker write the manifest to `tno-search/_manifests/`. Through the mount it waits until the file's `user.drive.id` attribute stops starting with `local-` and `user.drive.md5` equals the local MD5.
   - **Reruns:** a rerun skips finished chunks and redoes a chunk that was cut off. It never deletes anything on Drive.
3. On this Mac, `colab_fetch.py import` copies the manifests to `data/common/drive_manifest/`, each only after Drive reports its size and MD5. It also replaces a local manifest whose bundle on Drive now has another MD5, as when a cut-off chunk was fetched again. The cache then restores these bundles like any other.

**Shorter fetches (17 December):**
- **Only the CCDs kept:** the worker reads every CCD's header from the archive's header service (`/api/header/<md5>/?format=json`, about 11 s, no pixels), picks the CCDs in the field, and fetches only those with `?hdus=`. An f217−01 exposure keeps 19 of 61 CCDs on average, so this sends about 31% of a whole file.
- **Same files:** the primary header, extension headers and data from `?hdus=` were byte-identical to the stored copies (`c4d_140423_024848`). On 3 f217−01 exposures from 2025, all 84 files matched the whole-file fetch.
- **Check:** every CCD must match its own DATASUM, and a CCD failing twice is dropped and listed. The whole-file MD5 no longer applies, because the archive's record covers the whole file. `run(per_ccd=False)` keeps the old whole-file path.
- **Only the window's season:** `run(folders={field: [season]})`, or `SEASONS` in the notebook (e.g. `f217-01:s2014_1`). For f217−01 that is 16.4 GB instead of the field's 64 GB.
- **Straight to this Mac:** `scripts/x2_shortstack/field_fetch.py FIELD FIRST LAST` fetches one window's r/i/z/VR exposures this way into `data/planet_x2/fields/FIELD/raw/x2w_FIRST/` (local only, not on Drive). On 17 December, f199−02 took 11.6 GB in 18.4 min (10.5 MB/s, 6 retries). f183−01 took 5.5 GB in 8.5 min, and one exposure stayed unreachable after a second try.
- **Measured from this Mac:** 3 exposures took 117 s as whole files and 51 s per CCD (3 at once). All 14 exposures of f217−01 2025 (1.45 GB kept) took 190 s with 12 at once (7.6 MB/s kept) and 194 s with 24, with 12–18 retried requests. Whole files on Colab had kept about 3 MB/s. Per CCD on Colab (17 December, f217−01 2024): 12 at once kept about 10 MB/s (3.0 GB in 5 min), and 24 at once about 20 MB/s (5.9 GB in 5 min). The prefetch now runs with 24. That run crashed after 15 minutes. While the worker summed file sizes for a progress line, a download thread renamed a `.part` file. `colab_worker.kept_bytes` now skips such files, and a test covers it.
- **astroquery is not faster (17 December 2026):** `astroquery.noirlab.NOIRLab.get_file(md5)` runs `fits.open` on the same `/api/retrieve/<md5>/` address, so it fetches the whole file over one connection, with no retry and no checksum check. Tested from this Mac on four f222−01 VR exposures. It took about 39 s per 315 MB file (8 MB/s), and 2 of 5 downloads broke off part-way. `retrieve_ccds` on the same exposures took about 36 s for a fully covered exposure (60 CCDs, 318 MB), the same rate, and 2–5 s plus the header call for exposures that touch only one field CCD. The worker's gains come from skipping CCDs, from running 24 downloads at once and from retries, not from the connection.
- **One processed copy per exposure:** the archive can list the same exposure as `v1`/`vx` and as `ls9`/`ls10`. Take the image and mask from the same copy, and prefer `v1`/`vx`: the `ls` images have no `MAGZERO`, so the map builder leaves them out.
- **One band:** `colab_fetch.py plan --fields ... --bands V --out plan_vr.json` plans VR only. Its season folders are named `s<year>V_<n>`, so a later all-band fetch doesn't mistake them for finished seasons. The 17 December prefetch used it for f222−01, f208−01, f219−02 and f209−01: 1,603 exposures, about 194 GB estimated, 250 GB cap. It finished all 16 chunks: 184.8 GB on Drive in 4.8 h (10.7 MB/s on average, including uploads), 926 CCD bundles, with the manifests imported to `data/common/drive_manifest/planet_x2/fields/`. In the chunks whose log lines were seen, one f209−01 2015 exposure could not be fetched, and 6 exposures had CCDs dropped because their data failed the DATASUM check.
- **f217−01 complete (17 December):** all 9 chunks and 4 repair chunks have `_done.json` on Drive, and their manifests are imported.
  - **On Drive:** 807 of the 851 planned exposures, 657 CCD bundles, 69.1 GB.
  - **Not kept:** 40 exposures have no CCD in the field. Four are missing. `c4d_140424_061314` and `c4d_150426_063651` stayed unreachable after 8 tries. Every in-field CCD of `c4d_190812_010439` and `c4d_190812_010649` failed DATASUM twice.
  - **Repair pass:** it brought back 25 of the 30 exposures skipped as damaged. In 8 of them, one CCD failed DATASUM and was dropped.
  - **2024 and 2025:** fetched per CCD on Colab after the first machine was reclaimed during the 2024 upload. 148 + 14 exposures, 16.1 GB, none damaged or dropped.
  - **Transfer:** about 84 GB from the archive for this field, including about 15 GB lost with the first machine. That is within the approved 100 GB.
  - **Stale manifests:** an import that ran while 2024 was being refetched took 54 manifests of the cut-off run. Their CCD files and SHA-256 sums matched the new bundles; only the tar MD5s differed. `import` now replaces such manifests, and it replaced these 54.

**Colab route benchmark (20–21 December 2026, whole files, 60 s per test, `/tmp/colab_bench`):**
- **Machines:** Colab picks the region; it can't be chosen. Of 9 CPU machines: 6 us-east1 (61–66 ms TCP connect to the archive), 2 us-west1 (38–40 ms), 1 Asia (160 ms). Each had its own public IP. At most 2 ran at once, and after about 10 quick allocations Colab refused new ones for 10+ minutes.
- **Archive → Colab, 8 connections:** 13.7 MB/s (us-east1), 11.7 MB/s (Asia). On another us-east1 machine about 2 h later: 8.7 MB/s alone, 6.4 MB/s while also uploading to Drive. The archive side varies by hour as much as by machine. No us-west1 machine was measured; Colab refused allocations by then.
- **More connections:** 16 gave 18.5 MB/s and 24 gave 19.9 MB/s on one machine, with dozens of connections refused by the archive (its limit is about 9 per address).
- **Colab → Drive through the mount** (256 MB random files, timed until Drive reported the same MD5): 17.7 MB/s one at a time, 40.2 MB/s with 4 at once, 41.7 MB/s with 8. The 4–8 MB/s noted on 16 December was one at a time. Uploads are not the bottleneck.
- **Conclusion:** per machine the archive gives about 9–14 MB/s at 8 connections, and 2 machines give at most about 20–30 MB/s. That is above Drive's 750 GB/day average (8.7 MB/s) but well under the Modal route's 83 MB/s.
- **Pipelined worker (21 December):** `colab_worker.run` now bundles and uploads one chunk in a background thread while the next chunk downloads, so the disk holds at most two chunks. An upload failure stops the run before another chunk starts; a download failure waits for the upload in flight to write its manifests. Tests cover the overlap and both failures.
- **Repeated chunk folders (fixed 21 December):** when two observing seasons began in the same calendar year (May and December 2025), `build_plan` numbered both from `_1`, so 31 chunks of 27 fields in `plan.json` shared a folder with another chunk. The serial worker would have skipped the second as "already on Drive" and never fetched it; the pipelined worker crashed on f210−03 because the second chunk cleared the folder the first was being bundled from. `colab_fetch.number_chunks` now counts per year across seasons (the December season becomes `s2025_2`), the worker refuses a plan with repeated folders, and both plan files were renumbered (copies kept as `*.before_renumber.json`). No renamed folder had a `_done.json` on Drive. `repair_plan` now also refetches exposures listed as unreachable.
- **Why per-CCD was slow (timed on Colab, 21 December):** a header lookup took 15–30 s per file, and `?hdus=` sent about 0.7–1 MB/s per request (61 CCDs, 324 MB: 464 s; 23 CCDs, 122 MB: 142 s). A whole mask (4 MB) took 1–6 s, once 28 s. Two machines × 24 requests gave about 14 MB/s.
- **Whole files near the field centre (21 December):** the archive query now also returns each file's centre. An image centred within `WHOLE_SEP` = 1.2° of the field, and every mask, now comes as a whole file with its MD5 checked; `stream_keep` still keeps only the CCDs near the field, so the choice affects speed, not content. A test checks that whole and per-CCD runs put the same files on Drive. First tried on px1 from f215−01's last chunks and f220−00 onward, with px2 kept per-CCD for comparison.
- **Result: not faster.** Correctness held (on 6 exposures of f220−00 `s2016_1` the saved CCDs matched the header-service selection exactly). But head to head on px2, same chunk (f216+01 `s2014_1`, first 80 of 124 exposures) 15 minutes apart: per CCD 14.4 GB in 9 min (~27 MB/s), whole-near-centre 13.9 GB in 11 min (~21 MB/s). px1's apparent doubling after the switch matched px2's own rise from ~11 to ~27 MB/s on the old mode over the same hours, so the archive's load, not the mode, set the rate; the 464 s timing above was taken in its busy hours. Default for later runs: `whole_sep=None` (per CCD, as before). Astropy prints ~66,000 harmless header warnings per night in whole-file mode; `go.py` now silences them.

**Reading Colab's files (set up 16 December):**
- **A read-only Drive login:** the `tnodrive` login (scope `drive.file`) only sees files rclone made, so files from Colab are invisible to it. `tnodrive_ro` signs in to the same account with the same OAuth client and scope `drive.readonly`.
- **The cache reads through it:** `image_cache.py` lists and restores through `READ_REMOTE = "tnodrive_ro:tno-search"`. Uploads in `drive_bundles.py` still use `tnodrive`, but look up existing folders through the read-only login and address them by ID. Before that fix, an upload on 22 December made a second `planet_x2` folder beside Colab's, which hid the Colab bundles; the two were merged the same day. An upload now stops if two Drive items share a path.
- **Import speed:** `import` lists only `planet_x2/fields` and its manifests, then fetches all new manifests in one `rclone copy`. One `rclone cat` per manifest had taken over 14 minutes for about 130. Copying 371 manifests took 62 s with rclone's defaults, 30 s with 16–64 transfers, and 8.8 s with 32 transfers and `--drive-pacer-min-sleep 10ms`, which `import` now uses.
- **Restore speed:** the cache fetches one bundle at a time and averaged about 16 MB/s on that restore. In single timed copies of 257 MB bundles to scratch on 16 December, one bundle took 22 MB/s, and 16 streams per bundle did not help (21 MB/s). Eight bundles with 4 at once ran at 48 MB/s; 8 at once ran at 41–43 MB/s. Twelve-bundle copies, twice each, gave 42 MB/s at 4, 39–46 at 8 and 30–39 at 16 at once, so this Mac and Drive top out near 40–45 MB/s. Since 17 December the cache fetches `PARALLEL = 4` bundles at once, each still MD5-checked before unpacking. Restoring the same 16 CCDs of f217−01 (4.5 GB) into a scratch cache took 231 s one at a time (19.6 MB/s) and 116 s four at a time (39.1 MB/s).
- **First restore:** f217−01 `s2014_1`, 6,030 files and 16.4 GB, about 15 minutes, every bundle MD5-checked; for the [x2_shortstack plan](hsc-deep-plan.md#plan-first-x2_shortstack-run-on-a-real-field-draft-16-december-2026).

**Sizes:**
- **Margin:** each field keeps CCDs within its 0.98° radius plus 0.3°, half the yearly parallax loop at 200 AU.
- **Total:** the 82 fields need about 9.3 TB, more than Drive's 4.9 TiB free. The first 54 fit in 4.4 TB.
- **Upload cap:** Google allows about 750 GB of uploads a day per account.
- **Archive load:** each exposure is streamed whole and checked against the archive's MD5. For f217−01 that is about 4× the bytes kept.

**Checked on 16 December:**
- **Tests:** the tests in `test_colab_fetch.py` pass.
- **CCD centres:** on real DECam headers stored here, they agree with the full WCS to 3–6″.
- **Archive records:** one query for f217−01 (records only) matched all 851 planned exposures to their masks.
- **Drive mount:** a 100 MB test file showed Google's MD5 under a real Drive id 9 s after writing.
- **Archive speed from Colab (us-west1):**
  - One stream ran at about 1.3 MB/s, and one took 24 s to start sending. From this Mac one stream ran at 8 MB/s.
  - Twelve streams together ran at 14–17 MB/s; adding 12 more streams raised the total to 23 MB/s.
  - Colab connects to the archive in 40 ms, against 190–600 ms from this Mac, so distance is not what limits it.
  - A VPN can't run on the Colab machine: it has no `/dev/net/tun` and no `CAP_NET_ADMIN`.
  - With 24 streams the worker ran at 30 MB/s, using 52% of the two CPUs (16 December, from 21:25).
- **Uploads:** one bundle at a time through the mount ran at 4–8 MB/s and took as long as downloading the chunk. `MountedDrive` now takes 6 at once (`uploads=6`).
- **Cut streams:** the archive cuts some downloads part-way; curl saw 2 of 3 images stop at 26–30 MB of 314 MB. requests raises on the short read, so the worker retries. `_done.json` counts retries.
- **Damaged files are corrupt in the archive:**
  - 30 of the first 400 f217−01 exposures came back at full length with an MD5 different from the archive's record, the same way twice.
  - In one of them, image `c4d_140424_060733`, CCD S3 fails its FITS `DATASUM`; the other 60 CCDs pass.
  - The `CHECKSUM` keywords fail in every DECam file, good ones included, because headers were edited after they were written. Only `DATASUM` is usable.
  - **Rule since 16 December (approved):** every CCD's data are summed while streaming and compared with its `DATASUM`.
    - When the archive sends the same wrong bytes twice, the worker keeps the CCDs that pass, if at least one CCD fails. That failure locates the corruption.
    - If every CCD passes, the difference is in a header, which no checksum covers, and the exposure stays `damaged`.
    - A CCD failing `DATASUM` is dropped even when the MD5 matches.
    - A CCD is kept only together with its mask.
    - `_done.json` lists what was dropped under `checksum_drops`.
    - Headers are still unchecked. On the damaged image above, the rule kept 59 CCDs and dropped S3; on a good file it kept all 60.
  - **Repair pass:** `W.repair_plan(plan, fields, W.MountedDrive())` refetches the exposures that earlier runs skipped as damaged.
    - It runs once all of a field's chunks are done.
    - Each repaired chunk goes in a new folder after the plan's own chunks of that season, e.g. `s2014_2` for `s2014_1`, so existing bundles stay untouched. That chunk's `_done.json` names the chunk it `repairs`.
  - At that rate, a field streams about 4× the bytes it keeps, so f217−01 takes several hours.
- **First start:** the first run stopped on one file the archive had not sent in 6 tries, while download threads left over from an earlier start were still running. A file that fails 8 tries is now skipped and listed as `unreachable` in `_done.json`, like a damaged one.

## Separate backup work

An approved raw-image backup uses the rclone remote `tnodrive:tno-search` and `scripts/common/drive_bundles.py` actions `plan`, `upload` and `verify`. Give `upload` the folders to send. Without any it takes everything, also `season_match`, which stays on this Mac. For public images that are not DECam CCDs, `offload FOLDER` uploads them, checks each MD5 and deletes them here, and `restore FOLDER` brings them back. Avoid `data/drive_staging` during uploads. The first verified upload on 13 December covered 765 bundles, 40,607 files and 111.8 GB. New files of a CCD already on Drive are added to its bundle. Public images that are not DECam CCDs go up as they are with `copy FOLDER ...`; they have no manifest, so the cache neither restores nor evicts them.

Drive retains the old bundle names. Restore through the cache, which uses [the path mapping](../scripts/common/data_layout.json). For example, `field_runs/x3/raw/S12.tar` maps to CCD S12 under `data/common/field_runs/x3/raw`.

## Season-match maps of E1 and C1 on Drive (24 December 2026)

The four `maps_*` folders of `work/season-match/e1` and of `work/season-match/c1` (22.6 GB each) are moved to the project's Drive as `season-match-maps/<e1 or c1>/<folder>/<name>.npy.zst`. `maps_on_drive.json` in each local folder lists the files moved, with sizes and checksums. The links in `work/season-match/e1_fine` lead to the E1 maps, so they work again only after a restore.

The image cache does not know these files, so restore them by hand. One field needs 23 GB, plus about 10 GB while unpacking. For E1:

```bash
rclone copy tnodrive_ro:tno-search/season-match-maps/e1 work/season-match/e1 --transfers 4 && zstd -d --rm work/season-match/e1/maps_*/*.zst
```

Check the unpacked files against `sha256` in that list. The peak lists, leads and logs stayed on this Mac.

## Layout

`data/` is grouped like `scripts/`: `common/` (images in `field_runs` and `s2_raw`, the image cache, Drive manifests, `decam_recent`), `decam_multi_season/` (`bench`, `multiseason*`), `decam_single_season/` (`v2`–`v10_3`, `overnight`, `cross_season`, `s1_blind`, `candidate_a`, ...), `rubin/`, `planet_x2/` (`hsc`, `band_coverage`), `kbmod_compare/`, `outreach/`, `surveys/` (other teams' lists) and `attic/` (ZTF, Milky Way and Planet Nine region work). The folders were regrouped on 16 December 2026; `scripts/common/data_layout.json` maps each old folder to its new place.
