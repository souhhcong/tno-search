"""Run the tests for the code in use.

    .venv/bin/python -B scripts/check.py         # CPU only, safe beside a running search
    .venv/bin/python -B scripts/check.py --gpu   # also the detector's GPU tests
    .venv/bin/python -B scripts/check.py --all   # every test, about 90 s

--gpu and --all refuse to start while a project job runs: they use its GPU and several GB of disk,
which can stop a validation or a search.
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent)]  # some tests import scripts.x, others x

import codepaths  # noqa: E402
import status  # noqa: E402

codepaths.add()  # tests live in the group folders, next to their code

QUICK = ("test_docs", "test_rules", "test_status", "test_results", "test_progress", "test_bench_run", "test_sky_grid", "test_field_strips", "test_zero_points", "test_strip_tiles", "test_des_strips", "test_search_des", "test_search_near", "test_near_verifier", "test_season_match", "test_triage", "test_confirm", "test_parity_set", "test_linker", "test_search_tile", "test_search_x2", "test_image_cache", "test_drive_bundles", "test_memory_guard",
         "test_rubin_link", "test_survey_link", "test_survey_merge", "test_survey_3", "test_fink_month", "scripts.south.test_doublets", "scripts.south.test_south_passes", "scripts.south.test_leads", "scripts.south.test_sparse_south", "scripts.south.test_shape",
         "scripts.binaries.test_moon_orbit", "scripts.binaries.test_moon_cfht", "scripts.binaries.test_moon_ptf", "scripts.binaries.test_moon_all", "scripts.binaries.test_moon_controls",
         "test_night_merge", "test_inner_search", "test_near_search", "test_season_search", "test_deep_search", "test_unlinked_search", "test_object_images", "test_known_catalogue", "test_skydex_duplicates", "test_lead_images", "test_brightness", "test_rubin_orbit", "test_ps1", "test_path_check", "test_kbo_inventory", "test_kbo_sanity", "test_colab_fetch", "test_modal_ccds", "test_wide_maps", "test_detection_standard", "test_mpc_criteria", "test_snr_intervals")
GPU = ("test_v16_process", "test_v38_process", "test_v10_metal", "test_bench", "test_radial_linker", "test_linker_gpu", "test_rubin_link_gpu", "test_rubin_link_snr", "test_rubin_chi_gpu", "test_survey_3_gpu", "test_v19_maps", "test_detector", "test_precovery", "test_one_point",
       "scripts.south.test_south", "scripts.south.test_area")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    os.chdir(SCRIPTS.parent)
    if a.gpu or a.all:
        if running := status.jobs():
            raise SystemExit("a project job is running, not starting GPU tests:\n" + "\n".join(f"  {p}  {c}" for p, _, c in running))
    else:
        try:
            os.nice(10)
        except PermissionError:
            pass
    loader = unittest.TestLoader()
    if a.all:
        suite = unittest.TestSuite([loader.loadTestsFromNames(("test_docs", "test_status")),
                                    *(loader.discover(d, top_level_dir=d) for d in codepaths.dirs())])
    else:
        suite = loader.loadTestsFromNames(QUICK + (GPU if a.gpu else ()))
    raise SystemExit(not unittest.TextTestRunner(buffer=True).run(suite).wasSuccessful())


if __name__ == "__main__":
    main()
