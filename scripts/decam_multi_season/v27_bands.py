"""Experimental independent shortlists by distance, using the v26 bank and local fit, by patching v17 at run time.

ARMS["three"] became the live search, detector.THREE; test_detector checks that they agree."""
from __future__ import annotations

from contextlib import contextmanager

import v26_search as search
from decam_multi_season import v17_gpu, v17_search
from decam_multi_season.detector import merge

# Each row specifies the upper distance in AU, motion spacing in arcsec,
# number to locally rescore and number to send to the full linker.
ARMS = {
    "base": {},
    "split": dict(planes=3, k0=3, peaks=300, spacing=3.,
                  bands=[[400, 3., 8000, 2000], [2000, 1.6, 5000, 1600]]),
    "three": dict(planes=3, k0=3, peaks=300, spacing=3.,
                  bands=[[350, 3., 7500, 1800], [750, 2., 3500, 1100], [2000, 1.25, 3000, 900]]),
}


@contextmanager
def enabled(setting):
    """Only the anchor stage splits. One common linker still covers the entire distance range."""
    if "bands" not in setting:
        yield
        return
    extract = v17_search._extract_anchor_and_map
    bands = setting["bands"]

    def split(layer, threshold, limit, anti, ref, ra, dec, box_e, box_n, d_min, d_max, **kwargs):
        if bands[-1][0] != d_max or sum(b[3] for b in bands) > limit:
            raise ValueError("invalid distance or seed budget")
        lower = d_min
        seeds, infos = [], []
        for upper, spacing, shortlist, count in bands:
            if not lower < upper or not 0 < count <= shortlist:
                raise ValueError("invalid band")
            # The v17 extractor uses 'tol' as the cached track generator's fourth argument.
            selected, info = extract(layer, threshold, shortlist, anti, ref, ra, dec, box_e, box_n,
                                     lower, upper, **(kwargs | {"tol": spacing}))
            seeds.extend(search.rerank(v17_gpu._load_metal(), layer, ref, selected, info, count))
            infos.append(info)
            lower = upper
        return seeds, merge(infos)

    grid = v17_search._cached_grid_tracks
    try:
        v17_search._cached_grid_tracks = search.tracks
        v17_search._extract_anchor_and_map = split
        yield
    finally:
        v17_search._cached_grid_tracks = grid
        v17_search._extract_anchor_and_map = extract
