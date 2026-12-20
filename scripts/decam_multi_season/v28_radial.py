"""Development-only radial refit on promising nearby multi-season peaks."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from v27_bands import ARMS as BANKS
from decam_multi_season import v17_search, v18_search

ARMS = {
    "base": {},
    "three": BANKS["three"],
    "radial": dict(BANKS["three"], radial_from=6.6),
    "wide": dict(BANKS["three"], radial_from=6.6,
                 bands=[[350, 3., 9500, 2450], *BANKS["three"]["bands"][1:]]),
}


@contextmanager
def enabled(setting):
    """Capture the real or reversed Earth geometry from this search, including the shuffle."""
    if "radial_from" not in setting:
        yield
        return
    extract = v17_search._extract_anchor_and_map
    refine = v17_search.refine_and_vet_v17
    geometry = None

    def anchor(layer, threshold, limit, anti, ref, ra, dec, box_e, box_n, d_min, d_max, **kwargs):
        nonlocal geometry
        geometry = ref, ra, dec, anti, d_min, d_max
        return extract(layer, threshold, limit, anti, ref, ra, dec, box_e, box_n, d_min, d_max, **kwargs)

    def radial(kept, layers, dt, pe, pn, box_e, box_n, cfg, *, inv_min, min_score, night_in_layer):
        nearby, rest = [], []
        for c in kept:
            group = nearby if c["dist_au"] < v18_search.FAR and c["score"] >= setting["radial_from"] else rest
            group.append(c)
        ordinary = refine(rest, layers, dt, pe, pn, box_e, box_n, cfg, inv_min=inv_min,
                          min_score=min_score, night_in_layer=night_in_layer)
        if not nearby:
            return ordinary
        ref, ra, dec, anti, d_min, d_max = geometry
        dates = np.concatenate([layer.mjd for layer in layers])
        nights = dict(dt=dates-ref, earth=v18_search.earth_parts(dates, ref, ra, dec, anti),
                      season=np.concatenate([layer.season_ids for layer in layers]),
                      layer=np.repeat(np.arange(len(layers)), [len(layer.mjd) for layer in layers]),
                      night=night_in_layer)
        fitted = v18_search.refit([dict(c, w=0.) for c in nearby], layers, v18_search.V18Config(v17=cfg),
                                  nights, box_e, box_n, d_min, d_max)
        return ordinary + fitted

    try:
        v17_search._extract_anchor_and_map = anchor
        v17_search.refine_and_vet_v17 = radial
        yield
    finally:
        v17_search._extract_anchor_and_map = extract
        v17_search.refine_and_vet_v17 = refine
