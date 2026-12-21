"""Development-only sweep of motion banks and linkers for the v23 Metal search, by patching v17 at run time.

The live search uses detector.py, which holds the chosen settings and the shared functions."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import tempfile

import v23_gpu
from decam_multi_season import v17_gpu, v17_search
from decam_multi_season.detector import motion_bank, rerank, stored_order, tracks  # noqa: F401


def three_planes(source):
    """Keep the central three dp values. Key encoding and decoding stay synchronized."""
    for old, new in (("int ip = 0; ip < 5;", "int ip = 1; ip < 4;"),):
        if source.count(old) != 1:
            raise ValueError("unexpected v23 linker")
        source = source.replace(old, new)
    return source


def direct_groups(gx, gy, w_c, h_c, bon, shifts, n_nights, cells_override=None):
    return v17_gpu._direct_groups(shifts, bon)


@lru_cache(None)
def load(planes=3, direct=False):
    host, src = v23_gpu.SOURCES
    code = src.read_text()
    if planes == 3:
        code = three_planes(code)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / src.name
        if direct:
            i, j = code.index("/* Function-constant specialized"), code.index("/* 13-tap Gaussian")
            code = code[:i] + Path(__file__).with_name("v26_direct.metal").read_text() + code[j:]
            code = code.replace("device float2 *pf_crop", "device half2 *pf_crop")
            code = code.replace(" = float2(p, f);", " = f >= 6.104e-5f ? half2(p, f) : half2(0.0h);", 1)
            body = host.read_text()
            i, j = body.index("cmd = anchor_split(cmd, 0);"), body.index("cmd = anchor_split(cmd, 1);")
            host = Path(tmp) / host.name
            host.write_text(body[:i] + body[j:] + Path(__file__).with_name("v26_local.m").read_text())
        path.write_text(code)
        lib = v23_gpu.build(host, path)
    if lib is None:
        raise RuntimeError("v26 Metal setup failed")
    return lib


@contextmanager
def enabled(setting):
    """Apply only to one complete, isolated ControlBatch in the development runner."""
    grid, loader = v17_search._cached_grid_tracks, v17_gpu._load_metal
    groups, refine = v17_gpu._get_anchor_groups, v17_search._extract_1season_candidates
    direct = "spacing" in setting
    if direct or setting.get("planes") == 3:
        lib = load(setting.get("planes", 5), direct)
        v17_gpu._load_metal = lru_cache(None)(lambda: lib)
    if direct:
        def bank(mjd, ref, pixel, tol, *args):
            return tracks(mjd, ref, pixel, setting["spacing"], *args)

        v17_search._cached_grid_tracks = bank
        v17_gpu._get_anchor_groups = direct_groups
    extract = v17_search._extract_anchor_and_map
    if "rerank" in setting:
        def local(layer, threshold, limit, anti, ref, *args, **kwargs):
            seeds, info = extract(layer, threshold, setting["rerank"], anti, ref, *args, **kwargs)
            return rerank(lib, layer, ref, seeds, info, limit), info
        v17_search._extract_anchor_and_map = local
    if "peaks" in setting:
        def single(layer, info, *args):
            return refine(*stored_order(layer, info), *args, max_peaks=setting["peaks"])
        v17_search._extract_1season_candidates = single
    try:
        yield
    finally:
        v17_search._cached_grid_tracks, v17_gpu._load_metal = grid, loader
        v17_search._extract_anchor_and_map = extract
        v17_gpu._get_anchor_groups, v17_search._extract_1season_candidates = groups, refine
