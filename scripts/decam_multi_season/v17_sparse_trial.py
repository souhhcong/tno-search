"""Exploratory coarse-to-fine search on two retired, already built E1 fixtures.

    V10_DEVICE=metal .venv/bin/python -B scripts/decam_multi_season/v17_sparse_trial.py

Compare leading records on the real ordering, anti-parallax and two shuffles.
This deliberately changes the proposals. Never use for calibration, recovery
estimates or night searches. No raw images, downloads or result files.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

import v17_profile as profile
from decam_multi_season import v17_gpu, v17_search

night = profile.night
t5 = night.t5
SCAN = v17_gpu.scan_anchor_gpu


def replay(psi, phi, offsets, tracks, x, y, step, cap, order):
    """Evaluate the proposed tracks in a 3x3 patch on the original anchor lattice.

    Each proposal contributes only its strongest track and position.
    Off-image samples carry zero weight, just as in the cropped Metal scan.
    """
    n, h, w = psi.shape
    dx, dy = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2))
    px = x[:, None] + dx.ravel()
    py = y[:, None] + dy.ravel()
    shifts = offsets[tracks]
    ix = step * (px[:, :, None, None] + shifts[:, None, :, 0])
    iy = step * (py[:, :, None, None] + shifts[:, None, :, 1])
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    index = (np.arange(n) if order is None else order, iy.clip(0, h - 1), ix.clip(0, w - 1))
    p, f = psi[index], phi[index]
    valid = inside & np.isfinite(p) & np.isfinite(f) & (f > 0)
    f[~valid] = 0
    p[~valid] = 0
    lim = cap * np.sqrt(f)
    numerator = np.clip(p, -lim, lim).sum(-1)
    weight = f.sum(-1)
    score = np.divide(numerator, np.sqrt(weight), out=np.full_like(weight, -np.inf), where=weight > 0)
    pos, which = np.divmod(score.reshape(len(x), -1).argmax(1), tracks.shape[1])
    row = np.arange(len(x))
    return px[row, pos], py[row, pos], score[row, pos, which], tracks[row, which]


class Proposals:
    """Scan at twice the pixel and model spacing, then look up nearby full paths."""

    def __init__(self, layer, anti, limit):
        self.limit = limit
        self.layer = layer
        self.anti = anti
        self.coarse = None

    def __call__(self, psi, phi, offs, x0, y0, width, height, *, step, cap, floor, anchor_cache, perm, map_token):
        if self.coarse is None:
            self.coarse = v17_search._cached_grid_tracks(
                tuple(map(float, self.layer.mjd)), float(t5.REF), 2 * step * self.layer.pix, 3.0, self.anti,
                round(float(t5.RA), 6), round(float(t5.DEC), 6), float(t5.REF), night.D_MIN, 2000.0,
            )[0]
            self.tree = cKDTree(offs.reshape(len(offs), -1))
            self.fine = offs
        if self.fine is not offs:
            raise ValueError("track bank changed")
        # Align both grids at their global origin, including odd box offsets.
        left, top = (x0 + 1) // 2, (y0 + 1) // 2
        cw, ch = (x0 + width + 1) // 2 - left, (y0 + height + 1) // 2 - top
        high, ids = SCAN(psi, phi, self.coarse, left, top, cw, ch, step=step * 2, cap=cap,
                         floor=floor - 0.5, anchor_cache=anchor_cache, perm=perm, map_token=map_token)
        yy, xx = np.nonzero(np.isfinite(high) & (high == maximum_filter(high, size=3)))
        take = np.argsort(high[yy, xx])[::-1][:self.limit]
        out = np.full((height, width), -np.inf, np.float32)
        arg = np.zeros_like(out, np.int32)
        if not len(take):
            return out, arg
        yy, xx = yy[take], xx[take]
        query = self.coarse[ids[yy, xx]].reshape(len(take), -1) * 2
        tracks = self.tree.query(query, k=min(32, len(offs)))[1].reshape(len(take), -1)
        for start in range(0, len(take), 128):
            s = slice(start, start + 128)
            x, y, scores, indices = replay(psi, phi, offs, tracks[s], 2 * (left + xx[s]), 2 * (top + yy[s]),
                                            step, cap, perm)
            for px, py, score, idx in zip(x - x0, y - y0, scores, indices, strict=True):
                if 0 <= px < width and 0 <= py < height and score >= floor and score > out[py, px]:
                    out[py, px], arg[py, px] = score, idx
        return out, arg


def compare(layers):
    cfg = replace(night.CFG, static_mask=False)
    orders = [(False, None), (True, None), *((False, p) for p in t5.layer_perms(layers)[:2])]
    reference = []
    for mode in ("full", "rank512", "replay512", "replay2048"):
        banks = {anti: Proposals(layers[0], anti, 2048 if mode == "replay2048" else 512) for anti in (False, True)}
        config = replace(cfg, max_seeds=512) if mode == "rank512" else cfg
        with night.ControlBatch(layers) as batch:
            for i, (anti, order) in enumerate(orders):
                scan = banks[anti] if mode.startswith("replay") else SCAN
                with patch.object(v17_gpu, "scan_anchor_gpu", scan):
                    start = perf_counter()
                    got = night._run_v17(layers, config, anti=anti, order=order, batch=batch)
                    elapsed = perf_counter() - start
                if mode == "full":
                    reference.append(sorted(got, key=lambda c: -c["score"]))
                top = reference[i][:20]
                # Proximity is a diagnostic only. Different orbits can cross at the reference epoch.
                close = sum(any(np.hypot(c["e0"] - d["e0"], c["n0"] - d["n0"]) <= 2.5 for d in got) for c in top)
                print(mode, i, round(elapsed, 3), "s", len(got), "records", sum(c in got for c in top),
                      "of", len(top), "leaders identical", close, "nearby positions", "best", round(max((c["score"] for c in got), default=0), 4),
                      flush=True)


def main():
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("set V10_DEVICE=metal")
    rows = json.loads((night.HOME / "tiles.json").read_text())
    for name, seasons, seed in [("e1_t-04+02", 5, 0), ("e1_t+03-02", 3, 20261216)]:
        if name not in profile.DEVELOPMENT:
            raise SystemExit("expected a retired tile")
        row = next(r for r in rows if f"{r['field']}_{r['tile']}" == name)
        with tempfile.TemporaryDirectory(dir=night.HOME.parent) as folder:
            night.use(dict(row, seasons=seasons), folder=folder)
            paths = {l: profile.MAPS / f"{name}_s{seasons}_{seed}_{l}.npz" for l in t5.LAYERS}
            if not all(p.is_file() for p in paths.values()):
                raise SystemExit(f"missing cached development maps for {name}")
            print(name, "seed", seed, flush=True)
            layers, _ = night.mask_static_residuals(night.load_fast(paths), z_thr=night.CFG.static_z_thr,
                                                     dilate_px=night.CFG.static_dilate_px,
                                                     var_slack=night.CFG.static_var_slack, in_place=True)
            compare(layers)
            del layers


if __name__ == "__main__":
    main()
