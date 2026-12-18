"""Merge one night's repeat detections of a source into one detection before linking (exploratory, docs/rubin.md).

A Rubin deep-drilling field takes dozens of visits a night, so a slow mover leaves dozens of detections per night.
rubin_link assumes about one, and tries every combination across nights: patch 382 hung in survey_2 validation.

merge() joins detections of one night from different visits when they lie within BASE + rate * |dt| arcsec of each
other (friends of friends), and keeps one per group: the member at the group's median time. Detections of one visit
are never joined. Applied identically to real, injected, shuffled and negative detections. Not part of any frozen
plan; rubin_link.py, rubin_link_gpu.py and survey_link.py are unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

BASE = 1.5      # arcsec: two positions at S/N 5 (about 0.3" each) differ by under 1.5" at 3.5 sigma
RATE = 34.0     # arcsec/day: rubin_link's 180-2000 AU motion cap (seeds' radius per day)
RATE_NEAR = 250.0  # 25-180 AU band


def groups(xy: np.ndarray, t: np.ndarray, rate: float, base: float = BASE) -> np.ndarray:
    """Group label of each detection of one night."""
    n = len(t)
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if n > 1 and np.ptp(t) > 0:
        pairs = cKDTree(xy).query_pairs(base + rate * float(np.ptp(t)), output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            dt = np.abs(t[i] - t[j])
            ok = (dt > 0) & (np.linalg.norm(xy[i] - xy[j], axis=1) <= base + rate * dt)
            for a, b in zip(i[ok], j[ok]):
                ra, rb = root(a), root(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return np.array([root(i) for i in range(n)])


def merge(nights: list, *, near: bool = False) -> tuple[list, dict]:
    """New Night objects with one detection per group, and {kept id: [ids of the group]} for groups of two or more."""
    from scripts.rubin.rubin_link import Night

    rate = RATE_NEAR if near else RATE
    out, members = [], {}
    for n in nights:
        lab = groups(n.xy, n.t, rate)
        keep = []
        for g in np.unique(lab):
            m = np.flatnonzero(lab == g)
            k = m[np.argsort(n.t[m], kind="stable")[(len(m) - 1) // 2]]
            keep.append(k)
            if len(m) > 1:
                members[int(n.ids[k])] = [int(x) for x in n.ids[m]]
        keep = np.sort(np.array(keep))
        out.append(Night(n.xy[keep], n.t[keep], n.earth[keep], n.ids[keep]))
    return out, members
