"""Experimental 3x3 anchor pooling in the v23 Metal crop. The linker still uses the original maps."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import tempfile

import v23_gpu

def shader(source):
    """Specialize only the anchor sample. Fail if the upstream layout changes."""
    start = "uint idx = (perm[gid.z] * uint(h_hi) + uint(ys * step))"
    end = "\n        }\n        pf_crop["
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("unexpected v23 anchor kernel")
    i, j = source.index(start), source.index(end)
    if j <= i:
        raise ValueError("unexpected v23 anchor sample")
    block = Path(__file__).with_suffix(".metal").read_text()
    if block.count("SAMPLE_V23") != 1:
        raise ValueError("expected one v23 fallback sample")
    return source[:i] + block.replace("SAMPLE_V23", source[i:j]) + source[j:]


@lru_cache(maxsize=1)
def load():
    # v23 configures the entire native ABI. Give the experimental library its
    # own Metal state and leave the cached reference library untouched.
    host, source = v23_gpu.SOURCES
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / source.name
        path.write_text(shader(source.read_text()))
        lib = v23_gpu.build(host, path)
    if lib is None:
        raise RuntimeError("Metal pooling kernel unavailable")
    return lib


@contextmanager
def enabled():
    """Select the experimental library only for an isolated control batch."""
    from decam_multi_season import v17_gpu

    lib = load()
    old = v17_gpu._load_metal
    try:
        v17_gpu._load_metal = load
        yield
    finally:
        v17_gpu._load_metal = old
        lib.v17_release_maps()
