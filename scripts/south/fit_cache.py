"""Local checkpoints of candidate orbits. Recompute selection on every run."""
from __future__ import annotations

import hashlib
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import scipy

from scripts.south import search as L


def _add_array(h, values):
    a = np.ascontiguousarray(values)
    h.update(repr((a.shape, a.dtype.descr)).encode())
    h.update(a.view("u1"))


class FitCache:
    """Each entry contains the candidates before visibility, selection and ranking.

    Pass-specific dependencies include the rows that previous passes claimed.
    Changed selections therefore invalidate only the stages that depend on them.
    """

    def __init__(self, folder: Path, sky: L.Sky, pole, generators):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        backends = ("gpu" if L.D2._gpu_library() is not None else "cpu",
                    "gpu" if L.T_GPU.available() else "cpu")
        h.update(repr((platform.platform(), platform.python_version(), np.__version__, scipy.__version__,
                       L.RULE, L.AS, L.MU, sky.t0, generators, backends)).encode())
        south = Path(L.__file__).parent
        gpu = Path(L.O.__file__)
        for path in (Path(__file__), Path(L.__file__), south / "triples.c",
                     south / "triples_gpu.py", south / "triples_gpu.m", south / "triples_gpu.metal",
                     Path(L.D2.__file__), south / "doublets.c",
                     south / "doublets_gpu.m", south / "doublets_gpu.metal",
                     gpu, gpu.with_suffix(".metal"), gpu.with_suffix(".m")):
            h.update(path.read_bytes())
        for values in (sky.pts, sky.night, sky.first, *L.brightness(sky.d), sky.d.repeats.values > 1,
                       sky.watch.frame, pole, L.MASSES):
            _add_array(h, values)
        self.base = h

    def run(self, stage, inputs, compute):
        h = self.base.copy()
        h.update(stage.encode())
        for values in inputs:
            _add_array(h, values)
        path = self.folder / (stage + ".fits-cache")
        try:
            header, body = path.read_bytes().split(b"\n", 1)
            if header == h.hexdigest().encode() + b" " + hashlib.sha256(body).hexdigest().encode():
                starts, items = json.loads(body)
                return starts, {tuple(r): (chi, distance, np.asarray(state), epoch)
                                for r, chi, distance, state, epoch in items}
        except (FileNotFoundError, ValueError):
            pass

        starts, fits = compute()
        items = [(r, chi, distance, state.tolist(), epoch) for r, (chi, distance, state, epoch) in fits.items()]
        body = json.dumps((starts, items), separators=(",", ":")).encode()
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            pending = Path(tmp) / path.name
            with pending.open("wb") as stream:
                stream.write(h.hexdigest().encode() + b" " + hashlib.sha256(body).hexdigest().encode() + b"\n")
                stream.write(body)
            pending.replace(path)
        return starts, fits
