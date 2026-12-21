import time

import numpy as np
from scipy import ndimage
import sys
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "scripts")))
import codepaths; codepaths.add()  # noqa: E401,E402
from v10_prep_gpu import Backend

gpu = Backend()
rng = np.random.default_rng(123)
for sigma in (0.8, 1.019, 0.54, 1.326):
    data = rng.normal(size=(2046, 4094)).astype(np.float32)
    data[::2, ::13] = np.nan
    data[100:300, :] = np.nan
    t = time.perf_counter()
    out = gpu.blur(data, sigma)
    dt = time.perf_counter() - t
    t = time.perf_counter()
    ref = [
        ndimage.gaussian_filter(a, sigma)
        for a in (np.nan_to_num(data), np.isfinite(data).astype(np.float32))
    ]
    print(
        sigma,
        "metal",
        dt,
        "cpu",
        time.perf_counter() - t,
        [(int((x != y).sum()), float(abs(x - y).max())) for x, y in zip(out, ref)],
        flush=True,
    )
    for x, y in zip(out, ref, strict=True):
        np.testing.assert_array_equal(x, y)
cube = rng.normal(size=(8, 1200, 1000)).astype(np.float32)
cube[::2, ::2] = np.nan
cube[:, 0] = np.nan
np.testing.assert_array_equal(gpu.template(cube), np.nanmedian(cube, axis=0))
print("template OK")
for shape in [(4094, 2046), (4096, 2048)]:
    p = rng.normal(size=(shape[0] // 128, shape[1] // 128)).astype(np.float32)
    a = gpu.zoom(p, shape)
    b = ndimage.zoom(p, np.array(shape) / p.shape, order=1)
    np.testing.assert_array_equal(a, b)
    print("zoom", shape, (a != b).sum(), abs(a - b).max())
coords = [rng.uniform(-1, n, size=(1800, 1600)).astype(np.float32) for n in data.shape]
for v, a in zip(out, gpu.sample(*out, coords), strict=True):
    b = ndimage.map_coordinates(v, coords, order=1)
    np.testing.assert_array_equal(a, b)
    print("resample", (a != b).sum(), abs(a - b).max())
for offset in (0, 450, 1e4):
    c = (data + offset).T.copy()
    c[:128, :128] = np.nan
    c[-500:] = 12
    t = time.perf_counter()
    a = gpu.blocks(c)
    dt = time.perf_counter() - t
    t = time.perf_counter()
    h, w = c.shape[0] // 128, c.shape[1] // 128
    b = np.nanmedian(
        c[: h * 128, : w * 128]
        .reshape(h, 128, w, 128)
        .transpose(0, 2, 1, 3)
        .reshape(h, w, -1),
        axis=2,
    )
    print("blocks", dt, time.perf_counter() - t)
    np.testing.assert_array_equal(a, b)

y = np.linspace(0, 24, 799)
x = np.linspace(0, 31, 1113)
v, u = rng.normal(size=(2, 25, 32))
idx = np.array(np.meshgrid(y, x, indexing="ij"), dtype=np.float32)
for ref, got in zip((v, u), gpu.mesh(v, u, y, x), strict=True):
    np.testing.assert_array_equal(
        got, ndimage.map_coordinates(ref, idx, order=1, output=np.float32)
    )
print("mesh OK")
