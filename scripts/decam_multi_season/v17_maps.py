"""Hand nightly maps from the builder to the v17_fast search without extra copies.

np.load on a saved npz reads each member through zipfile: a CRC pass, a bytes copy, then the array, and
validate_v17._load_layers_from_paths copies that array once more. read_npz reads the stored (uncompressed)
.npy members straight into their final arrays with one readinto, or maps them read-only from the page cache.
The bytes are the same either way. Compressed members, object arrays and anything unexpected fall back to np.load.
"""
from __future__ import annotations

import gc
import struct
import zipfile
from pathlib import Path

import numpy as np

from decam_multi_season.v13_multiseason import SeasonLayer, _season_id_from_mjd

_LOCAL = struct.Struct("<4s5H3L2H")  # zip local file header, 30 bytes


def _member(f, info: zipfile.ZipInfo) -> tuple[int, tuple, bool, np.dtype] | None:
    """Offset of the array data, shape, Fortran order and dtype of one stored .npy member."""
    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 0x1:
        return None
    f.seek(info.header_offset)
    sig, *_, n_name, n_extra = _LOCAL.unpack(f.read(_LOCAL.size))
    if sig != b"PK\x03\x04":
        return None
    start = info.header_offset + _LOCAL.size + n_name + n_extra
    f.seek(start)
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
    else:
        return None
    offset = f.tell()
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if dtype.hasobject or offset - start + nbytes != info.file_size:
        return None
    return offset, shape, fortran, dtype


def read_npz(path: str | Path, mmap: bool = False) -> dict[str, np.ndarray]:
    """Every array of an npz written by np.savez, byte for byte as np.load gives it."""
    path = str(path)
    out: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if i.filename.endswith(".npy")]
    with open(path, "rb", buffering=0) as f:
        for info in infos:
            name = info.filename[:-4]
            found = _member(f, info)
            if found is None:
                with np.load(path, allow_pickle=False) as z:
                    out[name] = z[name]
                continue
            offset, shape, fortran, dtype = found
            order = "F" if fortran else "C"
            if mmap and np.prod(shape) > 0:
                out[name] = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order=order)
                continue
            arr = np.empty(shape, dtype=dtype, order=order)
            view = memoryview(arr.reshape(-1, order="A")).cast("B")
            f.seek(offset)
            got = 0
            while got < len(view):
                n = f.readinto(view[got:])
                if not n:
                    raise OSError(f"{path}: {name} is truncated")
                got += n
            out[name] = arr
    return out


def load_layers(paths: dict[str, Path], names: list[str], mmap: bool = False) -> list[SeasonLayer]:
    """Same SeasonLayers as validate_v17._load_layers_from_paths, without the second copy of every map."""
    layers = []
    for name in names:
        z = read_npz(paths[name], mmap=mmap)
        mjd = np.array(z["mjd"])
        layers.append(SeasonLayer(name=name, mjd=mjd, psi=z["psi"], phi=z["phi"], origin_e=0.0, origin_n=0.0,
                                  pix=float(z["pix"]), season_ids=_season_id_from_mjd(mjd)))
    return layers


def unlink_maps(paths: dict[str, Path]) -> None:
    """validate_v17._unlink_npz without its one-second pause."""
    for p in paths.values():
        if p.is_file():
            p.unlink()
    gc.collect()
