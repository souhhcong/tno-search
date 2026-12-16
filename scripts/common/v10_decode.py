"""Decode a cached DECam CCD and its mask natively, without holding the GIL.

Astropy decodes these files one row per Python call, so worker threads queue
behind each other. This handles only the archive's layout (Rice image and PLIO
mask, one tile per row). Decoder.read returns None for anything else and the
caller then uses astropy.
"""

import ctypes as ct
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

IMAGE = dict(
    XTENSION="BINTABLE",
    BITPIX=8,
    NAXIS=2,
    NAXIS1=24,
    GCOUNT=1,
    TFIELDS=3,
    TTYPE1="COMPRESSED_DATA",
    TTYPE2="ZSCALE",
    TTYPE3="ZZERO",
    TFORM2="1D",
    TFORM3="1D",
    ZIMAGE=True,
    ZCMPTYPE="RICE_1",
    ZBITPIX=-32,
    ZNAXIS=2,
    ZTILE2=1,
    ZQUANTIZ="SUBTRACTIVE_DITHER_1",
    ZNAME1="BLOCKSIZE",
    ZNAME2="BYTEPIX",
    ZVAL2=4,
)
MASK = dict(
    XTENSION="BINTABLE",
    BITPIX=8,
    NAXIS=2,
    NAXIS1=8,
    GCOUNT=1,
    TFIELDS=1,
    TTYPE1="COMPRESSED_DATA",
    ZIMAGE=True,
    ZCMPTYPE="PLIO_1",
    ZBITPIX=32,
    ZNAXIS=2,
    ZTILE2=1,
)
# These would change pixel values in ways the native path does not implement.
UNSUPPORTED = ("BSCALE", "BZERO", "BLANK", "ZBLANK", "ZSCALE", "ZZERO", "ZMASKCMP")
UNSUPPORTED += tuple(f"{k}{i}" for k in ("TSCAL", "TZERO", "TNULL") for i in (1, 2, 3))


class Unsupported(ValueError):
    pass


def value(card):
    text = card[10:].lstrip()
    if text[:1] == b"'":
        return text[1:].split(b"'")[0].rstrip().decode("ascii", "replace")
    text = text.split(b"/")[0].strip()
    if text in (b"T", b"F"):
        return text == b"T"
    try:
        return int(text)
    except ValueError:
        return text


def header(buf, start):
    """Cards of one header unit and the offset of the data after it."""
    cards = {}
    for at in range(start, len(buf) - 79, 80):
        key = buf[at : at + 8].rstrip()
        if key == b"END":
            return cards, start + -(-(at + 80 - start) // 2880) * 2880
        if buf[at + 8 : at + 10] == b"= ":
            cards[key.decode("ascii", "replace")] = buf[at : at + 80]
    raise Unsupported("no END card")


def tiles(path, layout, kind):
    buf = Path(path).read_bytes()
    primary, at = header(buf, 0)
    if value(primary.get("NAXIS", b"")) != 0:
        raise Unsupported("primary data")
    cards, at = header(buf, at)

    def get(key):
        return value(cards[key]) if key in cards else None

    if any(get(k) != v for k, v in layout.items()) or any(
        k in cards for k in UNSUPPORTED
    ):
        raise Unsupported("layout")
    nx, ny, rows, heap = [get(k) for k in ("ZNAXIS1", "ZNAXIS2", "NAXIS2", "PCOUNT")]
    if not all(type(v) is int and v > 0 for v in (nx, ny, rows, heap)):
        raise Unsupported("dimensions")
    size = layout["NAXIS1"] * ny
    form = get("TFORM1")
    if (
        rows != ny
        or get("ZTILE1") != nx
        or not isinstance(form, str)
        or not form.startswith((kind, "1" + kind))
        or get("THEAP") not in (None, size)
        or at + size + heap > len(buf)
    ):
        raise Unsupported("tiles")
    table = np.frombuffer(buf, np.uint8, size, at)
    return (ny, nx), table, np.frombuffer(buf, np.uint8, heap, at + size), get


class Decoder:
    def __init__(self):
        src = Path(__file__).with_suffix(".c")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "decode.dylib"
            subprocess.run(
                [
                    "cc",
                    "-O3",
                    "-ffp-contract=off",
                    "-shared",
                    "-fPIC",
                    str(src),
                    "-o",
                    str(out),
                    "-lm",
                ],
                check=True,
            )
            lib = self.lib = ct.CDLL(str(out))
        p, n = ct.c_void_p, ct.c_int64
        lib.decode_ccd.argtypes = [p, p, n, p, p, n, ct.c_int, ct.c_int, ct.c_int, n, p]
        lib.decode_window.argtypes = [p, p, n, p, p, n, *[ct.c_int] * 3, n]
        lib.decode_window.argtypes += [*[ct.c_int] * 4, p]
        if lib.decode_setup():
            raise RuntimeError("dither sequence")

    def open(self, image, mask=None):
        """Shape and a window decoder for a CCD, or None if astropy should read it.

        The decoder takes (x0, x1, y0, y1) and the address of a packed float32
        window. It returns whether the rows were valid.
        """
        try:
            shape, table, heap, get = tiles(image, IMAGE, "PB")
            block, dither = get("ZVAL1"), get("ZDITHER0")
            if not all(type(v) is int and v > 0 for v in (block, dither)):
                raise Unsupported("compression settings")
            flags = (None, None, 0)
            keep = None
            if mask and os.path.exists(mask):
                mshape, mtable, mheap, _ = tiles(mask, MASK, "PI")
                if mshape != shape:
                    raise Unsupported("mask shape")
                flags = (mtable.ctypes.data, mheap.ctypes.data, mheap.size)
                keep = mtable, mheap
        except Unsupported:
            return None
        ny, nx = shape

        def decode(window, address, _keep=keep):
            return not self.lib.decode_window(
                table.ctypes.data,
                heap.ctypes.data,
                heap.size,
                *flags,
                nx,
                ny,
                block,
                dither,
                *window,
                address,
            )

        return shape, decode

    def read(self, image, mask=None):
        """Masked float32 pixels, or None if astropy should read this CCD."""
        found = self.open(image, mask)
        if found is None:
            return None
        shape, decode = found
        out = np.empty(shape, np.float32)
        return out if decode((0, shape[1], 0, shape[0]), out.ctypes.data) else None
