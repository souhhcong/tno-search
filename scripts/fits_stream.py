"""Streaming FITS HDU extractor for early-stop whole-exposure downloads."""

import hashlib
import math
import os
import threading
from pathlib import Path

BLOCK = 2880
CARD = 80
END_PREFIX = b"END     "


class StreamCancelled(Exception):
    """Raised when a hedged streaming download is cancelled after a peer finishes."""


class _ChunkReader:
    def __init__(self, chunks, cancel=None, on_bytes=None, hasher=None):
        self._iter = iter(chunks)
        self._cancel = cancel
        self._on_bytes = on_bytes
        self._hasher = hasher
        self._buf = bytearray()
        self._pos = 0
        self.bytes_read = 0

    def _note(self, n):
        self.bytes_read += n
        if self._on_bytes is not None:
            self._on_bytes(self.bytes_read)

    def _next_chunk(self):
        if self._cancel is not None and self._cancel.is_set():
            raise StreamCancelled()
        chunk = next(self._iter)
        if chunk:
            if self._hasher is not None:
                self._hasher.update(chunk)
            self._note(len(chunk))
        return chunk

    def _fill(self, need):
        while len(self._buf) - self._pos < need:
            if self._pos:
                del self._buf[: self._pos]
                self._pos = 0
            try:
                chunk = self._next_chunk()
            except StopIteration:
                raise ValueError("truncated FITS stream") from None
            if chunk:
                self._buf.extend(chunk)

    def drain(self):
        """Consume remaining chunks to EOF so streaming checksums cover the full file."""
        self._buf.clear()
        self._pos = 0
        while True:
            try:
                self._next_chunk()
            except StopIteration:
                return

    def read_exact(self, n):
        if n == 0:
            return b""
        self._fill(n)
        out = bytes(self._buf[self._pos : self._pos + n])
        self._pos += n
        return out

    def skip_exact(self, n):
        left = n
        while left > 0:
            avail = len(self._buf) - self._pos
            if avail > 0:
                take = min(avail, left)
                self._pos += take
                left -= take
            else:
                self._buf.clear()
                self._pos = 0
                try:
                    chunk = self._next_chunk()
                except StopIteration:
                    raise ValueError("truncated FITS stream") from None
                if chunk:
                    if len(chunk) <= left:
                        left -= len(chunk)
                    else:
                        self._buf.extend(chunk)
                        self._pos = left
                        left = 0

    def copy_exact(self, n, fh):
        left = n
        while left > 0:
            avail = len(self._buf) - self._pos
            if avail > 0:
                take = min(avail, left)
                fh.write(memoryview(self._buf)[self._pos : self._pos + take])
                self._pos += take
                left -= take
            else:
                self._buf.clear()
                self._pos = 0
                try:
                    chunk = self._next_chunk()
                except StopIteration:
                    raise ValueError("truncated FITS stream") from None
                if chunk:
                    if len(chunk) <= left:
                        fh.write(chunk)
                        left -= len(chunk)
                    else:
                        fh.write(memoryview(chunk)[:left])
                        self._buf.extend(chunk)
                        self._pos = left
                        left = 0


def _parse_int(card):
    raw = card[10:].split(b"/", 1)[0].strip()
    return int(raw)


def _parse_str(card):
    body = card[10:]
    first = body.find(b"'")
    if first < 0:
        return ""
    second = body.find(b"'", first + 1)
    if second < 0:
        return ""
    return body[first + 1 : second].decode("ascii", errors="ignore").rstrip()


def read_header(reader):
    """Read 2880-byte FITS header blocks until an END card at an 80-byte boundary."""
    blocks = []
    meta = {"PCOUNT": 0, "GCOUNT": 1}
    while True:
        block = reader.read_exact(BLOCK)
        blocks.append(block)
        done = False
        for j in range(0, BLOCK, CARD):
            card = block[j : j + CARD]
            if card[:8] == END_PREFIX:
                done = True
                break
            if card[8:10] != b"= ":
                continue
            key = card[:8].strip().decode("ascii", errors="ignore")
            if key in ("BITPIX", "NAXIS", "PCOUNT", "GCOUNT") or (
                key.startswith("NAXIS") and key[5:].isdigit()
            ):
                meta[key] = _parse_int(card)
            elif key == "EXTNAME":
                meta[key] = _parse_str(card)
        if done:
            break
    if "BITPIX" not in meta or "NAXIS" not in meta:
        raise ValueError("missing BITPIX or NAXIS in FITS header")
    return b"".join(blocks), meta


def data_span(meta):
    """Exact 2880-byte padded data section length per FITS Standard §4.4.1."""
    naxis = meta["NAXIS"]
    if naxis == 0:
        return 0
    prod = math.prod(meta[f"NAXIS{k}"] for k in range(1, naxis + 1))
    raw_bytes = (abs(meta["BITPIX"]) // 8) * meta.get("GCOUNT", 1) * (
        meta.get("PCOUNT", 0) + prod
    )
    return ((raw_bytes + BLOCK - 1) // BLOCK) * BLOCK


def should_stream(kind, want, max_extra=2, min_ccds=8, max_ratio=2.5):
    """True when direct whole-file streaming beats server-side ?hdus= extraction."""
    if not want:
        return False
    if kind == "dqm":
        return len(want) >= min_ccds
    if kind != "img":
        return False
    max_hdu = max(int(i) for i, _ in want)
    return (max_hdu - len(want)) <= max_extra or (
        len(want) >= min_ccds and max_hdu <= len(want) * max_ratio
    )


def extract_stream(
    chunks,
    want,
    path_for,
    cancel=None,
    on_bytes=None,
    expected_md5=None,
    verify_full=False,
):
    """Stream a multi-extension FITS file, writing only wanted HDUs.

    When verify_full and expected_md5 are set, drains to EOF, checks the full
    archive MD5 checksum, and only commits staged .part files after verification.
    """
    remaining = {int(i): ext for i, ext in want}
    if not remaining:
        return 0
    hasher = hashlib.md5() if (verify_full and expected_md5) else None
    reader = _ChunkReader(chunks, cancel=cancel, on_bytes=on_bytes, hasher=hasher)
    primary_hdr, meta0 = read_header(reader)
    span0 = data_span(meta0)
    primary = primary_hdr + (reader.read_exact(span0) if span0 else b"")

    staged = []
    idx = 1
    try:
        while remaining:
            hdr, meta = read_header(reader)
            span = data_span(meta)
            if idx in remaining:
                expected = remaining[idx]
                actual = meta.get("EXTNAME")
                if actual != expected:
                    raise ValueError(
                        f"HDU {idx} EXTNAME mismatch: expected {expected!r}, got {actual!r}"
                    )
                out = Path(path_for(expected))
                part = out.with_name(f"{out.name}.{threading.get_ident()}.part")
                try:
                    with part.open("wb") as fh:
                        fh.write(primary)
                        fh.write(hdr)
                        reader.copy_exact(span, fh)
                    if hasher is not None:
                        staged.append((part, out))
                    else:
                        os.replace(part, out)
                except BaseException:
                    part.unlink(missing_ok=True)
                    raise
                del remaining[idx]
            else:
                reader.skip_exact(span)
            idx += 1
        if hasher is not None:
            reader.drain()
            actual_md5 = hasher.hexdigest().lower()
            if actual_md5 != expected_md5.lower():
                raise ValueError(
                    f"MD5 mismatch: expected {expected_md5}, got {actual_md5}"
                )
            for part, out in staged:
                os.replace(part, out)
            staged.clear()
    except BaseException:
        for part, _ in staged:
            part.unlink(missing_ok=True)
        raise
    return reader.bytes_read
