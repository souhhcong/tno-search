"""Metal temporal median on separate exposure arrays for the fast map worker."""
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def check(code):
    if code:
        raise RuntimeError(f"Metal template failed ({code})")


class Template:
    def __init__(self):
        src = Path(__file__).with_suffix(".m")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "template.dylib"
            subprocess.run(["cc", "-O3", "-dynamiclib", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation",
                            str(src), "-o", str(out)], check=True)
            self.lib = ct.CDLL(str(out))
        self.lib.template_open.argtypes = [ct.c_char_p]
        self.lib.template_run.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_uint,
                                          np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")]
        check(self.lib.template_open(src.with_suffix(".metal").read_bytes()))

    def __call__(self, images):
        if not 1 <= len(images) <= 32:
            raise ValueError("expected 1 to 32 exposures")
        first = images[0]
        if first.ndim != 2 or not 0 < first.size < 2**32 or any(
            a.shape != first.shape or a.dtype != np.float32 or not a.flags.c_contiguous for a in images
        ):
            raise ValueError("incompatible exposure arrays")
        out = np.empty(first.shape, np.float32)
        table = (ct.c_void_p * len(images))(*(a.ctypes.data for a in images))
        check(self.lib.template_run(table, first.size, len(images), out))
        return out


def stage_template(entry: Path) -> Path:
    """Specialize only the staged worker copy, preserving the original driver for retries."""
    source = entry.read_text()
    block_8 = '''        cube = np.stack([x["img"] for x in bx])
        tmpl = prep.template(cube) if prep else np.nanmedian(cube, axis=0)
        del cube'''
    block_4 = '''    cube = np.stack([x["img"] for x in bx])
    tmpl = prep.template(cube) if prep else np.nanmedian(cube, axis=0)
    del cube'''
    if source.count(block_8) == 1:
        block, repl = block_8, '        tmpl = prep.template_images([x["img"] for x in bx])'
    elif source.count(block_4) == 1:
        block, repl = block_4, '    tmpl = prep.template_images([x["img"] for x in bx])'
    else:
        raise ValueError("unexpected staged template code")
    fast = entry.with_name("s2_process_fast.py")
    fast.write_text(source.replace(block, repl))
    return fast
