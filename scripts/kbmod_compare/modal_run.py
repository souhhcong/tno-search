"""Run the KBMOD Colab notebooks on a Modal GPU (fallback when Colab is out of GPU quota).

The notebook runs unchanged. Its working directory /content/tno-search is a persistent
Modal Volume ("tno-search"), so downloads, difference images and results survive between
runs, the same way USE_DRIVE=True does on Colab. KBMOD (same pinned commit) is compiled
into the container image once and cached, so the notebook's Colab install cell is skipped.

    modal run scripts/kbmod_compare/modal_run.py --smoke                # check GPU + KBMOD import (~1 min)
    modal run scripts/kbmod_compare/modal_run.py                        # full notebooks/kbmod_s2_colab.ipynb
    modal run scripts/kbmod_compare/modal_run.py --notebook data/kbmod_compare/kbmod_s2_colab_search.ipynb   # search only (needs a prior full run)
    MODAL_GPU=L4 modal run scripts/kbmod_compare/modal_run.py           # other GPU (T4 default; L4, A10G, A100, ...)
    modal run --detach scripts/kbmod_compare/modal_run.py               # keeps running if the laptop disconnects
    modal run scripts/kbmod_compare/modal_run.py --fetch                # download the last run's output from the volume

Output: data/<notebook>_modal_output.ipynb and data/modal_results/ (copy of results/ on the volume).
Live progress: printed here, or `modal app logs tno-search-kbmod`.
"""
import json
import os
import re
import time

import modal

KBMOD_COMMIT = "2f478b1a213da48e2930d859bd69aab9a9d807cb"  # keep in sync with make_kbmod_notebook.py
GPU = os.environ.get("MODAL_GPU", "T4")
BASE = "/content/tno-search"  # the notebook's working directory when USE_DRIVE=False
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .pip_install("cmake>=3.23", "pybind11>=2.10", "setuptools_scm>=8", "packaging", "wheel")
    .run_commands(
        "git clone -q https://github.com/dirac-institute/kbmod.git /content/kbmod",
        f"cd /content/kbmod && git checkout -q {KBMOD_COMMIT} && git submodule update -q --init --recursive",
        # KBMOD's CMake builds CUDA for CUDA_ARCHITECTURES "all", so no GPU is needed at build time
        "pip install /content/kbmod reproject",
    )
    .pip_install("nbclient", "nbformat", "ipykernel")
    .env({"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
)

app = modal.App("tno-search-kbmod", image=image)
vol = modal.Volume.from_name("tno-search", create_if_missing=True)


def _skip(cell):
    # Colab-only KBMOD build cell; KBMOD is already in the image
    src = "".join(cell.source) if isinstance(cell.source, list) else cell.source
    return "colab-install" in cell.get("metadata", {}).get("tags", []) or "pip install -q /content/kbmod" in src


@app.function(gpu=GPU, cpu=4.0, memory=16384, timeout=6 * 3600, volumes={BASE: vol})
def run_notebook(nb_json: str, name: str) -> dict:
    import nbformat
    from nbclient import NotebookClient

    class StreamingClient(NotebookClient):
        # echo cell output to the Modal log as it arrives (the search cell runs for ~1 h)
        def output(self, outs, msg, display_id, cell_index):
            c = msg.get("content", {})
            if msg["msg_type"] == "stream":
                print(c.get("text", ""), end="", flush=True)
            elif msg["msg_type"] == "error":
                print("\n".join(c.get("traceback", [])), flush=True)
            return super().output(outs, msg, display_id, cell_index)

    os.makedirs(BASE, exist_ok=True)
    nb = nbformat.reads(nb_json, as_version=4)
    out_path = f"{BASE}/{name}_modal_output.ipynb"
    client = StreamingClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": BASE}})
    t0 = time.time()
    error = None
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            if _skip(cell):
                print(f"[modal] cell {i+1}/{len(nb.cells)}: skipped (Colab KBMOD install)", flush=True)
                continue
            print(f"[modal] cell {i+1}/{len(nb.cells)} ({time.time()-t0:.0f}s elapsed)", flush=True)
            try:
                client.execute_cell(cell, i)
            except Exception as e:  # CellExecutionError: keep the partial notebook
                error = f"cell {i+1}: {type(e).__name__}"
                break
            finally:
                nbformat.write(nb, out_path)
                vol.commit()
    print(f"[modal] {'stopped at ' + error if error else 'finished'} after {time.time()-t0:.0f}s", flush=True)
    return {"error": error, **_collect(name)}


def _collect(name):
    files = {}
    nb_path = f"{BASE}/{name}_modal_output.ipynb"
    if os.path.exists(nb_path):
        files["notebook"] = open(nb_path, "rb").read()
    res = {}
    if os.path.isdir(f"{BASE}/results"):
        for f in sorted(os.listdir(f"{BASE}/results")):
            p = f"{BASE}/results/{f}"
            if os.path.isfile(p) and os.path.getsize(p) < 200e6:
                res[f] = open(p, "rb").read()
    files["results"] = res
    return files


@app.function(volumes={BASE: vol}, timeout=600)
def collect(name: str) -> dict:
    return _collect(name)


@app.function(gpu=GPU, timeout=600)
def check_gpu() -> str:
    import subprocess

    import kbmod
    import kbmod.search as ks
    from kbmod.search import StackSearch  # noqa: F401  compiled extension

    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    return (f"{smi}\nkbmod {getattr(kbmod, '__version__', '?')} from {kbmod.__file__}, "
            f"HAS_CUDA={getattr(ks, 'HAS_CUDA', '?')}")


def _save(name, files):
    if files.get("notebook"):
        p = os.path.join(ROOT, "data", "kbmod_compare", f"{name}_modal_output.ipynb")
        open(p, "wb").write(files["notebook"])
        print("wrote", p)
    rdir = os.path.join(ROOT, "data", "kbmod_compare", "modal_results")
    os.makedirs(rdir, exist_ok=True)
    for f, b in files.get("results", {}).items():
        open(os.path.join(rdir, f), "wb").write(b)
    if files.get("results"):
        print(f"wrote {len(files['results'])} result file(s) to {rdir}")


@app.local_entrypoint()
def main(notebook: str = "notebooks/kbmod_s2_colab.ipynb", smoke: bool = False, fetch: bool = False):
    if smoke:
        print(check_gpu.remote())
        return
    name = os.path.splitext(os.path.basename(notebook))[0]
    if fetch:
        _save(name, collect.remote(name))
        return
    path = os.path.join(ROOT, notebook) if not os.path.isabs(notebook) else notebook
    nb_json = open(path).read()
    m = re.search(r'KBMOD_COMMIT = \\"([0-9a-f]+)\\"', nb_json)
    if m and m.group(1) != KBMOD_COMMIT:
        print(f"WARNING: notebook pins KBMOD {m.group(1)[:10]}, image has {KBMOD_COMMIT[:10]}")
    print(f"running {notebook} on Modal ({GPU})")
    out = run_notebook.remote(nb_json, name)
    _save(name, out)
    if out["error"]:
        raise SystemExit(f"notebook failed at {out['error']}; see the output notebook")
