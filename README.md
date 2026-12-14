# tno-search

Search for faint, distant solar-system objects in public [DECam](https://noirlab.edu/public/programs/ctio/victor-blanco-4m-telescope/decam/) images.

An object beyond about 180 AU is usually too faint to see in one exposure. This code subtracts the fixed sky, shifts
each night's image along thousands of possible paths, and adds them up. An object that follows one of those paths
stands out in the sum.

This is experimental research code. Anything it reports is an unconfirmed detection and needs independent checks.

## What is here

| Path | What it does |
|---|---|
| `scripts/v9/code/` | The base pipeline: difference images, nightly maps, shift-and-stack search, simulated objects |
| `scripts/v10_*`, `scripts/field_search.py` | Faster preparation and search on Apple GPUs (Metal), and whole-field runs |
| `scripts/bench/v13_*`, `scripts/bench/v17_*` | Search across several years of images at once |
| `scripts/bench/` | Tests with simulated objects: false-alarm control, recovery rates and depth |
| `scripts/cross_*` | Follow a detection into images from other years |
| `scripts/known_*`, `scripts/validation_*` | Tests on already known objects |
| `scripts/rubin_*` | Link single detections from Rubin alerts into orbits (prototype) |
| `scripts/plane_*` | Single-image search near the Milky Way |
| `scripts/ztf_*`, `scripts/itf_*`, `scripts/recovery_plan.py` | Single-night search in ZTF images, and checks of its two unconfirmed candidates |
| `scripts/search.py`, `vet.py`, `deep.py` | Catalogue search in NSC DR2 |
| `scripts/v2/` to `scripts/v8/` | Earlier experiments, kept for reference |
| `notebooks/` | A [KBMOD](https://github.com/dirac-institute/kbmod) version for Google Colab |

## What is not here

- **Images, catalogues and results.** Scripts read and write a local `data/` folder. Some expect files made by earlier
  steps, so not everything runs from a fresh copy.
- **The table of measured object colours.** `color_mode="kbo"` in `scripts/bench/orbits.py` needs
  `scripts/bench/kbo_colors.json`. The error message says how to make it from a published catalogue.

## Setup

Developed with Python 3.14 on an Apple M5 Mac. The GPU code needs macOS with Metal and the Xcode command line tools.
The C code needs a C compiler.

```sh
python -m venv .venv
.venv/bin/pip install numpy scipy astropy requests reproject pandas pyvo astropy-healpix h5py pillow
.venv/bin/python -B -m unittest discover -s scripts
```

Tests that need local images are skipped or fail without them.

Run scripts from the project root. Most explain their use in the first lines of the file.

## Data sources

The code downloads from the [NOIRLab Astro Data Archive](https://astroarchive.noirlab.edu/),
[Astro Data Lab](https://datalab.noirlab.edu/), [SkyBoT](https://ssp.imcce.fr/webservices/skybot/),
[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/), [Gaia](https://gea.esac.esa.int/archive/) and the
[DES Y6 TNO catalogue](https://github.com/bernardinelli/des_tno_catalog). Please follow their terms and credit them.

## Licence

The code is under the [MIT licence](LICENSE). Data downloaded from the sources above keeps its own terms.
