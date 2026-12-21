# tno-search

Search for faint, distant solar-system objects in public [DECam](https://noirlab.edu/public/programs/ctio/victor-blanco-4m-telescope/decam/) images.

An object beyond about 180 AU is usually too faint to see in one exposure. This code subtracts the fixed sky, shifts
each night's image along thousands of possible paths, and adds them up. An object that follows one of those paths
stands out in the sum.

Working on the project? See the [current status and task guide](docs/status.md).

This is experimental research code. Anything it reports is an unconfirmed detection and needs independent checks.

## What is here

[Run the checks and prepare an experiment](scripts/README.md). The multi-season detector includes a radial-motion model, gravity-based simulations and a harness for paired validation and evaluation.

| Path | Contents |
|---|---|
| `scripts/common/` | Image preparation, simulation, cache and shared V9 and V10 code |
| `scripts/decam_multi_season/` | Multi-season detectors, GPU kernels, benchmarks and the validation harness |
| `scripts/decam_single_season/` | Single-season searches, cross-season follow-up and earlier versions |
| `scripts/planet_x2/` and `scripts/x2_shortstack/` | Field selection, image fetching and short-stack searches for Planet X2 |
| `scripts/rubin/` | Prototype alert linking and orbit tests |
| `scripts/kbmod_compare/` and `notebooks/` | KBMOD comparison tools |
| `scripts/attic/` | Earlier searches retained for reference |
| `docs/` | Status, experiment records and research notes |

## What is not here

- **Images, catalogues and results.** Scripts read and write a local `data/` folder. Some expect files made by earlier
  steps, so not everything runs from a fresh copy.
- **Unconfirmed candidates.** Candidate lists and image cutouts are kept out of the repository.

## Setup

Developed with Python 3.14 on an Apple M5 Mac. The GPU code needs macOS with Metal and the Xcode command line tools.
The C code needs a C compiler.

```sh
uv venv --python 3.14
uv pip install numpy scipy astropy requests reproject pandas pyvo astropy-healpix h5py pillow
.venv/bin/python -B scripts/check.py
```

The quick suite runs on CPU. Some checks require external data and skip on a fresh checkout. Two checks in `test_rules` fail there, because they
need local agent hooks (`.agents/`) that are not in the repository. Use `scripts/check.py --gpu` on a configured Metal host.

Run scripts from the project root. Most explain their use in the first lines of the file.

## Data sources

The code downloads from the [NOIRLab Astro Data Archive](https://astroarchive.noirlab.edu/),
[Astro Data Lab](https://datalab.noirlab.edu/), [SkyBoT](https://ssp.imcce.fr/webservices/skybot/),
[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/), [Gaia](https://gea.esac.esa.int/archive/) and the
[DES Y6 TNO catalogue](https://github.com/bernardinelli/des_tno_catalog). Please follow their terms and credit them.

## Licence

The code is under the [MIT licence](LICENSE). Data downloaded from the sources above keeps its own terms.
