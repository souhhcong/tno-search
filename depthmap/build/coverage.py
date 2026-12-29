"""Digitise approximate footprints only. Run with the parent project's Python and Poppler."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from matplotlib.path import Path as Polygon
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from app import healpix, raster


def images(pdf, page):
    with tempfile.TemporaryDirectory() as folder:
        prefix = Path(folder) / "panel"
        subprocess.run(["pdfimages", "-f", str(page), "-l", str(page), "-png", pdf, prefix], check=True)
        return [np.asarray(Image.open(path).convert("RGB")) for path in sorted(Path(folder).glob("panel*.png"))]


def mollweide(ra, dec):
    theta = np.radians(dec)
    target = np.pi * np.sin(theta)
    for _ in range(12):
        theta -= (2 * theta + np.sin(2 * theta) - target) / (2 + 2 * np.cos(2 * theta))
    return (180 - (ra + 180) % 360) / 180 * np.cos(theta), np.sin(theta)


def orbitsift(pdf, x, y):
    # Fig. 1. The blue contour and the exposure mask have different vertical crops.
    layers = images(pdf, 4)
    edge = (layers[2][:, :, 0] < 120) & (layers[3][:, :, 0] > 20)
    observed = np.zeros_like(edge)
    observed[135:] = layers[5][:, :, 0] > 100
    # Keep the continuous interior. Small isolated islands are ambiguous in the figure.
    labels, _ = ndimage.label(observed & ~edge)
    interior = labels == (1 + np.bincount(labels.ravel())[1:].argmax())
    inside = interior | (ndimage.binary_dilation(interior, iterations=2) & edge & observed)
    i, j = np.floor(720 * (1 + x)).astype(int), np.floor(310 - 360 * y).astype(int)
    return (j >= 0) & inside[j.clip(0), i.clip(0, 1439)]


def panstarrs(pdf, x, y):
    # Fig. 1. Ignore the zero-exposure end of the scale, graticule and saturated Medium Deep fields.
    rgb = images(pdf, 4)[0]
    red, green, blue = rgb.transpose(2, 0, 1)
    usable = (green > 66) & (blue > 50)
    inside = ndimage.median_filter(usable.astype(np.uint8), size=5).astype(bool)
    return inside[np.floor(235 - 203 * y).astype(int), np.floor(425 + 406 * x).astype(int)]


def tess(pdf, ra, dec):
    # Fig. 3a. Some CCD polygons are split at ecliptic longitude zero.
    svg = subprocess.check_output(["pdftocairo", "-svg", "-f", "8", "-l", "8", pdf, "-"], text=True)
    paths = re.findall(r'<path [^>]*fill-opacity="0.1" d="([^"]+)"', svg)
    assert len(paths) == 584
    a, d = np.radians(ra), np.radians(dec)
    eps = np.radians(23.439291)
    lon = np.arctan2(np.sin(a)*np.cos(eps) + np.tan(d)*np.sin(eps), np.cos(a))
    lat = np.arcsin(np.sin(d)*np.cos(eps) - np.cos(d)*np.sin(eps)*np.sin(a))
    x = 91.839844 + np.degrees(lon) % 360 * 424.191406 / 360
    y = 151.730469 - np.degrees(lat) * 424.191406 / 360
    inside = np.zeros(len(ra), bool)
    for path in paths:
        vertices = np.array(re.findall(r'[-\d.]+', path), float).reshape(-1, 2)
        left, top = vertices.min(0)
        right, bottom = vertices.max(0)
        idx = np.flatnonzero((x >= left) & (x <= right) & (y >= top) & (y <= bottom))
        inside[idx] |= Polygon(vertices).contains_points(np.stack((x[idx], y[idx]), axis=1))
    return inside


def main(folder):
    ra, dec = healpix.pix2ang(raster.NSIDE, np.arange(raster.NPIX))
    x, y = mollweide(ra, dec)
    masks = dict(orbitsift=orbitsift(folder / "orbit.pdf", x, y),
                 tess=tess(folder / "tess.pdf", ra, dec),
                 ps1holman=panstarrs(folder / "ps1.pdf", x, y))
    for key, mask in masks.items():
        print(key, round(mask.mean()*41252.96), "deg²")
    np.savez_compressed(HERE.parent / "data/coverage.npz", **masks)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
