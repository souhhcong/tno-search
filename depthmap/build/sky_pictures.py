"""Still pictures of the live map for posts: python build/sky_pictures.py FOLDER (needs matplotlib)."""
import re
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parents[1]))
from app import healpix

SITE = "https://tno-depth.web.app"
RAMP = re.search(r"--ramp:([^;}]+)", (Path(__file__).parents[1] / "static/style.css").read_text()).group(1)
THEMES = dict(light=dict(page="#ffffff", ink="#191919", ink2="#5f5f5f", none="#e2e2e0", ecliptic="#b4470d"),
              dark=dict(page="#0d1117", ink="#efefef", ink2="#a6a6a6", none="#262a31", ecliptic="#f18a59"))
PICTURES = dict(depth=("layer=depth95&au=45", "Faintest r magnitude searched (95% of best), objects at 45 au", [18, 19, 20, 21, 22, 23, 24, 25], "{}"),
                found=("layer=found&mag=23&au=45", "Objects of r = 23 at 45 au already found", [0, 25, 50, 75, 100], "{}%"))


def project(ra, dec):
    """Mollweide, RA 0 in the middle and increasing to the left, as on the site."""
    lon, lat = np.radians((np.asarray(ra) + 180) % 360 - 180), np.radians(dec)
    t = lat.copy()
    for _ in range(60):
        t = t - (2 * t + np.sin(2 * t) - np.pi * np.sin(lat)) / np.maximum(2 + 2 * np.cos(2 * t), 1e-9)
    return -2 / np.pi * lon * np.cos(t), np.sin(t)


def values(query, wide):
    x, y = np.meshgrid(np.linspace(-2, 2, wide), np.linspace(1, -1, wide // 2))
    inside = x**2 / 4 + y**2 < 1
    t = np.arcsin(y[inside])
    dec = np.degrees(np.arcsin(np.clip((2 * t + np.sin(2 * t)) / np.pi, -1, 1)))
    ra = np.degrees(-np.pi * x[inside] / (2 * np.cos(t))) % 360
    sky = np.frombuffer(urllib.request.urlopen(f"{SITE}/api/v1/map?{query}", timeout=60).read(), np.uint8)
    picture = np.full(x.shape, np.nan)
    byte = sky[healpix.ang2pix(128, ra, dec)].astype(float)
    picture[inside] = np.where(byte == 0, np.nan, 17 + (byte - 1) / 20 if "depth" in query else byte)
    return picture, inside


def draw(name, theme, file, preview=False):
    """`preview` is the 1200 x 630 card that chats show under a link: larger words, no grid labels."""
    query, label, ticks, form = PICTURES[name]
    c = THEMES[theme]
    picture, inside = values(query, 3200)
    fig = plt.figure(figsize=(6, 3.15) if preview else (8, 4.75), facecolor=c["page"])
    ax = fig.add_axes([.01, .23, .98, .75] if preview else [.01, .15, .98, .84], frameon=False, xticks=[], yticks=[], xlim=(-2.02, 2.02), ylim=(-1.01, 1.01), aspect="equal")
    where = dict(extent=(-2, 2, -1, 1), interpolation="antialiased")
    ax.imshow(np.where(inside, 1., np.nan), cmap=LinearSegmentedColormap.from_list("none", [c["none"]] * 2), **where)
    shown = ax.imshow(picture, cmap=LinearSegmentedColormap.from_list("ramp", RAMP.split(",")), vmin=ticks[0], vmax=ticks[-1], **where)
    for dec in (-60, -30, 0, 30, 60):
        ax.plot(*project(np.linspace(180, 540.001, 400)[1:-1], np.full(398, float(dec))), ",", color=c["ink"], alpha=.35)
    lam = np.radians(np.linspace(0, 360, 1500))
    ra, dec = np.degrees(np.arctan2(np.sin(lam) * np.cos(np.radians(23.4393)), np.cos(lam))), np.degrees(np.arcsin(np.sin(lam) * np.sin(np.radians(23.4393))))
    x, y = project(ra, dec)
    order = np.argsort(x)
    ax.plot(x[order], y[order], color=c["page"], lw=3, alpha=.7)
    ax.plot(x[order], y[order], color=c["ecliptic"], lw=1.4)
    halo = [matplotlib.patheffects.withStroke(linewidth=3, foreground=c["page"])]
    ax.text(*project(118., 27.), "Ecliptic", color=c["ecliptic"], fontsize=10, ha="center", path_effects=halo)
    ax.text(*project(35., -38.), "DES", color="#191919", fontsize=13, ha="center")
    for ra in () if preview else (120, 60, 0, 300, 240):
        ax.text(*project(float(ra), 1.5), f"{ra}°", color=c["ink"], fontsize=9, ha="center", path_effects=halo)
    bar = fig.add_axes([.1, .1, .8, .035] if preview else [.2, .085, .6, .028])
    fig.colorbar(shown, cax=bar, orientation="horizontal", ticks=ticks)
    bar.set_xticklabels([form.format(t) + ("+" if name == "depth" and t == ticks[-1] else "") for t in ticks])
    bar.tick_params(length=0, colors=c["ink2"], labelsize=12 if preview else 10)
    bar.set_title("Faintest r magnitude searched for TNOs at 45 au" if preview else label, color=c["ink"], fontsize=13 if preview else 11, pad=5)
    for edge in bar.spines.values():
        edge.set_visible(False)
    fig.savefig(file, dpi=200, facecolor=c["page"])
    plt.close(fig)


if __name__ == "__main__":
    for name in PICTURES:
        for theme in THEMES:
            draw(name, theme, Path(sys.argv[1]) / f"{name}-{theme}.png")
    draw("depth", "dark", Path(sys.argv[1]) / "preview.png", preview=True)
