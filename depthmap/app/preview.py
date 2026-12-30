"""The card that chats and social sites show under a link: its words and its picture, for the view the link opens."""
import html, io, re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import healpix
from .curves import AU

SITE = "https://tno-depth.web.app"
RAMP = re.search(r"--ramp:([^;}]+)", (Path(__file__).parents[1] / "static/style.css").read_text()).group(1).split(",")
PAGE, INK, INK2, NONE, ECLIPTIC = "#0d1117", "#efefef", "#a6a6a6", "#262a31", "#f18a59"
WIDE, HIGH, FINE = 1200, 630, 2             # drawn FINE times larger, then reduced for smooth edges
CENTRE, RADIUS = (600, 248), 234            # of the sky ellipse, which is 4 radii wide and 2 high
BAR = (120, 545, 1080, 567)
DEPTH = (18, 25)                            # magnitudes at the ends of the colour bar, as on the page
NAMES = {45: "Kuiper belt", 600: "Planet Nine"}


def number(text, low, high):
    """The number in a link, or None if it is missing, malformed or out of range."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if low <= value <= high else None


@dataclass(frozen=True)
class View:
    """What a link shows. Reads and writes the same address as readLink and remember in static/app.js."""
    found: bool = False
    au: int = 45
    mag: float = 24.
    unverified: bool = False
    motion: bool = True
    place: tuple[float, float] | None = None

    @classmethod
    def read(cls, q):
        """Anything the page would ignore falls back to the default, so that no link is refused."""
        au, mag, ra, dec = number(q.get("au"), 20, 2000), number(q.get("mag"), 18, 28), number(q.get("ra"), 0, 360), number(q.get("dec"), -90, 90)
        return cls(q.get("view") == "found", int(au) if au in AU else 45, 24. if mag is None else round(round(mag * 5) / 5, 1), "unverified" in q, q.get("motion") != "0",
                   None if ra is None or dec is None else (round(ra, 3), round(dec, 3)))

    @property
    def query(self):
        q = dict(view="found" if self.found else "depth", au=self.au)
        if self.unverified:
            q["unverified"] = 1
        if not self.motion:
            q["motion"] = 0
        if self.found:
            q["mag"] = self.mag
        if self.place:
            q["ra"], q["dec"] = (f"{x:.3f}" for x in self.place)
        return urlencode(q)

    @property
    def layer(self):
        """Arguments of Service.map_bytes."""
        return "found" if self.found else "depth95", self.au, self.mag, self.unverified, self.motion

    @property
    def caption(self):
        return f"Share of r = {self.mag:.1f} TNOs at {self.au} au already found" if self.found else f"Faintest r magnitude searched for TNOs at {self.au} au"

    @property
    def title(self):
        distance = f"{self.au} au" + (f" ({NAMES[self.au]})" if self.au in NAMES else "")
        if self.place:
            return f"Has RA {self.place[0]:.1f}°, Dec {self.place[1]:+.1f}° been searched for TNOs at {distance}?"
        return f"How many r = {self.mag:.1f} TNOs at {distance} are already found?" if self.found else f"How deeply has the sky been searched for TNOs at {distance}?"

    @property
    def description(self):
        notes = ["SkyDex surveys included"] * self.unverified + ["motion not accounted for"] * (self.found and not self.motion)
        return f"Map of the whole sky: {self.caption[0].lower()}{self.caption[1:]}{''.join(', ' + n for n in notes)}. For people and agents."


def tags(page, view):
    """The page with the preview tags of this view."""
    words = {"og:title": view.title, "og:description": view.description, "og:url": f"{SITE}/?{view.query}", "og:image": f"{SITE}/preview.png?{view.query}", "og:image:alt": f"Map of the whole sky. {view.caption}"}
    for name, value in words.items():
        page, n = re.subn(rf'(<meta property="{name}" content=")[^"]*', lambda m: m[1] + html.escape(value), page)
        assert n == 1, name
    return page


# ---- picture
def rgb(colour):
    return [int(colour[i:i + 2], 16) for i in (1, 3, 5)]


def ramp(t):
    stops = np.array([rgb(c) for c in RAMP], float)
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    return np.stack([np.interp(x, np.arange(len(stops)), stops[:, k]) for k in range(3)], -1).round().astype(np.uint8)


def project(ra, dec):
    """Mollweide on the card, RA 0 in the middle and increasing to the left, as on the page."""
    lon, lat = np.radians((np.asarray(ra, float) + 180) % 360 - 180), np.radians(np.asarray(dec, float))
    t = lat.copy()
    for _ in range(60):
        t = t - (2 * t + np.sin(2 * t) - np.pi * np.sin(lat)) / np.maximum(2 + 2 * np.cos(2 * t), 1e-9)
    return CENTRE[0] - RADIUS * 2 / np.pi * lon * np.cos(t), CENTRE[1] - RADIUS * np.sin(t)


@lru_cache(1)
def sky():
    """Which picture pixels are sky, and the map pixel each one shows."""
    x = ((np.arange(WIDE * FINE) + .5) / FINE - CENTRE[0]) / RADIUS
    y = (CENTRE[1] - (np.arange(HIGH * FINE) + .5) / FINE) / RADIUS
    x, y = np.meshgrid(x, y)
    inside = x**2 / 4 + y**2 < 1
    t = np.arcsin(y[inside])
    dec = np.degrees(np.arcsin(np.clip((2 * t + np.sin(2 * t)) / np.pi, -1, 1)))
    return inside, healpix.ang2pix(128, np.degrees(-np.pi * x[inside] / (2 * np.cos(t))) % 360, dec)


@lru_cache(32)
def draw(raw, found, caption, place=None):
    """PNG of a map from Service.map_bytes. Cached on the map itself, so a changed map is drawn again."""
    byte = np.arange(256)
    colours = ramp(byte / 100 if found else (17 + (byte - 1) / 20 - DEPTH[0]) / (DEPTH[1] - DEPTH[0]))
    colours[0] = rgb(NONE)
    inside, pixel = sky()
    picture = np.full((HIGH * FINE, WIDE * FINE, 3), rgb(PAGE), np.uint8)
    picture[inside] = colours[np.frombuffer(raw, np.uint8)[pixel]]
    x0, y0, x1, y1 = (v * FINE for v in BAR)
    picture[y0:y1, x0:x1] = ramp(np.linspace(0, 1, x1 - x0))
    image = Image.fromarray(picture)
    pen = ImageDraw.Draw(image)

    def line(x, y, colour, width):
        pen.line([(a * FINE, b * FINE) for a, b in zip(x, y)], fill=colour, width=round(width * FINE), joint="curve")

    def text(x, y, words, size, colour, halo=0):
        pen.text((x * FINE, y * FINE), words, font=ImageFont.load_default(size * FINE), fill=colour, anchor="mm", stroke_width=halo * FINE, stroke_fill=PAGE)

    lam, tilt = np.radians(np.linspace(0, 360, 1500)), np.radians(23.4393)
    x, y = project(np.degrees(np.arctan2(np.sin(lam) * np.cos(tilt), np.cos(lam))), np.degrees(np.arcsin(np.sin(lam) * np.sin(tilt))))
    order = np.argsort(x)
    line(x[order], y[order], PAGE, 7)
    line(x[order], y[order], ECLIPTIC, 4)
    text(*(float(v) for v in project(118., 32.)), "Ecliptic", 28, ECLIPTIC, halo=4)
    if place:
        x, y = (float(v) for v in project(*place))
        for radius, width, colour in ((19, 10, PAGE), (17, 5, "#ffffff")):
            pen.ellipse([(x - radius) * FINE, (y - radius) * FINE, (x + radius) * FINE, (y + radius) * FINE], outline=colour, width=width * FINE)
    text(WIDE / 2, 518, caption, 36, INK)
    ticks = ["0%", "25%", "50%", "75%", "100%"] if found else [*map(str, range(DEPTH[0], DEPTH[1])), f"{DEPTH[1]}+"]
    for i, tick in enumerate(ticks):
        text(BAR[0] + (BAR[2] - BAR[0]) * i / (len(ticks) - 1), 592, tick, 32, INK2)
    out = io.BytesIO()
    image.resize((WIDE, HIGH), Image.Resampling.BOX).save(out, "PNG")
    return out.getvalue()
