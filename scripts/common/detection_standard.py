"""Grade a moving object against the detection standard (docs/detection-standard.md).

    .venv/bin/python -B scripts/common/detection_standard.py EVIDENCE.json [...]

Without an orbit, a night must prove itself. With one, the orbit must predict nights it was not fitted to.
The same evidence always gives the same grade. Missing evidence fails its check.
The exit status is 0 only if every object is ready to report.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import dropwhile
from pathlib import Path

from scipy.stats import chi2

from mpc_criteria import APPARITION_GAP as SEASON_GAP
from mpc_criteria import Check, Tracklet, arc, check_tracklets, count_nights, in_order, utc

LEAD, DETECTION, READY = "lead", "detection", "ready to report"

IMAGE_SNR = 5.0  # without an orbit, and for observatories not listed below
ORBIT_SNR = {  # where an orbit says to look: at most 1 in 100 empty places reach this (docs/snr-intervals.md)
    "W84": {"short": 3.5, "survey": 3.5, "deep": 4.0},
    "T09": {"short": 4.0, "survey": 4.5, "coadd": 6.5},
    "T14": {"short": 4.0, "survey": 5.0, "Milky Way": 9.5, "Milky Way deep": 11.5},
    "X11": {"image": 4.5},
    "250": {"infrared": 8.0, "optical": float("inf")},  # cosmic rays: one optical image proves nothing
    "X05": {"alert": 5.0},
}
POSITIONS_PER_NIGHT = 2
EMPTY_SNR = 3.0
EMPTY_MOVED_ARCSEC = 3.0
SAME_NIGHT = timedelta(hours=12)

ARC = timedelta(days=730)
FIT_CHANCE = 0.01

HIDDEN_NIGHTS = 2
RANDOM_PLACES = 1000
RANDOM_SHARE = 0.01
SEASON_SNR = 5.0
FLUX_OVER_EXPECTED = (0.4, 2.5)
BRIGHTNESS_CHANCE = 0.01
BRIGHTNESS_SCATTER = 0.2  # real change between nights, as a share of the flux


@dataclass(frozen=True)
class Night:
    positions: tuple[dict, ...]

    @property
    def start(self) -> datetime:
        return utc(self.positions[0]["time"])

    @property
    def is_detection(self) -> bool:
        """Two strong positions from one observatory, each at a place that is empty at another time."""
        good = Counter(p["obscode"] for p in self.positions if is_strong(p) and is_empty_elsewhere(p))
        return max(good.values(), default=0) >= POSITIONS_PER_NIGHT

    @property
    def strong_tracklets(self) -> list[Tracklet]:
        """What an orbit may count on: every position that reaches the mark of its observatory and data type."""
        strong = [p for p in self.positions if reaches_orbit_mark(p)]
        return [Tracklet(code, tuple(utc(p["time"]) for p in strong if p["obscode"] == code)) for code in sorted({p["obscode"] for p in strong})]

    @property
    def summary(self) -> str:
        strong = [p for p in self.positions if is_strong(p)]
        on_orbit = sum(map(reaches_orbit_mark, self.positions))
        unmeasured = sum(p.get("snr") is None for p in self.positions)
        uncompared = sum(not p.get("elsewhere") for p in strong)
        empty = sum(map(is_empty_elsewhere, strong))
        return (f"{self.start:%Y-%m-%d}  {'detection' if self.is_detection else '-':9}  {len(self.positions)} positions, {unmeasured} without S/N, "
                f"{on_orbit} strong enough on an orbit, {len(strong)} without; of these {empty} empty at another time, {uncompared} not compared")


@dataclass(frozen=True)
class Season:
    nights: tuple[Night, ...]

    @property
    def detections(self) -> int:
        return sum(n.is_detection for n in self.nights)

    @property
    def strong_tracklets(self) -> list[Tracklet]:
        return [t for n in self.nights for t in n.strong_tracklets]

    @property
    def label(self) -> str:
        return f"{self.nights[0].start:%b %Y}"

    def contains(self, date: str) -> bool:
        return any(f"{utc(p['time']):%Y-%m-%d}" == date for n in self.nights for p in n.positions)


@dataclass(frozen=True)
class Grade:
    level: str
    without_orbit: tuple[Check, ...]
    with_orbit: tuple[Check, ...]
    left_out: dict[str, str]  # season: why it does not count
    nights: tuple[Night, ...]

    @property
    def checks(self) -> tuple[Check, ...]:
        return self.without_orbit + self.with_orbit


def is_strong(position: dict) -> bool:
    return (position.get("snr") or 0) >= IMAGE_SNR


def orbit_mark(position: dict) -> float:
    """The S/N this position needs at a place the orbit predicts."""
    marks = ORBIT_SNR.get(position["obscode"])
    if marks is None:
        return IMAGE_SNR
    if position.get("data") not in marks:
        raise ValueError(f"{position['obscode']} position at {position['time']}: \"data\" must be one of {', '.join(marks)}")
    return marks[position["data"]]


def reaches_orbit_mark(position: dict) -> bool:
    return position.get("snr") is not None and position["snr"] >= orbit_mark(position)


def is_empty_elsewhere(position: dict) -> bool:
    """An image from another time, deep enough to show the object, has nothing at this place."""
    other = position.get("elsewhere")
    return bool(other) and (other["moved_arcsec"] >= EMPTY_MOVED_ARCSEC
                            and other["expected_snr"] >= IMAGE_SNR and abs(other["snr"]) < EMPTY_SNR)


def check_independent(positions: list[dict]) -> None:
    images = Counter(image for p in positions for image in p["images"])
    times = Counter((p["obscode"], utc(p["time"])) for p in positions)
    if repeated := sorted(i for i, n in images.items() if n > 1):
        raise ValueError(f"images used in more than one position: {', '.join(repeated)}")
    if any(n > 1 for n in times.values()):
        raise ValueError("two positions from one observatory at the same time")
    if any(not p["images"] for p in positions):
        raise ValueError("a position names no image")


def split_nights(positions: list[dict]) -> list[Night]:
    groups: list[list[dict]] = []
    for p in sorted(positions, key=lambda p: (utc(p["time"]), p["obscode"])):
        if groups and utc(p["time"]) - utc(groups[-1][0]["time"]) < SAME_NIGHT:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [Night(tuple(g)) for g in groups]


def split_seasons(nights: list[Night]) -> list[Season]:
    groups: list[list[Night]] = []
    for night in nights:
        if groups and night.start - groups[-1][-1].start <= SEASON_GAP:
            groups[-1].append(night)
        else:
            groups.append([night])
    return [Season(tuple(g)) for g in groups]


def to_report(seasons: list[Season]) -> list[Tracklet]:
    """Every position of these seasons that reaches its mark, without single positions at the start, which the MPC may reject."""
    return list(dropwhile(lambda t: len(t.times) == 1, in_order(t for s in seasons for t in s.strong_tracklets)))


def check_orbit(fit: dict | None) -> Check:
    chance = float(chi2.sf(fit["chi2"], fit["degrees_of_freedom"])) if fit else 0.0
    return Check("one orbit fits every position", chance > FIT_CHANCE, f"chi2 chance {chance:.3f}" if fit else "no evidence")


def combined_flux(nights: list[dict]) -> tuple[float, float]:
    weights = [n["error"] ** -2 for n in nights]
    return sum(w * n["flux"] for w, n in zip(weights, nights)) / sum(weights), sum(weights) ** -0.5


def brightness_chance(nights: list[dict]) -> float:
    """Chance that nights of one steady object differ this much. Fluxes are in units of the expected flux."""
    flux, _ = combined_flux(nights)
    spread = sum((n["flux"] - flux) ** 2 / (n["error"] ** 2 + (BRIGHTNESS_SCATTER * flux) ** 2) for n in nights)
    return float(chi2.sf(spread, len(nights) - 1))


def check_hidden_season(season: Season, tests: list[dict]) -> list[Check]:
    """The season was hidden, predicted from the others, and found again."""
    matching = [t for t in tests if season.contains(t["night"])]
    if len(matching) != 1:
        return [Check("tested once", False, f"{len(matching)} tests given")]
    test = matching[0]
    nights = test["night_fluxes"]
    if len(nights) < HIDDEN_NIGHTS:
        return [Check("two nights measured", False, f"{len(nights)} measured")]
    flux, error = combined_flux(nights)
    share = test["random_as_strong"] / test["random_places"] if test["random_places"] else 1.0
    steady = brightness_chance(nights)
    low, high = FLUX_OVER_EXPECTED
    return [
        Check("rules fixed before the test", test["rules_fixed_first"] is True, f"{test['rules_fixed_first']}"),
        Check("found again", flux / error >= SEASON_SNR and low <= flux <= high, f"S/N {flux / error:.1f}, {flux:.2f} of the expected flux"),
        Check("enough random places", test["random_places"] >= RANDOM_PLACES, f"{test['random_places']} of {RANDOM_PLACES}"),
        Check("random places rarely as strong", share < RANDOM_SHARE, f"{share:.2%}"),
        Check("nights agree in brightness", steady > BRIGHTNESS_CHANCE, f"chance {steady:.3f}"),
    ]


def why_left_out(season: Season, tests: list[dict]) -> str:
    """Empty if the season counts."""
    if not season.strong_tracklets:
        return "no position reaches the S/N mark"
    return "; ".join(f"failed: {c.name}, {c.detail}" for c in check_hidden_season(season, tests) if not c.passed)


def first_season(seasons: list[Season], tests: list[dict]) -> Season | None:
    """The one season that counts without being hidden, because the orbit starts from it.

    It needs a detection night. A season that failed its hidden test cannot take this place.
    """
    def was_hidden(s: Season) -> bool:
        return any(s.contains(t["night"]) for t in tests)
    able = [s for s in seasons if s.detections and not (was_hidden(s) and why_left_out(s, tests))]
    return max(able, key=lambda s: (not was_hidden(s), count_nights(s.strong_tracklets), s.detections), default=None)


def check_with_orbit(counted: list[Season], fit: dict | None) -> list[Check]:
    orbit = check_orbit(fit)
    reported = to_report(counted)
    if not orbit.passed or not reported:
        return [orbit, Check("a season to start from", bool(reported), f"{len(counted)} seasons count")]
    return [
        orbit,
        Check("the orbit finds another season again", len(counted) > 1, f"seasons that count: {', '.join(s.label for s in counted)}"),
        Check("arc of two years", arc(reported) >= ARC, f"{arc(reported).days} days"),
        *(Check(f"MPC: {c.name}", c.passed, c.detail) for c in check_tracklets(reported)),
    ]


def grade(evidence: dict) -> Grade:
    check_independent(evidence["positions"])
    nights = split_nights(evidence["positions"])
    seasons = split_seasons(nights)
    detections = sum(s.detections for s in seasons)
    without_orbit = Check("at least one detection night", detections > 0, f"{detections} detection nights")

    tests = evidence.get("hidden_seasons", [])
    first = first_season(seasons, tests)
    left_out = {s.label: why for s in seasons if s is not first and (why := why_left_out(s, tests))}
    with_orbit = check_with_orbit([s for s in seasons if s.label not in left_out], evidence.get("fit"))

    if not without_orbit.passed:
        level = LEAD
    else:
        level = READY if all(c.passed for c in with_orbit) else DETECTION
    return Grade(level, (without_orbit,), tuple(with_orbit), left_out, tuple(nights))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evidence", nargs="+", type=Path)
    grades = []
    for path in parser.parse_args().evidence:
        evidence = json.loads(path.read_text())
        grades.append(grade(evidence))
        print(f"{evidence['object']}: {grades[-1].level.upper()}")
        for title, checks in (("Without an orbit", grades[-1].without_orbit), ("With an orbit", grades[-1].with_orbit)):
            print(f" {title}")
            for c in checks:
                print(f"  {'pass' if c.passed else 'FAIL'}  {c.name} ({c.detail})")
        for season, why in grades[-1].left_out.items():
            print(f"  left out  {season} ({why})")
        for night in grades[-1].nights:
            print(f"  {night.summary}")
    raise SystemExit(any(g.level != READY for g in grades))


if __name__ == "__main__":
    main()
