"""Check links between tracklets and designations against the MPC's published acceptance criteria.

    .venv/bin/python -B scripts/common/mpc_criteria.py SUBMISSION.json EVIDENCE.json

SUBMISSION.json is the exact file that would be sent. docs/mpc-criteria.md lists the criteria and the evidence format.
Missing evidence fails its check. The exit status is 0 only if every link passes. Nothing is sent.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

SAME_NIGHT = timedelta(days=0.75)
APPARITION_GAP = timedelta(days=237)

MIN_NIGHTS = 3
MIN_ARC = timedelta(days=3)
THREE_NIGHT_MAX_ARC = timedelta(days=15)

THREE_NIGHT_SHORT_ARC = timedelta(days=15)
MORE_NIGHTS_SHORT_ARC = timedelta(days=10)
SHORT_ARC_RMS = 0.25  # arcsec
MAX_SIGMA = {"semimajor_axis": 0.05, "perihelion_distance": 0.05, "inclination": 0.5, "eccentricity": 0.05}  # au, au, deg, -
MAX_ECCENTRICITY = 0.5

DISTANT_PERIHELION = 5.5  # au

ORBIT_FIELDS = {"arg_pericenter", "eccentricity", "epoch", "inclination", "lon_asc_node", "pericenter_distance", "pericenter_time"}
PACKED = re.compile(r"[0-9A-Za-z]\d{4}|~[0-9A-Za-z]{4}"  # numbered
                    r"|[A-Z]\d\d[A-HJ-Y][0-9A-Za-z]\d[A-HJ-Z0a-z]|_[0-9A-Za-z][A-HJ-Y][0-9A-Za-z]{4}"  # provisional
                    r"|(PLS|T1S|T2S|T3S)\d{4}")  # surveys
DATE_FORMATS = ("%Y%m%d", "%Y-%m-%dT%H:%M:%SZ")
DECIMAL_DAY = re.compile(r"(\d{4} \d\d \d\d)(\.\d+)?")


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Tracklet:
    """One observatory's positions of one object on one night."""
    obscode: str
    times: tuple[datetime, ...]

    @property
    def start(self) -> datetime:
        return min(self.times)

    @property
    def end(self) -> datetime:
        return max(self.times)


@dataclass(frozen=True)
class Apparition:
    tracklets: tuple[Tracklet, ...]

    @property
    def nights(self) -> int:
        return count_nights(self.tracklets)


def utc(text: str) -> datetime:
    time = datetime.fromisoformat(text)
    return time.replace(tzinfo=timezone.utc) if time.tzinfo is None else time.astimezone(timezone.utc)


def in_order(tracklets) -> list[Tracklet]:
    return sorted(tracklets, key=lambda t: (t.start, t.obscode))


def count_nights(tracklets) -> int:
    """The MPC calls two nights distinct if they hold positions more than 0.75 days apart."""
    starts: list[datetime] = []
    for time in sorted(time for t in tracklets for time in t.times):
        if not starts or time - starts[-1] > SAME_NIGHT:
            starts.append(time)
    return len(starts)


def arc(tracklets) -> timedelta:
    return max(t.end for t in tracklets) - min(t.start for t in tracklets)


def split_apparitions(tracklets) -> list[Apparition]:
    groups: list[list[Tracklet]] = []
    for t in in_order(tracklets):
        if groups and t.start - max(g.end for g in groups[-1]) <= APPARITION_GAP:
            groups[-1].append(t)
        else:
            groups.append([t])
    return [Apparition(tuple(g)) for g in groups]


def days(length: timedelta) -> float:
    return length / timedelta(days=1)


def enough_nights_per_apparition(nights: list[int]) -> bool:
    """The MPC's rule for two or more apparitions. One apparition has no such rule."""
    most_first = sorted(nights, reverse=True)
    if len(nights) < 2:
        return True
    if len(nights) == 2:
        return most_first[0] >= 3 and most_first[1] >= 2
    if len(nights) <= 4:
        return most_first[0] >= 3
    return most_first[0] >= 3 or most_first[1] >= 2


def check_tracklets(tracklets) -> list[Check]:
    """The ITF-to-ITF criteria that need no orbit."""
    nights, length, apparitions = count_nights(tracklets), arc(tracklets), split_apparitions(tracklets)
    first, last = in_order(tracklets)[0], max(tracklets, key=lambda t: t.end)
    per_apparition = [a.nights for a in apparitions]
    single = len(apparitions) == 2 and any(len(a.tracklets) == 1 for a in apparitions)
    return [
        Check("at least 3 nights", nights >= MIN_NIGHTS, f"{nights} nights"),
        Check("arc of at least 3 days", length >= MIN_ARC, f"{days(length):.1f} days"),
        Check("3 nights span at most 15 days", nights != 3 or length <= THREE_NIGHT_MAX_ARC, f"{nights} nights, {days(length):.1f} days"),
        Check("neither of two apparitions is a single tracklet", not single, f"tracklets by apparition: {[len(a.tracklets) for a in apparitions]}"),
        Check("the arc does not start and end with single positions", len(first.times) > 1 or len(last.times) > 1,
              f"{len(first.times)} positions in the first tracklet, {len(last.times)} in the last"),
        Check("enough nights in each apparition", enough_nights_per_apparition(per_apparition), f"nights by apparition: {per_apparition}"),
    ]


def is_good_orbit(fit: dict) -> bool:
    sigma, eccentricity = fit.get("sigma") or {}, fit.get("eccentricity")
    return (eccentricity is not None and eccentricity < MAX_ECCENTRICITY
            and all(sigma.get(k) is not None and sigma[k] < limit for k, limit in MAX_SIGMA.items()))


def check_converged(fit: dict | None) -> Check:
    converged = (fit or {}).get("converged")
    return Check("the orbit fit converged", converged is True, f"{converged}")


def check_short_arc(tracklets, fit: dict | None) -> Check:
    """A short arc needs small residuals or a well-determined orbit."""
    fit = fit or {}
    nights, length, rms = count_nights(tracklets), arc(tracklets), fit.get("rms_arcsec")
    short = length < (THREE_NIGHT_SHORT_ARC if nights <= 3 else MORE_NIGHTS_SHORT_ARC)
    small = rms is not None and rms <= SHORT_ARC_RMS
    good = is_good_orbit(fit)
    return Check("a short arc has RMS up to 0.25 arcsec or a good orbit", not short or small or good,
                 f"{nights} nights, {days(length):.1f} days, RMS {rms}, orbit {'good' if good else 'not shown to be good'}")


def check_distant_designations(facts: list[dict]) -> Check:
    name = "does not join two distant objects of one opposition each"
    if any(f.get("oppositions") is None or f.get("perihelion_au") is None for f in facts):
        return Check(name, False, "oppositions or perihelion not given")
    count = sum(f["oppositions"] == 1 and f["perihelion_au"] > DISTANT_PERIHELION for f in facts)
    return Check(name, count < 2, f"{count} such designations")


def check_extension(designation: dict, tracklets) -> Check:
    """One night cannot give a one-apparition object its second apparition, unless it is a near-Earth object."""
    name = "a second apparition has at least 2 nights"
    if any(designation.get(k) is None for k in ("oppositions", "near_earth", "first", "last")):
        return Check(name, False, "oppositions, near_earth, first or last not given")
    known = Tracklet("designation", (utc(designation["first"]), utc(designation["last"])))
    new = [a.nights for a in split_apparitions([*tracklets, known]) if known not in a.tracklets]
    one_night = designation["oppositions"] == 1 and new == [1]
    return Check(name, designation["near_earth"] is True or not one_night,
                 f"{designation['oppositions']} oppositions known, nights by new apparition: {new}")


def submitted_date(text: str) -> datetime | None:
    if match := DECIMAL_DAY.fullmatch(text):
        day = datetime.strptime(match[1], "%Y %m %d") + timedelta(days=float(match[2] or 0))
        return day.replace(tzinfo=timezone.utc)
    for form in DATE_FORMATS:
        try:
            return datetime.strptime(text, form).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def is_plain(text) -> bool:
    return isinstance(text, str) and text.isascii() and not set(text) & set("{}[]")


def check_header(submission: dict) -> Check:
    header = submission.get("header") or {}
    missing = [k for k in ("name", "email") if not str(header.get(k) or "").strip()]
    odd = [k for k, v in header.items() if not is_plain(v)]
    return Check("header has a name and email in plain characters", not missing and not odd, f"missing: {missing}, not plain: {odd}")


def format_errors(link: dict) -> list[str]:
    designations, trksubs = link.get("designations", []), link.get("trksubs", [])
    errors = [f"{d!r} is not a packed designation" for d in designations if not (isinstance(d, str) and PACKED.fullmatch(d))]
    for t in trksubs:
        if len(t) != 3 or not all(isinstance(x, str) and x for x in t):
            errors.append(f"{t} is not [trkSub, date, observatory]")
        elif submitted_date(t[1]) is None:
            errors.append(f"{t[1]!r} is not an accepted date")
    if len(designations) + len(trksubs) < 2:
        errors.append("fewer than two things to link")
    if "orbit" in link and (lacking := sorted(ORBIT_FIELDS - set(link["orbit"]))):
        errors.append(f"orbit lacks {', '.join(lacking)}")
    return errors


def read_tracklets(trksubs: list, times: list[list[str]]) -> list[Tracklet]:
    """Join each trkSub with its measured times, given in the same order."""
    if len(trksubs) != len(times) or not all(times):
        raise ValueError(f"times given for {sum(map(bool, times))} of {len(trksubs)} tracklets")
    tracklets = []
    for (name, date, obscode), measured in zip(trksubs, times):
        tracklet = Tracklet(obscode, tuple(sorted(map(utc, measured))))
        if submitted_date(date).date() not in {t.date() for t in tracklet.times}:
            raise ValueError(f"{name}: no position on {date}")
        if tracklet.end - tracklet.start > SAME_NIGHT:
            raise ValueError(f"{name}: positions from more than one night")
        tracklets.append(tracklet)
    return tracklets


def check_link(link: dict, evidence: dict) -> list[Check]:
    errors = format_errors(link)
    form = Check("submission format", not errors, "; ".join(errors) or "as described by the MPC")
    if errors:
        return [form]
    if link.get("identification_type") == "neocp":
        return [form, Check("criteria exist for this kind of link", False, "the MPC lists none for NEOCP objects: decide by hand")]
    tracklets = read_tracklets(link.get("trksubs", []), evidence.get("tracklet_times", []))
    names, fit = link.get("designations", []), evidence.get("fit")
    facts = [evidence.get("designations", {}).get(n, {}) for n in names]
    checks = [form]
    if not names:
        checks += [*check_tracklets(tracklets), check_short_arc(tracklets, fit)]
    if len(names) == 1:
        checks.append(check_extension(facts[0], tracklets))
    if len(names) > 1:
        checks.append(check_distant_designations(facts))
    return [*checks, check_converged(fit)]


def check_submission(submission: dict, evidence: dict) -> dict[str, list[Check]]:
    """Every check, by link name. The header stands beside the links."""
    links = submission.get("links") or {}
    return {"header": [check_header(submission), Check("at least one link", bool(links), f"{len(links)} links")],
            **{name: check_link(link, evidence.get(name, {})) for name, link in links.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("submission", type=Path)
    parser.add_argument("evidence", type=Path)
    a = parser.parse_args()
    results = check_submission(json.loads(a.submission.read_text()), json.loads(a.evidence.read_text()))
    for name, checks in results.items():
        print(f"{name}: {'PASS' if all(c.passed for c in checks) else 'FAIL'}")
        for c in checks:
            print(f"  {'pass' if c.passed else 'FAIL'}  {c.name} ({c.detail})")
    raise SystemExit(not all(c.passed for checks in results.values() for c in checks))


if __name__ == "__main__":
    main()
