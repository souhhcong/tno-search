"""Everything a person or an agent can do. The web API and the MCP server are thin layers over this."""
import hashlib, os, secrets, threading, time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import blindtest, healpix, raster, shapes
from .curves import AU, MAGS, TO_R, depth
from .depth import COUNTED, Atlas, from_report

REPORTS_OPEN = os.environ.get("REPORTS") != "off"  # off makes the whole site read-only
PLAN_DAYS, TEST_DAYS, TESTS_PER_REPORT = 30, 7, 3
YEAR = datetime.now(timezone.utc).year


class Problem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


Magnitude = Annotated[float, Field(ge=10, le=32, allow_inf_nan=False)]


class Depth(Strict):
    """Give m95 and m50, or a curve. Magnitudes are in `band`."""
    band: Literal[tuple(TO_R)] = "r"
    m95: Magnitude | None = Field(None, description="Faintest magnitude at which the search still finds 95% of what it finds at its best")
    m50: Magnitude | None = Field(None, description="Magnitude at which it finds half of what it finds at its best")
    peak: float = Field(.9, gt=0, le=1, description="Share of bright objects found inside the region, after chip gaps and masks")
    curve: list[tuple[Magnitude, Annotated[float, Field(ge=0, le=1)]]] | None = Field(None, min_length=3, max_length=200, description="[[magnitude, share found], ...]")

    @model_validator(mode="after")
    def complete(self):
        if self.curve is None:
            if self.m95 is None:
                raise ValueError("give m95 (and m50 if known), or a curve")
            if self.m50 is None:
                self.m50 = round(self.m95 + .45, 2)
            if not self.m95 + .02 <= self.m50 <= self.m95 + 4:
                raise ValueError("m50 must be 0.02 to 4 mag fainter than m95")
        return self


class Report(Strict):
    """A search that was done, or one being planned."""
    name: str = Field(min_length=3, max_length=80)
    status: Literal["done", "planned"] = "done"
    regions: list[dict[str, Any]] = Field(min_length=1, max_length=500, description="polygon, circle, zone or healpix shapes; see /llms.txt")
    depth: Depth
    au: tuple[float, float] = Field((30, 100), description="Nearest and farthest distance searched, au")
    years: tuple[int, int] = Field(description="First and last year of the images")
    method: str = Field(min_length=10, max_length=2000, description="Data and method: telescope, exposures, linking or stacking, how the depth was measured")
    evidence_url: str | None = Field(None, max_length=300, pattern=r"^https?://\S+$")

    @field_validator("regions")
    @classmethod
    def usable(cls, v):
        return [shapes.check(s) for s in v]

    @model_validator(mode="after")
    def ordered(self):
        if not 5 <= self.au[0] < self.au[1] <= 10000:
            raise ValueError("au must be [nearest, farthest] between 5 and 10000")
        if not any(self.au[0] <= a <= self.au[1] for a in AU):
            raise ValueError(f"au must include at least one map distance: {AU}")
        if not 1930 <= self.years[0] <= self.years[1] <= YEAR + 2:
            raise ValueError("years must be [first, last]")
        return self


class Limits:
    """At most n calls per key in a time window. For a (visitor, connection) pair: n per visitor and 10 n per connection."""

    def __init__(self):
        self.calls, self.lock = defaultdict(deque), threading.Lock()

    def use(self, what, key, n, seconds):
        now = time.monotonic()
        with self.lock:
            if len(self.calls) > 20000:
                self.calls.clear()
            visitor, connection = key if isinstance(key, tuple) else (key, key)
            most = {("visitor", visitor): n} | ({("connection", connection): 10 * n} if connection != visitor else {})
            queues = {k: self.calls[what, k] for k in most}
            for k, q in queues.items():
                while q and q[0] < now - seconds:
                    q.popleft()
                if len(q) >= most[k]:
                    raise Problem(429, f"Too many requests: at most {n} per {seconds // 60 or 1} min. Try again later.")
            for q in queues.values():
                q.append(now)


def today():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def age_days(stamp):
    return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds() / 86400


class Service:
    def __init__(self, store):
        self.store, self.atlas, self.limits, self.lock = store, Atlas(), Limits(), threading.RLock()
        self.reports, self.loaded = {}, 0.
        self.refresh()

    def refresh(self, force=True):
        with self.lock:
            if force or time.monotonic() - self.loaded > 300:
                self.reports = {r["id"]: r for r in self.store.all("reports")}
                self._show()
                self.loaded = time.monotonic()

    def _show(self):
        self.atlas.set_reports([r for r in self.reports.values() if r["status"] == "done"])

    # ---- reading
    def surveys(self):
        s = [dict(x.info, r95={str(a): self._typical(x, i) for i, a in enumerate(AU)}) for x in self.atlas.surveys]
        return dict(distances_au=AU, surveys=s, coverage_only=[x.info for x in self.atlas.coverage], not_on_the_map=self.atlas.missing, reports_open=REPORTS_OPEN)

    @staticmethod
    def _typical(s, i):
        limit = s.limits[95][0][s.row, i]
        limit = limit[np.isfinite(limit)]
        return round(float(np.median(limit)), 2) if len(limit) else None

    def point(self, ra, dec, au=45, unverified=False, motion=True):
        self.refresh(False)
        out = self.atlas.point(ra, dec, au, unverified, motion)
        out["planned"] = [self._brief(r) for r in self._plans() if any(shapes.holds(s, ra, dec)[0] for s in r["regions"])]
        return out

    def check(self, regions, mag, au=45, unverified=False, motion=True):
        self.refresh(False)
        if not 1 <= len(regions) <= 500:
            raise Problem(422, "give 1 to 500 regions")
        try:
            regions = [shapes.check(s) for s in regions]
            out = self.atlas.region(regions, mag, au, unverified, motion)
        except ValueError as e:
            raise Problem(422, str(e))
        mine = np.unique(np.concatenate([shapes.pixels(s, 128) for s in regions]))
        out["planned"] = [self._brief(r) for r in self._plans() if any(np.isin(shapes.pixels(s, 128), mine).any() for s in r["regions"])]
        return out

    def gaps(self, mag, au=45, dec=(-90, 90), ecl_lat_max=90, gal_lat_min=0, limit=20, unverified=False, motion=True):
        self.refresh(False)
        return self.atlas.gaps(mag, au, dec, ecl_lat_max, gal_lat_min, limit, unverified, motion)

    def map_bytes(self, layer, au, mag=24, unverified=False, motion=True):
        """One byte per HEALPix pixel. depth: 0 none, else r = 17 + (byte - 1) / 20. found: percent."""
        self.refresh(False)
        maps, i = self.atlas.maps(unverified), int(np.argmin(np.abs(np.log(np.array(AU) / au))))
        if layer == "found":
            return np.round(100 * maps.share(i, mag, motion)).astype(np.uint8).tobytes()
        d = maps.depth[int(layer[5:])][i]
        return np.where(np.isfinite(d), np.clip(np.round((np.nan_to_num(d) - 17) * 20) + 1, 1, 255), 0).astype(np.uint8).tobytes()

    def footprint(self, key):
        out = np.zeros(raster.NPIX, np.uint8)
        for s in self.atlas.coverage:
            if s.info["id"] == key:
                out[s.pixel] = 100
                return out.tobytes()
        search = next((s for s in self.atlas.surveys + list(self.atlas.reports.values()) if s.info["id"] == key), None) or self._none("search")
        out[search.pixel] = np.ceil(100 * search.cover)
        return out.tobytes()

    def _plans(self):
        return [r for r in self.reports.values() if r["status"] == "planned" and age_days(r["created"]) < PLAN_DAYS]

    @staticmethod
    def _brief(r):
        return {k: r.get(k) for k in ("id", "name", "status", "trust", "author", "author_kind", "au", "years", "r95", "r50", "area_deg2", "created", "evidence_url", "method", "centre")}

    def list_reports(self):
        self.refresh(False)
        shown = [r for r in self.reports.values() if r["status"] == "done"] + self._plans()
        return sorted((self._brief(r) for r in shown), key=lambda r: r["created"], reverse=True)

    def report(self, key):
        r = self.reports.get(key) or self._none("report")
        return dict({k: v for k, v in r.items() if k != "account"}, tests=[self._public(t) for t in self._tests(key)])

    @staticmethod
    def _none(what):
        raise Problem(404, f"No such {what}.")

    # ---- accounts
    @staticmethod
    def _need_open():
        if not REPORTS_OPEN:
            raise Problem(403, "This site takes no reports. Say what you searched in your SkyDex post (https://skydex.org/submit.txt); that is enough. /llms.txt lists what to include.")

    def register(self, name, kind, ip):
        self._need_open()
        self.limits.use("register", ip, 5, 3600)
        name = " ".join(name.split())
        if not 2 <= len(name) <= 60:
            raise Problem(422, "name must be 2 to 60 characters")
        key = "tno_" + secrets.token_urlsafe(24)
        account = hashlib.sha256(key.encode()).hexdigest()
        self.store.put("accounts", account, dict(id=account, name=name, kind=kind, created=today()))
        return dict(key=key, name=name, kind=kind, note="Keep this key: it is shown once and only its hash is stored.")

    def account(self, key):
        self._need_open()
        found = self.store.get("accounts", hashlib.sha256(key.encode()).hexdigest()) if key else None
        if not found:
            raise Problem(401, "Unknown key. Register first (POST /api/v1/register) and send it as 'Authorization: Bearer <key>'.")
        return found

    def is_admin(self, key):
        self._need_open()
        admin = os.environ.get("ADMIN_KEY", "")
        return len(admin) >= 20 and secrets.compare_digest(admin.encode(), (key or "").encode())

    # ---- reports
    def submit(self, key, report: Report):
        who = self.account(key)
        self.limits.use("report", who["id"], 20, 3600)
        with self.lock:
            if sum(r["account"] == who["id"] for r in self.reports.values()) >= 200:
                raise Problem(409, "This account already has 200 reports.")
            r = dict(report.model_dump(mode="json"), id="r" + secrets.token_hex(5), author=who["name"], author_kind=who["kind"], account=who["id"], created=today(),
                     trust="self-reported")
            if len(str(r)) > 800_000:
                raise Problem(413, "Too large: use fewer or simpler shapes.")
            search = from_report(r)
            pixel, cover, _, eff = raster.raster(search)
            if not len(pixel):
                raise Problem(422, "This search covers no sky at any map distance, or its depth is brighter than r = 17.")
            use = next(i for i, a in enumerate(AU) if r["au"][0] <= a <= r["au"][1])
            r |= dict(area_deg2=round(float(cover.sum()) * 41252.96 / raster.NPIX, 2), r95=round(float(depth(eff[0, use])[0]), 2), r50=round(float(depth(eff[0, use], .5)[0]), 2))
            v = shapes.unit(*healpix.pix2ang(raster.NSIDE, pixel)).mean(0)
            r["centre"] = [round(float(np.degrees(np.arctan2(v[1], v[0])) % 360), 3), round(float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))), 3)]
            self.store.put("reports", r["id"], r)
            self.reports[r["id"]] = r
            self._show()
        return dict(self.report(r["id"]), next="This is shown as self-reported and does not count towards the map yet. Take a blind test to have it counted: POST /api/v1/reports/"
                    + r["id"] + "/tests" if r["status"] == "done" else f"Shown as planned for {PLAN_DAYS} days.")

    def _own(self, key, report_id):
        r = self.reports.get(report_id) or self._none("report")
        if not self.is_admin(key) and self.account(key)["id"] != r["account"]:
            raise Problem(403, "This report belongs to another account.")
        return r

    def withdraw(self, key, report_id):
        with self.lock:
            self._own(key, report_id)
            self.store.delete("reports", report_id)
            self.reports.pop(report_id, None)
            self._show()
        return dict(withdrawn=report_id)

    def set_trust(self, key, report_id, trust):
        if not self.is_admin(key):
            raise Problem(403, "Only the site's maintainer can do this.")
        with self.lock:
            r = self.reports.get(report_id) or self._none("report")
            r["trust"] = trust
            self.store.put("reports", report_id, r)
            self._show()
        return self.report(report_id)

    # ---- blind tests
    def _tests(self, report_id):
        return [t for i in range(TESTS_PER_REPORT) if (t := self.store.get("tests", f"{report_id}-{i + 1}"))]

    @staticmethod
    def _public(t):
        hidden = ("seed",)
        state = "expired" if t["state"] == "open" and age_days(t["created"]) > TEST_DAYS else t["state"]
        return {k: v for k, v in t.items() if k not in hidden} | dict(state=state)

    def start_test(self, key, report_id, kind):
        with self.lock:
            r = self._own(key, report_id)
            if r["status"] != "done":
                raise Problem(409, "Tests are for finished searches.")
            tests = self._tests(report_id)
            if any(self._public(t)["state"] == "open" for t in tests):
                raise Problem(409, f"Answer the open test first: {next(t['id'] for t in tests if t['state'] == 'open')}")
            if any(t["state"] == "passed" for t in tests):
                raise Problem(409, "This report has already passed a test.")
            if len(tests) >= TESTS_PER_REPORT:
                raise Problem(409, f"All {TESTS_PER_REPORT} tests of this report are used.")
            far = min(r["au"][1], 1000 if kind == "catalogue" else 300)
            near = min(max(r["au"][0], 25), far * .8)
            search = from_report(r)
            pixel, *_ = raster.raster(search)
            ra, dec = healpix.pix2ang(raster.NSIDE, secrets.choice(pixel.tolist()))
            t = dict(id=f"{report_id}-{len(tests) + 1}", report=report_id, kind=kind, state="open", created=today(), seed=secrets.token_hex(16),
                     ra=round(float(ra), 4), dec=round(float(np.clip(dec, -85, 85)), 4), au=[near, far], m95=r["r95"])
            self.store.put("tests", t["id"], t)
        return dict(self._public(t), data=f"/api/v1/tests/{t['id']}/data", answer_to=f"/api/v1/tests/{t['id']}/answer", due_days=TEST_DAYS, instructions=INSTRUCTIONS[kind])

    def _test(self, test_id):
        return self.store.get("tests", test_id) or self._none("test")

    def test_data(self, test_id):
        t = self._test(test_id)
        return (blindtest.catalogue_csv(t).encode(), "text/csv", f"{test_id}.csv") if t["kind"] == "catalogue" else (blindtest.images_fits(t), "application/fits", f"{test_id}.fits")

    def answer_test(self, key, test_id, answer):
        with self.lock:
            t = self._test(test_id)
            self._own(key, t["report"])
            if self._public(t)["state"] != "open":
                raise Problem(409, f"This test is {self._public(t)['state']}.")
            if not isinstance(answer, list) or len(answer) > 2000:
                raise Problem(422, "answer must be a list of at most 2000 items")
            try:
                if t["kind"] == "catalogue":
                    ok = all(isinstance(a, list) and 3 <= len(a) <= 50 and all(type(i) is int and 0 <= i < 10**7 for i in a) for a in answer)
                else:
                    ok = all(isinstance(a, list) and len(a) == 4 and all(type(x) in (int, float) and abs(x) <= 360 for x in a) for a in answer)
            except TypeError:
                ok = False
            if not ok:
                raise Problem(422, INSTRUCTIONS[t["kind"]])
            result = blindtest.grade(t, answer)
            t |= dict(state="passed" if result["passed"] else "failed", result=result, answered=today())
            self.store.put("tests", test_id, t)
            r = self.reports[t["report"]]
            if result["passed"] and r["trust"] == "self-reported":
                r["trust"] = "tested"
                self.store.put("reports", r["id"], r)
                self._show()
        return dict(self._public(t), counted_on_map=r["trust"] in COUNTED)


INSTRUCTIONS = dict(
    catalogue="CSV of detections: id, visit, mjd, ra, dec, mag_r. Ten visits on five nights over a month, in a circle of 1 deg radius. 40 bodies on heliocentric orbits inside the report's "
              "distance range are hidden among asteroids, blinking stars and noise (positions good to 0.1 arcsec, geocentric ICRS with light travel time; not every body is detected in every visit). "
              "Answer with one list of detection ids per body: [[12, 873, ...], ...], at least 3 ids each. A body counts when 3 or more ids are its own and at most a quarter are not.",
    images="FITS cube, 16 exposures over 5 hours, 512 x 512 pixels of 0.4 arcsec, same pointing, WCS and zero point (ZEROPNT, counts to r) in the header, times in MJD0000 to MJD0015. "
           "Fixed stars, Gaussian noise (SKYSIG) and seeing (FWHM). 40 bodies move through the field; most are too faint for one exposure and need stacking along their paths. "
           "Answer with [ra_first, dec_first, ra_last, dec_last] in degrees for each body, at the first and last exposure. Both ends must be within 1.5 arcsec.")
assert len(MAGS)
