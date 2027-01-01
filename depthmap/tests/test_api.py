import numpy as np
import pytest
from fastapi.testclient import TestClient

import solvers

FIELD = dict(name="Test field", regions=[dict(type="circle", ra=278, dec=-5, radius=1.5)], depth=dict(band="r", m95=24., m50=24.4, peak=.9), au=[30, 100], years=[2020, 2021],
             method="Synthetic report for the test suite.")


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    import os
    os.environ["DEPTHMAP_STORE"] = str(tmp_path_factory.mktemp("store") / "store.json")
    os.environ["ADMIN_KEY"] = "admin-" + "x" * 30
    from app import main
    main.service.limits.use = lambda *a: None
    with TestClient(main.app) as client:
        yield client


def join(web, name="tester"):
    return dict(Authorization="Bearer " + web.post("/api/v1/register", json=dict(name=name, kind="agent")).json()["key"])


def test_known_places(web):
    des = web.get("/api/v1/depth?ra=30&dec=-30&au=300").json()
    assert des["searches"][0]["id"] == "des" and 23 < des["r95"] < 23.4 and des["r50"] > des["r95"]
    near, far = (web.get(f"/api/v1/depth?ra=61&dec=19&au={a}").json() for a in (45, 600))
    assert "ps1" not in [s["id"] for s in near["searches"]] and "ps1" in [s["id"] for s in far["searches"]]
    assert web.get("/api/v1/check?ra=30&dec=-30&mag=22.5&radius=2").json()["verdict"] == "searched"
    assert web.get("/api/v1/check?ra=30&dec=-30&mag=25&radius=2").json()["verdict"] == "open"


def test_map_agrees_with_points(web):
    from app import healpix
    raw = np.frombuffer(web.get("/api/v1/map?layer=depth95&au=45").content, np.uint8)
    assert len(raw) == 196608
    r = np.random.default_rng(4)
    close = []
    for p in r.choice(np.flatnonzero(raw), 60, replace=False):
        ra, dec = healpix.pix2ang(128, p)
        d = web.get(f"/api/v1/depth?ra={ra}&dec={dec}&au=45").json()["r95"]
        close.append(d is not None and abs(17 + (int(raw[p]) - 1) / 20 - d) < .06)
    assert np.mean(close) > .9          # pixels at the edge of a footprint can differ from their centre


def test_gaps_are_open(web):
    for g in web.get("/api/v1/gaps?mag=23&au=45&limit=5").json()["gaps"]:
        c = web.post("/api/v1/check", json=dict(regions=[dict(type="circle", ra=g["ra"], dec=g["dec"], radius=1)], mag=23)).json()
        assert c["already_found"] < .5


@pytest.mark.parametrize("change,why", [
    (dict(depth=dict(m95=24, m50=23)), "m50 must"), (dict(depth=dict(band="K", m95=24)), "band"), (dict(au=[100, 30]), "au must"), (dict(au=[10, 20]), "at least one map distance"),
    (dict(regions=[]), "regions"), (dict(regions=[dict(type="circle", ra=1, dec=2)]), "radius must"), (dict(evidence_url="javascript:alert(1)"), "evidence_url"), (dict(surprise=1), "surprise")])
def test_bad_reports_say_why(web, change, why):
    a = web.post("/api/v1/reports", json=FIELD | change, headers=join(web))
    assert a.status_code == 422 and why in a.json()["error"], a.text


def test_report_life(web):
    key, other = join(web), join(web, "someone else")
    assert web.post("/api/v1/reports", json=FIELD).status_code == 401
    r = web.post("/api/v1/reports", json=FIELD, headers=key).json()
    assert r["trust"] == "self-reported" and r["area_deg2"] == pytest.approx(7.07, rel=.05) and r["r95"] == pytest.approx(24, abs=.03)
    assert "account" not in r and "account" not in str(web.get("/api/v1/reports").json())
    place = "/api/v1/depth?ra=278&dec=-5"
    def shown(q=""):
        d = web.get(place + q).json()
        return d["r95"], [s["counted"] for s in d["searches"] if s["id"] == r["id"]]
    before = shown()
    assert before[1] == [False] and (before[0] or 0) < 22           # visible, not counted
    assert shown("&unverified=true") == (r["r95"], [True])
    assert web.post(f"/api/v1/reports/{r['id']}/tests", json=dict(kind="catalogue"), headers=other).status_code == 403
    t = web.post(f"/api/v1/reports/{r['id']}/tests", json=dict(kind="catalogue"), headers=key).json()
    assert "seed" not in str(t) and web.post(f"/api/v1/reports/{r['id']}/tests", json=dict(kind="catalogue"), headers=key).status_code == 409
    text = web.get(t["data"]).text
    assert text.startswith("id,visit") and web.post(t["answer_to"], json=dict(answer=[["x"]]), headers=key).status_code == 422
    links = solvers.link_catalogue(text, 1 / np.linspace(1 / 29, 1 / 104, 26))
    done = web.post(t["answer_to"], json=dict(answer=links), headers=key).json()
    assert done["state"] == "passed" and done["counted_on_map"], done
    assert web.post(t["answer_to"], json=dict(answer=links), headers=key).status_code == 409
    assert shown() == (r["r95"], [True])
    assert "seed" not in web.get(f"/api/v1/reports/{r['id']}").text
    assert web.delete(f"/api/v1/reports/{r['id']}", headers=other).status_code == 403
    assert web.delete(f"/api/v1/reports/{r['id']}", headers=key).status_code == 200 and shown()[1] == []


def test_three_failures_and_plans(web):
    key = join(web)
    r = web.post("/api/v1/reports", json=FIELD, headers=key).json()
    for i in range(3):
        t = web.post(f"/api/v1/reports/{r['id']}/tests", json=dict(kind="catalogue"), headers=key).json()
        assert web.post(t["answer_to"], json=dict(answer=[]), headers=key).json()["state"] == "failed"
    assert web.post(f"/api/v1/reports/{r['id']}/tests", json=dict(kind="images"), headers=key).status_code == 409
    assert web.get("/api/v1/depth?ra=278&dec=-5").json()["r95"] != r["r95"]
    p = web.post("/api/v1/reports", json=FIELD | dict(status="planned", name="Next month"), headers=key).json()
    near = web.get("/api/v1/check?ra=279.5&dec=-5&mag=24&radius=1").json()
    assert [x["id"] for x in near["planned"]] == [p["id"]] and web.get("/api/v1/check?ra=100&dec=-5&mag=24").json()["planned"] == []
    admin = dict(Authorization="Bearer admin-" + "x" * 30)
    assert web.post(f"/api/v1/reports/{r['id']}/trust", json=dict(trust="tested"), headers=key).status_code == 403
    assert web.post(f"/api/v1/reports/{r['id']}/trust", json=dict(trust="tested"), headers=admin).json()["trust"] == "tested"
    for x in (r, p):
        assert web.delete(f"/api/v1/reports/{x['id']}", headers=admin).status_code == 200


def test_pages_and_guide(web):
    assert "check_region" in web.get("/llms.txt").text and web.get("/openapi.json").status_code == 200 and web.get("/").status_code == 200
    assert web.get("/../app/main.py").status_code == 404 and web.get("/nothing").status_code == 404
    first = web.get("/api/v1/map")
    assert web.get("/api/v1/map", headers={"If-None-Match": first.headers["etag"]}).status_code == 304
    assert web.post("/api/v1/check", content=b"x" * 2_100_000).status_code == 413


def test_limits():
    from app.service import Limits, Problem
    l = Limits()
    for _ in range(3):
        l.use("a", "me", 3, 60)
    l.use("a", "you", 3, 60)
    with pytest.raises(Problem):
        l.use("a", "me", 3, 60)


def test_footprint_of_one_search(web):
    r = web.get("/api/v1/searches/des/pixels")
    assert r.status_code == 200 and len(r.content) == 196608 and max(r.content) == 100
    assert web.get("/api/v1/searches/nothing/pixels").status_code == 404


def test_page_and_its_files_are_served(web):
    for name, start in [("", "<!doctype html>"), ("app.js", '"use strict"'), ("style.css", ":root")]:
        assert web.get("/" + name).text.startswith(start)
    assert web.get("/main.py").status_code == 404


def test_body_of_unknown_length_is_refused(web):
    assert web.post("/api/v1/check", content=iter([b"{}"])).status_code == 411


def test_unverified_surveys_count_only_on_request(web):
    places = dict(milky_way="ra=290&dec=10&au=45", subaru="ra=197.87&dec=-1.34&au=150", gaia="ra=150&dec=80&au=300")
    for place, query in places.items():
        off, on = (web.get(f"/api/v1/depth?{query}&unverified={u}").json() for u in ("false", "true"))
        mine = [s for s in off["searches"] if s["trust"] == "unverified"]
        assert mine and not any(s["counted"] for s in mine) and all(s["url"].startswith("https://skydex.org/") for s in mine), place
        assert (on["r95"] or 0) > (off["r95"] or 0), place
    a, b = (np.frombuffer(web.get(f"/api/v1/map?layer=found&mag=20&au=45&unverified={u}").content, np.uint8).astype(int) for u in ("false", "true"))
    assert (b >= a).all() and (b > a).any()
    region = "ra=290&dec=10&mag=21&radius=2&motion=false"
    assert web.get("/api/v1/check?" + region).json()["verdict"] == "open"
    assert web.get("/api/v1/check?unverified=true&" + region).json()["already_found"] > .7


def test_discovery_fields(web):
    import csv
    from pathlib import Path
    with (Path(__file__).parents[1] / "build/discovery.csv").open() as f:
        fields = list(csv.DictReader(f))
    assert len(fields) == 45
    for field in fields:
        data = web.get("/api/v1/depth", params=dict(ra=field["ra"], dec=field["dec"], au=45)).json()
        hit = next(s for s in data["searches"] if s["id"] == field["survey"])
        r50 = float(field["half"]) + {"g": -.7, "R": .1, "r": 0, "VR": 0, "V": -.28}[field["band"]]
        assert hit["r50"] == pytest.approx(r50, abs=.02)
        assert hit["depth_only"] and hit["sets_depth"] and not hit["counted"]
        assert data["r50"] >= r50 - .02


def test_hits_fields(web):
    near, far = (web.get(f"/api/v1/depth?ra=138.3798&dec=-6.3013&au={au}").json() for au in (45, 150))
    row = next(s for s in near["searches"] if s["id"] == "hits")
    assert row["r50"] == pytest.approx(24.1 - .7, abs=.02) and not row["counted"]
    assert "hits" not in [s["id"] for s in far["searches"]]


def test_roman_1020_covers_its_own_candidates(web):
    candidates = [(324.6153, -34.0460), (326.0740, -38.5165), (326.1444, -38.6164), (327.0471, -43.1694), (239.7305, 6.0078), (239.7401, 6.1417)]
    for ra, dec in candidates:
        for extra, used in (("", False), ("&unverified=true", True)):
            searches = web.get(f"/api/v1/depth?ra={ra}&dec={dec}&au=45{extra}").json()["searches"]
            row = next(s for s in searches if s["id"] == "sd-roman1020")
            assert row["sets_depth"] == used and row["r50"] == pytest.approx(25.6 + .8, abs=.02)


def test_roman_bulge_covers_its_own_objects_and_only_sets_a_depth(web):
    for ra, dec in [(266.8055196, -29.4843594), (267.5596398, -30.0247543), (267.9552418, -30.1803001)]:     # GCS0390 to GCS0392
        for extra, used in (("", False), ("&unverified=true", True)):
            searches = web.get(f"/api/v1/depth?ra={ra}&dec={dec}&au=45{extra}").json()["searches"]
            row = next(s for s in searches if s["id"] == "sd-bulge")
            assert row["r50"] == pytest.approx(25.6 + 1, abs=.02) and row["sets_depth"] == used and not row["counted"]


def test_depth_only_does_not_raise_discovery_probability(web):
    from app import healpix
    a, d = 340.408333, -7.626389
    point = web.get(f"/api/v1/depth?ra={a}&dec={d}&au=45&motion=false").json()
    assert point["r50"] == 26.86 and dict(point["found"])[25.] == 0
    assert "fgh09" not in [s["id"] for s in web.get(f"/api/v1/depth?ra={a}&dec={d}&au=300").json()["searches"]]
    region = web.get(f"/api/v1/check?ra={a}&dec={d}&mag=25&radius=0.2").json()
    assert region["verdict"] == "open"
    assert next(s for s in region["searches"] if s["id"] == "fgh09")["found_at_mag"] is None
    pixel = int(healpix.ang2pix(128, a, d))
    assert web.get("/api/v1/map?layer=found&mag=25&au=45&motion=false").content[pixel] == 0
    assert web.get("/api/v1/map?layer=depth50&au=45").content[pixel] >= 197


def test_overlapping_nights_and_distant_fields(web):
    near = web.get("/api/v1/depth?ra=353.20607&dec=-2.52153&au=45").json()
    row = next(s for s in near["searches"] if s["id"] == "deep-night")
    assert row["r50"] == 26.01 and row["peak"] == .81 and not row["counted"]
    for au in (45, 150, 300, 600):
        d = web.get(f"/api/v1/depth?ra=43.42&dec=5.05934&au={au}").json()
        cols = {s["id"]: s for s in d["searches"]}
        assert ("cneos14" in cols) == (au >= 300)
        if au >= 300:
            assert cols["cneos14"]["r50"] == 21.59


def test_new_skydex_fields_are_opt_in(web):
    for key, ra, dec in [("sd-scl2241", 340.416538, -9.499967), ("sd-go7700", 210.951, -11.5804)]:
        base = f"/api/v1/depth?ra={ra}&dec={dec}&au=45"
        off, on = (web.get(base + suffix).json() for suffix in ("", "&unverified=true"))
        for result in (off, on):
            row = next(s for s in result["searches"] if s["id"] == key)
            assert row["trust"] == "unverified" and not row["counted"]
            assert row["sets_depth"] == (result is on)
        assert on["r50"] > (off["r50"] or 0)
        assert on["r50_lower_bound"] == (key == "sd-go7700")


@pytest.mark.parametrize("key, ra, dec, au, r95, r50, peak", [
    ("sd-xmmlss", 35.65, -4.85, 45, 27.3, 27.6, 1.), ("sd-xmmlss", 33.9298, -5.579, 45, 25.9, 27.3, .96), ("sd-cosmos14", 150.25, 2.23, 45, 26.1, 26.9, .69), ("sd-cosmos14", 150.25, 2.23, 150, 26.1, 26.8, .70),
    ("sd-wbl360", 177.30, -3.65, 600, 25.2, 26.2, .81), ("sd-m31", 8.8886, 39.3223, 45, 23.1, 24.0, .67),
    ("sd-xmmstack", 35.65, -4.85, 45, 27.87, 28.31, .75), ("sd-xmmstack", 35.65, -4.85, 300, 27.87, 28.31, .75)])
def test_reviewed_skydex_searches(web, key, ra, dec, au, r95, r50, peak):
    for flag, counted in (("", False), ("&unverified=true", True)):
        row = next(s for s in web.get(f"/api/v1/depth?ra={ra}&dec={dec}&au={au}{flag}").json()["searches"] if s["id"] == key)
        assert row["counted"] == row["sets_depth"] == counted
        assert (row["r95"], row["r50"], row["peak"]) == (pytest.approx(r95, abs=.06), pytest.approx(r50, abs=.06), pytest.approx(peak, abs=.04))


def test_reviewed_searches_end_where_they_were_tested(web):
    for key, ra, dec, au in [("sd-xmmstack", 35.65, -4.85, 600), ("sd-xmmstack", 38, -4.85, 45), ("sd-bulge", 268.032, -29.423, 80), ("sd-bulge", 267.2, -29.4, 45), ("sd-xmmlss", 35.65, -4.85, 300), ("sd-cosmos14", 150.25, 2.23, 300), ("sd-m31", 8.8886, 39.3223, 150), ("sd-xmmlss", 38, -4.85, 45), ("sd-cosmos14", 150.62, 1.86, 45)]:
        found = [s for s in web.get(f"/api/v1/depth?ra={ra}&dec={dec}&au={au}&unverified=true").json()["searches"] if s["id"] == key]
        assert not any(s["r95"] or s["peak"] for s in found)


def test_link_preview(web):
    page = web.get("/").text
    assert 'property="og:image" content="https://tno-depth.web.app/pictures/preview.png"' in page and "summary_large_image" in page


def test_link_preview_follows_the_view(web):
    import html, io, re
    from PIL import Image
    tag = lambda page, name: html.unescape(re.search(rf'property="{name}" content="([^"]*)"', page)[1])
    pictures = set()
    for query, words in {"view=depth&au=45": "45 au", "view=depth&au=600": "600 au (Planet Nine)", "view=found&au=600&mag=22.4": "r = 22.4", "view=found&au=600&motion=0&mag=22.4": "r = 22.4",
                         "view=depth&au=600&unverified=1": "600 au", "view=depth&au=600&ra=214.000&dec=-12.500": "RA 214.0°, Dec -12.5°"}.items():
        page = web.get("/?" + query).text
        assert words in tag(page, "og:title") and tag(page, "og:url") == "https://tno-depth.web.app/?" + query
        image = tag(page, "og:image")
        assert image == "https://tno-depth.web.app/preview.png?" + query
        r = web.get(image.removeprefix("https://tno-depth.web.app"))
        assert r.status_code == 200 and r.headers["content-type"] == "image/png" and Image.open(io.BytesIO(r.content)).size == (1200, 630)
        pictures.add(r.content)
    assert len(pictures) == 6


def test_link_preview_survives_bad_links(web):
    for query in ("view=depth&au=x&mag=nan&ra=inf&dec=95", 'view="><script>&au=600"><script>&mag=1e999', "view=found&au=50&mag=&ra=1"):
        page = web.get("/", params=query)
        assert page.status_code == 200 and "<script>" not in page.text and "au=45" in page.text
        assert web.get("/preview.png", params=query).status_code == 200


def test_pictures_for_posts(web):
    for name in ("depth-light", "depth-dark", "found-light", "found-dark", "preview"):
        r = web.get(f"/pictures/{name}.png")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png" and "max-age" in r.headers["cache-control"]
    assert web.get("/pictures/../../app/main.py").status_code == 404 and web.get("/pictures/x.png").status_code == 404


def test_coverage_overlays(web):
    inventory = web.get("/api/v1/surveys").json()
    coverage = {s["id"] for s in inventory["coverage_only"]}
    assert {"tess", "orbitsift", "ps1holman", "arrokoth"} <= coverage
    assert coverage.isdisjoint(s["id"] for s in inventory["surveys"])
    for key in coverage:
        mask = web.get(f"/api/v1/searches/{key}/pixels").content
        assert len(mask) == 196608 and set(mask) == {0, 100}
    for path in ("depth", "check?mag=22&radius=0.2&"):
        path = path + "?" if "?" not in path else path
        d = web.get(f"/api/v1/{path}ra=281.28335&dec=-20.842101&au=45").json()
        assert "arrokoth" in [s["id"] for s in d["coverage_only"]]
        assert not any(s["counted"] or s["sets_depth"] for s in d["coverage_only"])
    assert [s["id"] for s in web.get("/api/v1/depth?ra=10&dec=89").json()["coverage_only"]] == ["ps1holman", "ps1weryk"]


@pytest.mark.parametrize("key, ra, dec, au, r50, counted", [
    ("sheppard2019", 162.8292, 11.6, 80, 25.4, False),      # first row of Table 1: hsc0440, limit r 25.4
    ("patrol", 90.5042, -16, 45, 18.9, False),              # first field, f4384, 1999 January
    ("ngvs", 189.0, 12.0, 80, 24.8, False),                 # one of the filled squares, g 25.5
    ("tess-north", 60.4729, 57.1763, 150, 20.7, False),     # centre of a detector in sector 19
    ("hsc-ssp", 34.5, -5.3, 80, 24.6, True),                # XMM-LSS, the paper's first region
])
def test_searches_placed_from_archives(web, key, ra, dec, au, r50, counted):
    row = next(s for s in web.get(f"/api/v1/depth?ra={ra}&dec={dec}&au={au}").json()["searches"] if s["id"] == key)
    assert row["r50"] == pytest.approx(r50, abs=.1) and row["counted"] == counted


@pytest.mark.parametrize("key, ra, dec", [
    ("essence", 352.4705, -8.65), ("lids", 247.5, 25), ("fossil", 197.25, -7.32), ("classy", 124.3, 20.1), ("larsen2001", 14.7, 1.85),    # 1995 SN55 on 20 September 1995
    ("stripe82", 0, 0), ("ps1weryk", 120, 40), ("deep-other", 214.7, -12.3), ("nh2004", 267.4833, -23.0625), ("sd-highlat", 237.36828, 30.29872), ("sd-nscp9", 120.94, 19.47), ("sd-grb040916", 345.32, -5.6)])
def test_outlines_placed_from_archives(web, key, ra, dec):
    assert key in [s["id"] for s in web.get(f"/api/v1/depth?ra={ra}&dec={dec}").json()["coverage_only"]]


def test_placed_searches_leave_the_missing_list(web):
    d = web.get("/api/v1/surveys").json()
    placed = {s["name"] for s in d["surveys"] + d["coverage_only"]}
    assert placed.isdisjoint(m["name"] for m in d["not_on_the_map"]) and len(d["not_on_the_map"]) == 15


def test_spacewatch_repeat_visits_count_once(web):
    # Two adjacent, partially overlapping pairs in the Spacewatch pointing history.
    point = web.get("/api/v1/depth?ra=201.895767&dec=-5.333378&au=600").json()
    s = next(s for s in point["searches"] if s["id"] == "spacewatch")
    assert s["counted"] and s["peak"] == .92
    assert 20.36 < s["r50"] < 20.42
    assert 3000 < s["area"] < 4000
