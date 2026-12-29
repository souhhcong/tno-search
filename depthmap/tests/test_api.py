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
    region = "ra=290&dec=10&mag=21&radius=2"
    assert web.get("/api/v1/check?" + region).json()["verdict"] == "open"
    assert web.get("/api/v1/check?unverified=true&" + region).json()["already_found"] > .7
