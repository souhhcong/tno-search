"""Reading the searched sky out of SkyDex posts."""
import html, re
from pathlib import Path

import numpy as np
import pytest

from app import curves as C, raster
from build import find_skydex as F, skydex

STATIC = Path(__file__).parents[1] / "static"
LINES = """Searched: RA 210.0, Dec -11.5, radius 1.0 deg
Searched: RA 350.0 to 10.0, Dec -3.0 to +3.0
Depth: g 24.7 (95%), g 25.2 (50%), best 0.80, from 500 injected objects
Distances: 30-100 au
Images: DECam, 2019-2021"""


def post(body, head="kind: trans-neptunian-object\nname: Test"):
    return F.read("test", f"---\n{head}\n---\n\n{body}")


def test_the_lines_we_ask_for_are_read():
    p = post(LINES)
    assert p["problems"] == []
    assert p["blocks"] == [dict(regions=[dict(type="circle", ra=210., dec=-11.5, radius=1.), dict(type="zone", ra=[350., 10.], dec=[-3., 3.])],
                                depth={"95": ("g", 24.7), "50": ("g", 25.2), "best": .8}, au=[30., 100.], years=[2019, 2021])]


@pytest.mark.parametrize("change", [lambda t: t.replace("-", "\N{MINUS SIGN}"), lambda t: t.replace("30-100", "30\N{EN DASH}100"),
                                    lambda t: "\n".join("- **" + x.replace(":", ":**", 1) for x in t.splitlines()), lambda t: "```\n" + t + "\n```"])
def test_other_ways_of_typing_the_lines(change):
    assert post(change(LINES))["blocks"] == post(LINES)["blocks"]


def test_both_guides_show_lines_the_script_reads():
    page = html.unescape(re.search(r'id="example">(.*?)</code>', (STATIC / "index.html").read_text(), re.S)[1])
    for text in (page, (STATIC / "llms.txt").read_text()):
        blocks = F.searched(text)
        assert len(blocks) == 1 and blocks[0]["regions"] == F.EXAMPLE
        assert list(F.problems(blocks[0])) == ["the field is the example of the Contribute page"]


def test_each_group_of_fields_keeps_its_own_depth():
    blocks = post(LINES + "\n\n" + LINES.replace("210.0", "220.0").replace("24.7", "23.7"))["blocks"]
    assert [(b["regions"][0]["ra"], b["depth"]["95"][1]) for b in blocks] == [(210, 24.7), (220, 23.7)]


@pytest.mark.parametrize("old, new, why", [
    ("Dec -11.5", "Dec -95.0", "bad field"), ("radius 1.0 deg", "somewhere", "cannot read"), ("g 24.7 (95%), ", "", "no measured depth"),
    ("g 24.7", "g 25.7", "makes no sense"), ("g 2", "Ks 2", "cannot be moved"), ("30-100 au", "far away", "no distances"), (", 2019-2021", "", "no years"),
    ("350.0 to 10.0", "10.0 to 350.0", "more than 180 degrees")])
def test_a_post_with_a_problem_is_not_ready(old, new, why):
    assert any(why in p for p in post(LINES.replace(old, new))["problems"])


def test_posts_without_an_area_or_about_something_else_are_left_out():
    assert post("One object, no field.") is None
    assert post(LINES, head="kind: exoplanet") is None
    assert post("We covered 12.5 deg² in all.")["areas"] == ["We covered 12.5 deg² in all."]


@pytest.mark.parametrize("text", ["It recovered 67% of fake objects near magnitude 23.", "The blind limit is m_50 = 26.04 there.", "95% completeness at r 24.1."])
def test_measured_depths_are_quoted(text):
    assert post("Over 3 deg². " + text)["limits"]


def test_text_of_a_post_cannot_change_the_list():
    p = post("Over 3 deg² at i < 35 <script>alert(1)</script> [x](javascript:1) | `y`")
    assert "&lt; 35" in p["areas"][0] and not set("<>[]|`") & set(p["areas"][0])


def test_positions_across_ra_zero():
    assert F.positions("a/fields.csv", "field,ra_deg,dec_deg\nA,359,-1\nB,2,1\n") == "fields.csv: 2 rows, RA 359.00 to 2.00, Dec -1.00 to +1.00"
    assert F.positions("a/fields.csv", "field,area\nA,3\n") is None


def test_an_added_post_goes_on_the_map(monkeypatch):
    p = post(LINES)
    monkeypatch.setattr(skydex, "decisions", lambda: dict(added=[p], skipped={}))
    s, = skydex.added()
    s["curves"] = [np.asarray(c) for c in s["curves"]]
    pixel, cover, row, eff = raster.raster(s)
    assert s["trust"] == "unverified" and s["url"] == "https://skydex.org/test"
    assert 115 < cover.sum() * 41252.96 / raster.NPIX < 131              # 3.1 + 119.9 square degrees
    limit, peak = C.depth(eff[0], .95)
    assert limit[0] == pytest.approx(24.0, abs=.05) and peak[0] == pytest.approx(.8, abs=.01)       # g 24.7 is r 24.0
    assert peak[C.AU.index(300)] == 0
