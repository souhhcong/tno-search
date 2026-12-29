"""Find SkyDex posts that searched some sky for TNOs, for a person to review.

    .venv/bin/python -B depthmap/build/find_skydex.py                      write build/skydex_review.md
    .venv/bin/python -B depthmap/build/find_skydex.py --add POST           put a ready post on the map at the next build
    .venv/bin/python -B depthmap/build/find_skydex.py --skip POST "why"    do not show a post again

Posts are other people's text: it is read as data, and nothing is added without --add.
"""
import argparse, csv, gzip, io, json, re, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from app import shapes
from app.curves import TO_R
from build.skydex import DECISIONS, decisions

REPOSITORY = "https://github.com/macrogrants/skydex.git"
PAGE = "https://skydex.org/"
REVIEW = HERE / "skydex_review.md"

NUMBER = r"([+-]?\d+(?:\.\d+)?)"
SPAN = NUMBER + r"\s*(?:to|-)\s*" + NUMBER
TOPIC = re.compile(r"trans-neptunian|kuiper|planet (?:nine|9)\b|\btnos?\b|\bkbos?\b|sednoid|outer solar system", re.I)
AREA = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:deg(?:²|\^2|2\b)|sq\.? ?deg|square[- ]degrees?)", re.I)
LIMIT = re.compile(r"(?:\b[a-zA-Z]{1,2}_?\{?(?:50|95)\b|\b(?:50|95) ?%|complete(?:ness)?|limit(?:ing)?)[^.\n]{0,30}?\b(?:1[89]|2\d|30)\.\d+"
                   r"|\d+(?:\.\d+)? ?% of (?:the )?(?:\w+ )?(?:fake|injected|planted|synthetic)\b", re.I)
TABLE = re.compile(r"field|footprint|tile|pointing|stare|image|exposure|region|chunk|census", re.I)
CIRCLE = re.compile(rf"RA {NUMBER}, Dec {NUMBER}, radius {NUMBER} deg", re.I)
BOX = re.compile(rf"RA {SPAN}, Dec {SPAN}", re.I)
EXAMPLE = [dict(type="circle", ra=150., dec=2., radius=1.5)]


def fetch(folder):
    """The text of all posts, and the tables of the ones about TNOs that may list fields."""
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPOSITORY, folder], check=True)
    git(folder, "sparse-checkout", "set", "--no-cone", "/findings/*.md")
    wanted = ["/findings/*.md", *("/" + t for tables in field_tables(folder).values() for t in tables)]
    subprocess.run(["git", "-C", folder, "sparse-checkout", "set", "--no-cone", "--stdin"], input="\n".join(wanted), text=True, check=True)


def git(folder, *command):
    return subprocess.run(["git", "-C", folder, *command], check=True, capture_output=True, text=True).stdout


def about_tnos(text):
    return bool(TOPIC.search(text.removeprefix("---").partition("\n---")[0]))


def field_tables(folder):
    tables = {}
    for path in git(folder, "ls-tree", "-r", "--name-only", "HEAD", "findings/code").splitlines():
        if path.endswith((".csv", ".tsv")) and TABLE.search(Path(path).name):
            tables.setdefault(path.split("/")[2], []).append(path)
    return {id: paths for id, paths in tables.items() if (post := Path(folder, "findings", id + ".md")).exists() and about_tnos(post.read_text(errors="replace"))}


def region(line):
    if m := CIRCLE.search(line):
        ra, dec, radius = map(float, m.groups())
        return dict(type="circle", ra=ra, dec=dec, radius=radius)
    if m := BOX.search(line):
        a, b, low, high = map(float, m.groups())
        return dict(type="zone", ra=[a, b], dec=[low, high])


def searched(text):
    """Blocks of the lines asked for on the Contribute page: fields, then the depth, distances and images they share."""
    blocks, now = [], None
    for line in text.translate(str.maketrans("−–—", "---", "*`")).splitlines():
        key, _, value = line.strip(" -\t").partition(":")
        key, value = key.lower(), value.strip()
        if key == "searched":
            if now is None or len(now) > 1:
                now = dict(regions=[])
                blocks.append(now)
            now["regions"].append(region(value) or value)
        elif now and key == "depth":
            now["depth"] = {level: (band, float(mag)) for band, mag, level in re.findall(r"(\w+) (\d+(?:\.\d+)?) \((95|50)%\)", value)}
            if best := re.search(r"\bbest (\d*\.?\d+)", value, re.I):
                now["depth"]["best"] = float(best[1])
        elif now and key == "distances" and (m := re.search(SPAN + r"\s*au", value, re.I)):
            now["au"] = [float(x) for x in m.groups()]
        elif now and key == "images" and (years := re.findall(r"\b(?:19|20)\d\d\b", value)):
            now["years"] = [min(map(int, years)), max(map(int, years))]
    return blocks


def problems(block):
    """What stops a block from going on the map."""
    if block["regions"] == EXAMPLE:
        yield "the field is the example of the Contribute page"
    for r in block["regions"]:
        if isinstance(r, str):
            yield f"cannot read the field “{plain(r)}”"
            continue
        try:
            shapes.check(r)
        except Exception as error:
            yield f"bad field: {plain(error)}"
        else:
            if r["type"] == "zone" and (r["ra"][1] - r["ra"][0]) % 360 > 180:
                yield "a field is more than 180 degrees wide in RA"
    d = block.get("depth", {})
    if not {"95", "50", "best"} <= d.keys():
        yield "no measured depth (95%, 50% and best)"
    elif d["95"][0] != d["50"][0] or d["95"][0] not in TO_R:
        yield f"band {plain(d['95'][0])} cannot be moved to r"
    elif not (17 <= d["95"][1] < d["50"][1] <= 30 and 0 < d["best"] <= 1):
        yield "the depth makes no sense"
    if "au" not in block:
        yield "no distances"
    elif not 0 < block["au"][0] < block["au"][1]:
        yield "the distances make no sense"
    if "years" not in block:
        yield "no years"


def footprints(head):
    """Areas in SkyDex's own sky map. They come without a depth."""
    sky = (head.get("viewer_data") or {}).get("sky_map") or {}
    for f in sky.get("footprints") or []:
        if isinstance(f, dict) and {"ra_min", "ra_max", "dec_min", "dec_max"} <= f.keys():
            yield f"RA {f['ra_min']} to {f['ra_max']}, Dec {f['dec_min']} to {f['dec_max']}"


def positions(name, text):
    """Where the rows of a table are, if it has positions in degrees."""
    table = csv.DictReader(io.StringIO(text), delimiter="\t" if name.endswith("tsv") else ",")
    columns = {c.lower().strip(): c for c in table.fieldnames or [] if c}
    ra, dec = (next((columns[c] for c in columns if re.fullmatch(rf"{k}(_?(deg|center|centre|c|0|j2000|icrs|mean))*|(center|centre|field|mean)_{k}(_deg)?", c)), None) for k in ("ra", "dec"))
    if not ra or not dec:
        return None
    places = []
    for row in table:
        try:
            places.append((float(row[ra]) % 360, float(row[dec])))
        except (TypeError, ValueError):
            pass
    if not places:
        return None
    a, d = np.array(places).T
    order = np.sort(a)
    gap = np.diff(np.r_[order, order[0] + 360]).argmax()
    west, east = order[(gap + 1) % len(order)], order[gap]
    return f"{Path(name).name}: {len(places)} rows, RA {west:.2f} to {east:.2f}, Dec {d.min():+.2f} to {d.max():+.2f}"


def plain(text, most=170):
    """Text of a post, made safe to show in a Markdown list."""
    text = re.sub(r"[`*_\[\]|\\]", "", re.sub(r"\s+", " ", str(text))).strip()
    text = text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + "…"
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def quotes(pattern, text, most=3):
    """The first matches with the words around them, each from a single paragraph."""
    out = []
    for m in pattern.finditer(text):
        before, after = text[max(0, m.start() - 60):m.start()], text[m.end():m.end() + 40]
        q = plain(before.rpartition("\n\n")[2] + m[0] + after.partition("\n\n")[0])
        if not any(m[0] in o for o in out):
            out.append(q)
        if len(out) == most:
            break
    return out


def read(id, text, tables=()):
    """What a post says about the sky it searched, or None if it is not about TNOs or names no area."""
    head, _, body = text.removeprefix("---").partition("\n---")
    if not TOPIC.search(head):
        return None
    try:
        info = yaml.safe_load(head)
    except yaml.YAMLError:
        info = None
    info = info if isinstance(info, dict) else {}
    blocks = searched(body)
    places = [f"footprint: {plain(f)}" for f in footprints(info)] + [p for name, content in tables if (p := positions(name, content))]
    areas = quotes(AREA, "\n\n".join([*(str(info.get(k) or "") for k in ("claim", "name", "short_description")), body]))
    if not (blocks or places or areas):
        return None
    why = [p for b in blocks for p in problems(b)] if blocks else ["no “Searched” line"]
    coords = info.get("coords") if isinstance(info.get("coords"), dict) else {}
    near = f"RA {coords['ra_deg']}, Dec {coords['dec_deg']}" if all(isinstance(coords.get(k), (int, float)) for k in ("ra_deg", "dec_deg")) else None
    return dict(id=id, name=plain(info.get("name") or id, 80), author=plain(info.get("discoverer") or "unknown", 60), date=plain(info.get("discovered_date") or ""),
                kind=plain(info.get("claim_type") or ""), blocks=blocks, places=places, areas=areas, limits=quotes(LIMIT, body), near=near, problems=why)


def handled():
    """Posts that are on the map, listed as missing from it, or decided on."""
    with gzip.open(HERE.parent / "data" / "surveys.json.gz") as f:
        data = json.load(f)
    linked = {s["url"].removeprefix(PAGE) for k in ("surveys", "coverage_only", "missing") for s in data[k] if (s.get("url") or "").startswith(PAGE)}
    made = decisions()
    return linked | made["skipped"].keys() | {p["id"] for p in made["added"]}


def find(folder, skip=()):
    tables = field_tables(folder)
    for path in sorted(Path(folder, "findings").glob("*.md")):
        if path.stem in skip or path.stem.startswith("_"):
            continue
        texts = [(t, Path(folder, t).read_text(errors="replace")) for t in tables.get(path.stem, [])]
        if post := read(path.stem, path.read_text(errors="replace"), texts):
            yield post


def entry(p):
    yield f"### [{p['name']}]({PAGE}{p['id']})"
    yield ""
    yield f"- Post: `{p['id']}`, {p['author']}, {p['date']}, {p['kind']}"
    for b in p["blocks"]:
        yield f"- Searched: {len(b['regions'])} fields, {plain(json.dumps(b, ensure_ascii=False).replace('[', '(').replace(']', ')'), 400)}"
    yield from (f"- Positions: {x}" for x in p["places"])
    yield from (f"- Area: “{x}”" for x in p["areas"])
    yield from (f"- Depth: “{x}”" for x in p["limits"])
    if p["near"] and not p["places"] and not p["blocks"]:
        yield f"- Object at {p['near']}"
    if p["blocks"] and p["problems"]:
        yield f"- Missing: {'; '.join(dict.fromkeys(p['problems']))}"
    yield ""


def report(posts, commit):
    posts = sorted(posts, key=lambda p: p["date"], reverse=True)
    ready = [p for p in posts if not p["problems"]]
    by_hand = [p for p in posts if p["problems"] and (p["blocks"] or p["areas"])]
    unlikely = [p for p in posts if p["problems"] and not (p["blocks"] or p["areas"])]
    return "\n".join([
        "# SkyDex posts to review", "", f"From commit {commit[:8]} of macrogrants/skydex. Made by `build/find_skydex.py`; do not edit.", "",
        "Quotes are the authors' words, not checked. An area may be the surroundings of a find and not a search.", "",
        f"## Ready to add ({len(ready)})", "", "Fields and depth are given in the lines that the Contribute page asks for.", "", *(x for p in ready for x in entry(p)),
        f"## Name an area ({len(by_hand)})", "", "To put one on the map, its fields and depth must be read by hand.", "", *(x for p in by_hand for x in entry(p)),
        f"## Only list positions ({len(unlikely)})", "", "Mostly images of one known object.", "",
        *(f"- [{p['name']}]({PAGE}{p['id']}) (`{p['id']}`, {p['kind']}): {'; '.join(p['places'])}" for p in unlikely), ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--posts", help="a checkout of macrogrants/skydex to read, in place of a fresh download")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--add", metavar="POST")
    choice.add_argument("--skip", nargs=2, metavar=("POST", "WHY"))
    args = parser.parse_args()
    made = decisions()
    if args.skip:
        made["skipped"][args.skip[0]] = args.skip[1]
    else:
        with tempfile.TemporaryDirectory() as temporary:
            folder = args.posts or temporary
            if not args.posts:
                fetch(folder)
            posts, commit = list(find(folder, handled())), git(folder, "rev-parse", "HEAD").strip()
        if not args.add:
            REVIEW.write_text(report(posts, commit))
            print(f"{len(posts)} posts to review, {sum(not p['problems'] for p in posts)} ready: {REVIEW}")
            return
        post = next((p for p in posts if p["id"] == args.add), None)
        if not post:
            sys.exit(f"{args.add}: no such post to review")
        if post["problems"]:
            sys.exit(f"{args.add} cannot be added: " + "; ".join(post["problems"]))
        made["added"].append({k: post[k] for k in ("id", "name", "author", "blocks")} | dict(commit=commit))
        print("Run build_surveys.py --refresh-fields to put it on the map.")
    DECISIONS.write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
