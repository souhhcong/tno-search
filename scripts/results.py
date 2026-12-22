"""Results of the search methods in one table, docs/results.csv.

    results.py                 # all tests
    results.py TEXT            # tests, methods or fields containing TEXT
    results.py --html OUT.html # the same as a page with bars

One row is one method in one test. Compare methods only within a test: they share its fakes and images there.
Empty cells were never recorded. Every new run result goes in: report scripts call record(), others are added by hand.
"""

from __future__ import annotations

import argparse
import csv
import html
from itertools import groupby
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1]/"docs/results.csv"
MEANING = {
    "test": "name of the test; its rows share fakes and images",
    "method": "the search",
    "date": "day of the result",
    "stage": "tuning, validation, evaluation or frozen test",
    "result": "pass or fail of the method under test; empty for comparisons",
    "field": "", "tiles": "", "nights": "nights or seasons searched",
    "au": "distance of the fakes", "mag": "r magnitude of the fakes",
    "fakes": "", "found": "",
    "depth50": "r magnitude where half of the fakes are found",
    "false_alarms": "shuffled peaks above the cutoff", "shuffled_deg2": "sky searched with shuffled nights",
    "false_upper95": "upper 95% limit of the false alarm rate per square degree",
    "false_basis": "set: the cutoff was chosen on these shuffles, for 5 per square degree. measured: on other shuffles",
    "seconds": "per tile", "timed": "what the seconds cover", "machine": "",
    "commit": "", "source": "where it is written up, relative to docs/", "note": "",
}
COLUMNS = tuple(MEANING)
STAGES = ("tuning", "validation", "evaluation", "frozen test")


def read(path=TABLE):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(rows, path=TABLE):
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def record(new, path=TABLE):
    """Add rows. A row of the same test and method is replaced where it stands."""
    rows = {(r["test"], r["method"]): r for r in read(path)}
    for row in new:
        if unknown := set(row)-set(COLUMNS):
            raise ValueError(f"unknown columns: {sorted(unknown)}")
        rows[row["test"], row["method"]] = dict.fromkeys(COLUMNS, "") | row
    write(rows.values(), path)


def share(row):
    return int(row["found"])/int(row["fakes"]) if row["found"] else None


def false_rate(row):
    return float(row["false_alarms"])/float(row["shuffled_deg2"]) if row["false_alarms"] else None


def false_text(row):
    rate = false_rate(row)
    if rate is None:
        return "set to 5" if row["false_basis"] == "set" else ""
    text = f"{rate:.2f}" + (" set" if row["false_basis"] == "set" else "")
    return text + (f" (<{float(row['false_upper95']):.2f})" if row["false_upper95"] else "")


def cells(row):
    part = share(row)
    return (row["method"], f"{row['found']}/{row['fakes']}" if part is not None else "", f"{part:.0%}" if part is not None else "",
            row["depth50"], false_text(row), row["seconds"], row["timed"], row["result"])


HEAD = ("method", "found", "share", "50% depth", "false/deg2", "s/tile", "timed", "result")


def tests(rows):
    """Rows of each test, in the order of the table."""
    order = {name: i for i, name in enumerate(dict.fromkeys(r["test"] for r in rows))}
    return [(name, list(group)) for name, group in groupby(sorted(rows, key=lambda r: order[r["test"]]), key=lambda r: r["test"])]


def title(row):
    return f"{row['test']}  ({row['stage']}, {row['date']}; {row['field']}, {row['au']} AU, r {row['mag']})"


def as_text(rows):
    table = [cells(r) for r in rows]
    width = [max(len(line[i]) for line in [HEAD, *table]) for i in range(len(HEAD))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(HEAD, width)).rstrip()]
    for _, group in tests(rows):
        lines += ["", title(group[0])]
        lines += ["  ".join(c.ljust(w) for c, w in zip(cells(r), width)).rstrip() for r in group]
    return "\n".join(lines)


STYLE = """body{font:14px/1.5 var(--font-sans,system-ui);margin:0;background:var(--background,#fff);color:var(--foreground,#171717)}
h2{font-size:14px;margin:22px 0 2px}p{margin:0 0 6px;color:var(--muted-foreground,#666)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:620px;table-layout:fixed}
th,td{text-align:left;padding:4px 8px 4px 0;border-bottom:1px solid var(--border,#ddd);font-variant-numeric:tabular-nums;vertical-align:middle}
th{font-weight:500;color:var(--muted-foreground,#666)}
.track{height:8px;border-radius:4px;background:var(--muted,#eee)}.bar{height:8px;border-radius:4px;background:var(--chart-1,#2563eb)}"""


def as_html(rows):
    parts = [f"<!doctype html><meta charset=utf-8><title>Search methods</title><style>{STYLE}</style>",
             "<p>Compare methods only within a test. False alarms are per square degree of shuffled sky; "
             "“set” means the cutoff was chosen on those shuffles.</p>"]
    for _, group in tests(rows):
        timed = "; ".join(dict.fromkeys(r["timed"] for r in group if r["timed"]))
        about = title(group[0]).split("  ", 1)[1].strip("()") + (f". Time: {timed}" if timed else "")
        parts.append(f"<h2>{html.escape(group[0]['test'])}</h2><p>{html.escape(about)}</p>")
        parts.append("<div class=scroll><table><tr><th style='width:26%'>Method<th style='width:20%'>Share of fakes found<th>Found<th>50% depth"
                     "<th style='width:15%'>False alarms<th>s per tile</tr>")
        for r in group:
            part = share(r)
            bar = f"<div class=track><div class=bar style='width:{part:.1%}'></div></div>" if part is not None else ""
            name, found, _, depth, false, seconds, _, _ = map(html.escape, cells(r))
            parts.append(f"<tr><td>{name}<td>{bar}<td>{found}<td>{depth}<td>{false}<td>{seconds}</tr>")
        parts.append("</table></div>")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="?", default="")
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    rows = [r for r in read() if args.text.lower() in f"{r['test']} {r['method']} {r['field']}".lower()]
    if args.html:
        args.html.write_text(as_html(rows))
    else:
        print(as_text(rows))


if __name__ == "__main__":
    main()
