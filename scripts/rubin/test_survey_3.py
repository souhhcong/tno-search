"""Offline survey_3 contract tests. Only temporary catalogues."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.time import Time

from scripts.rubin import survey_3 as R

S = R.S


def tiny_export(folder):
    """Two cells, 15 distinct knowns per side and a sparse background."""
    rows = []
    labels = []
    for split in (0, 1):
        ra = next(a + .5 for a in range(360) if R.split_of(S.cell_of(np.array([a]), np.array([0])))[0] == split)
        for j in range(15):
            labels.append(f"2007 OR{j + split * 15 + 1}")
        for n in range(6):
            mjd = Time(f"2026-12-{18 + 2*n:02d}T03:00:00", scale="utc").tai.mjd
            for j in range(25):
                k = len(rows) + 1
                ss = int.from_bytes(S.pack(labels[split*15+j]).encode(), "big") if j < 15 else 0
                row = dict.fromkeys(S.COLUMNS, False)
                row.update(diaSourceId=k, diaObjectId=k, ssObjectId=ss, visit=n + 1, midpointMjdTai=mjd,
                           ra=ra + j * .005, dec=.5, raErr=.00001, decErr=.00001, band="r", psfFlux=1500.,
                           psfFluxErr=50., snr=20., reliability=.98, isNegative=j >= 20)
                rows.append(row)
    S.RECALL.write_text("designation,a_au\n" + "".join(f"{label},40\n" for label in labels))
    output = folder / "new_2026-12/parquet"
    output.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), output / "a.parquet")
    R.write(folder / "stats_2026.json", [{"f:night": str(20261218 + 2*n), "f:alerts": 50} for n in range(6)])


class Protocol(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        for ctx in (patch.object(R, "current_month", return_value="2027-01"),
                    patch.multiple(R, ROOT=self.base / "attempt", PLAN=self.base / "plan.json"),
                    patch.multiple(S, EXPORT=self.base, RECALL=self.base / "known.csv")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_freeze(self):
        S.RECALL.write_text("fixture")
        with patch.object(R, "specification", return_value={"hashes": {"file": "first"}}):
            R.freeze()
            R.verify()
            with self.assertRaises(SystemExit):
                R.freeze()
        with patch.object(R, "specification", return_value={"hashes": {"file": "changed"}}):
            with self.assertRaises(ValueError):
                R.verify()
        R.PLAN.write_text("{}")
        with self.assertRaises(ValueError):
            R.verify()

    def test_bind(self):
        tiny_export(self.base)
        with patch.object(R, "MIN_KNOWN", 16), self.assertRaises(SystemExit):
            R.bind("x")
        self.assertFalse((R.ROOT / "inputs.json").exists())
        self.assertEqual(R.bind("x"), "2026-12")
        for name in R.SPLITS:
            R.check_inputs("x", name)
        with self.assertRaises(SystemExit):
            R.bind("x")
        (R.ROOT / "inputs/validation/parquet/part.parquet").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            R.check_inputs("x", "validation")

    def test_independence_and_counts(self):
        tiny_export(self.base)
        table = R.monthly("2026-12")[0]
        a, b = R.partition(table)
        self.assertEqual(len(a), len(b))
        self.assertFalse(set(a["ra"].to_pylist()) & set(b["ra"].to_pylist()))
        with self.assertRaises(ValueError):
            R.partition(pa.concat_tables([table, table]))
        (self.base / "stats_2026.json").write_text("[]")
        with self.assertRaises(ValueError):
            R.monthly("2026-12")

    def test_locked(self):
        with self.assertRaisesRegex(SystemExit, "passed validation"):
            R.attempt("evaluation", "x")
        folder = R.ROOT / "validation"
        folder.mkdir(parents=True)
        with self.assertRaisesRegex(SystemExit, "no retries"):
            R.attempt("validation", "x")
        R.write(folder / "verdict.json", dict(passed=False))
        with self.assertRaisesRegex(SystemExit, "passed validation"):
            R.attempt("evaluation", "x")

    def test_watchdog(self):
        worker = SimpleNamespace(is_alive=lambda: True, join=lambda seconds: None, pid=1)
        with patch.object(R, "STALL", 0), patch.object(R.psutil, "Process", return_value=SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1))), self.assertRaises(TimeoutError):
            R.monitor(worker, SimpleNamespace(value=0), self.base)

    def test_per_band(self):
        old = S.brightness_p
        flux = np.array([2000., 250., 2000., 250.])
        err = flux / 20
        band = np.array(list("riri"))
        self.assertLess(old(flux, err, band), S.P_MIN)
        with R.isolated(self.base, 1):
            self.assertEqual(S.brightness_p(flux, err, band), 1.)
            self.assertEqual(R.M.SKY, (1,))
            self.assertEqual(R.P.SEED, R.SEED)
        self.assertIs(S.brightness_p, old)
