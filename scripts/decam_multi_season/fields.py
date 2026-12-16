"""Cached DECam field registry and safety guardrails (E2 reserved, disk headroom)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

RESERVED_FIELDS = frozenset({"e2"})

# Matches scripts/decam_single_season/v9_search.py and scripts/decam_single_season/validated_search.py
FIELDS: dict[str, tuple[float, float, float, float, str]] = {
    "s1": (42.82, 0.0, 57680.0, 57732.0, "data/decam_single_season/s1_blind/raw"),
    "s2": (41.1937, -0.9884, 57680.0, 57724.0, "data/common/s2_raw"),
    "x1": (34.4757, -4.9295, 57680.0, 57724.0, "data/decam_single_season/v2/x1/raw"),
    "x2": (35.6645, -6.4121, 57680.0, 57724.0, "data/decam_single_season/v2/x2/raw"),
    "c1": (54.2743, -27.1116, 57680.0, 57724.0, "data/decam_single_season/v3/c1/raw"),
    "c2": (54.2743, -29.0884, 57680.0, 57724.0, "data/decam_single_season/v4/c2/short/raw"),
    "e1": (7.8744, -43.0096, 57680.0, 57724.0, "data/decam_single_season/v5/e1/raw"),
}


@dataclass(frozen=True)
class FieldConfig:
    name: str
    ra: float
    dec: float
    mjd_lo: float
    mjd_hi: float
    raw_dir: Path

    @property
    def mjd_ref(self) -> float:
        return 0.5 * (self.mjd_lo + self.mjd_hi)

    def as_tuple(self) -> tuple[float, float, float, float, str]:
        return (self.ra, self.dec, self.mjd_lo, self.mjd_hi, str(self.raw_dir))


def check_disk_reserve(min_bytes: int = 20_000_000_000, path: str | Path = ".") -> int:
    """Ensure at least min_bytes remain free on disk; return free bytes."""
    free = shutil.disk_usage(path).free
    if free < min_bytes:
        raise RuntimeError(
            f"insufficient disk headroom: {free / 1e9:.2f} GB free < {min_bytes / 1e9:.2f} GB required"
        )
    return free


def get_field(name: str, verify_files: bool = True) -> FieldConfig:
    """Return cached field config, hard-blocking reserved field e2."""
    key = name.strip().lower()
    if key in RESERVED_FIELDS:
        raise ValueError("field e2 is reserved")
    if key not in FIELDS:
        raise KeyError(f"unknown field {name!r}; available: {', '.join(sorted(FIELDS))}")
    ra, dec, lo, hi, raw_str = FIELDS[key]
    raw = Path(raw_str)
    if verify_files:
        plan_path = raw / "plan.json"
        if not plan_path.is_file():
            raise FileNotFoundError(f"missing cached plan: {plan_path}")
        plan = json.loads(plan_path.read_text())
        for exp_key, _, _, want in plan:
            for _, ext in want:
                for kind in ("img", "dqm"):
                    fp = raw / f"{exp_key}_{ext}_{kind}.fits"
                    if not fp.is_file():
                        raise FileNotFoundError(f"missing cached FITS: {fp}")
    return FieldConfig(name=key, ra=ra, dec=dec, mjd_lo=lo, mjd_hi=hi, raw_dir=raw)
