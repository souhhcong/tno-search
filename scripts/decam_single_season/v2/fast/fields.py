import os
from pathlib import Path
import shutil
FIELDS = {
    "s1": (42.82, 0., 57680., 57732., "data/decam_single_season/s1_blind/raw"),
    "s2": (41.1937, -.9884, 57680., 57724., "data/common/s2_raw"),
    "x2": (35.6645, -6.4121, 57680., 57724., "data/decam_single_season/v2/x2/raw"),
}
FIELD = os.environ["TNO_FIELD"]
RA, DEC, LO, HI, RAW_DIR = FIELDS[FIELD]
OUT = str(Path("data/decam_single_season/v2")/FIELD/os.environ["TNO_VERSION"])
if shutil.disk_usage(".").free < 24_000_000_000:
    raise RuntimeError("disk reserve")
