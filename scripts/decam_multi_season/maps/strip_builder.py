"""v20 streaming worker with field-wide exposure seeing and band nights.

A strip of the field-wide grid lists only the CCDs that reach it. The original
code takes an exposure's seeing from the CCDs it lists, and counts a band's
nights over the exposures that reach the map. Strips would therefore choose
different exposures, and drop bands near the field edge that a tile keeps.
fwhm.json and band_nights.json beside plan.json fix both for the whole field.
A band still needs two exposures in the strip. An exposure without a noise
estimate is left out rather than given infinite weight.
"""
import os

import metal_builder

BEFORE = '''    tick("headers")
    if not fwhms or np.median(fwhms) > TARGET_FWHM:'''
AFTER = '''    tick("headers")
    fwhms = FIELD_FWHM.get(key, []) if FIELD_FWHM is not None else fwhms
    if not fwhms or np.median(fwhms) > TARGET_FWHM:'''
PLAN = 'plan = json.load(open(os.path.join(RAW, "plan.json")))\n'
FIELD = PLAN + '''_field = os.path.join(RAW, "fwhm.json")
FIELD_FWHM = json.load(open(_field)) if os.path.exists(_field) else None
_field = os.path.join(RAW, "band_nights.json")
FIELD_NIGHTS = json.load(open(_field)) if os.path.exists(_field) else None
'''
NIGHTS = '''    nn = len(set(int(np.floor(x["mjd"] - 0.625)) for x in bx))
    if nn < 4:'''
FIELD_NIGHTS = '''    nn = len(set(int(np.floor(x["mjd"] - 0.625)) for x in bx))
    if FIELD_NIGHTS is not None:  # count the whole field, so no strip drops a band that a tile keeps
        nn = FIELD_NIGHTS.get(band, 0) if len(bx) >= 2 else 0
    if nn < 4:'''
LOOP = '''    for x, (d, s) in zip(bx, each(difference, bx, 6)):
'''
GUARD = LOOP + '''        if FIELD_NIGHTS is not None and not (np.isfinite(s) and s > 0):
            continue  # shares no pixel with another exposure of the band: no noise estimate, no weight
'''
TAG = 'tag = f"_fakes{NFAKE}" if NFAKE else ""\n'
EMPTY = """if not psis:  # field-edge strip without a usable band: one blank night marked by a NaN time
    out_mjd, psis, phis = [np.nan], [np.zeros((NY, NX), np.float32)], [np.zeros((NY, NX), np.float32)]
""" + TAG


def patch(source):
    for before, after in ((BEFORE, AFTER), (PLAN, FIELD), (TAG, EMPTY), (NIGHTS, FIELD_NIGHTS), (LOOP, GUARD)):
        if source.count(before) != 1:
            raise ValueError(f"unexpected staged code around {before[:40]!r}")
        source = source.replace(before, after)
    return source


class Builder(metal_builder.Builder):
    program = __file__


def serve():
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    from pathlib import Path

    import tile_builder
    import v20_stream

    stage = v20_stream.stage

    def field_stage(entry):
        entry = Path(entry)
        entry.write_text(patch(entry.read_text()))
        return stage(entry)

    v20_stream.stage = field_stage
    # tile_builder.serve installs a build that looks up v20_stream.stage at call time.
    tile_builder.serve()


if __name__ == "__main__":
    serve()
