"""Paired three- and four-night benchmark. No new downloads."""
import argparse
from collections import Counter
import json
import numpy as np

from scripts.rubin.rubin_pilot import DIST, FRAME, ROOT, SEED, inject, load, owner, simulate
from scripts.rubin.rubin_link import link, observer


def test(device, batches=150):
    rng = np.random.default_rng(SEED+1)
    masks = np.random.default_rng(81510)
    t0, sky = load()
    old = (-3652.5, observer(t0-3652.5, FRAME))
    distances = np.repeat(DIST,4)
    results = {k: Counter() for k in ('three','four','exact3')}
    for batch in range(batches):
        fake, _ = simulate(rng, sky, distances, old)
        mask = rng.random((7,len(distances))) < .7
        # Consume same noise stream as rubin_stress to reproduce prior masks.
        for f in fake:
            rng.normal(0,1,f.xy.shape)
        exact = np.ones_like(mask)
        for j in range(len(distances)):
            exact[masks.choice(5,2,replace=False),j] = False
        for mode, stats in results.items():
            minimum = 4 if mode == 'four' else 3
            keep = exact if mode == 'exact3' else mask
            sky_plus = inject(sky,fake,keep)
            eligible = (keep[:5].sum(axis=0)>=minimum) & keep[5:].any(axis=0)
            stats['injected'] += len(distances)
            stats['eligible'] += int(eligible.sum())
            early, found = set(), set()
            for a,b in link(sky_plus[:5],sky_plus[5:],device=device,min_nights=minimum):
                k = owner(a.ids)
                if isinstance(k,int):
                    early.add(k)
                if owner(b.ids) == 'mixed':
                    stats['mixed'] += 1
                    if len(b.ids)>len(a.ids):
                        stats['mixed_late'] += 1
                if isinstance(k,int) and owner(b.ids)==k and len(b.ids)>len(a.ids):
                    assert eligible[k]
                    found.add(k)
            stats['early'] += len(early)
            stats['clean'] += len(found)
            for k in found:
                stats[str(distances[k])] += 1
        if batch%25 == 24:
            print(batch+1, results, flush=True)
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cpu'],required=True)
    result = test(ap.parse_args().device)
    (ROOT/'simulation').mkdir(exist_ok=True)
    (ROOT/'simulation'/'three.json').write_text(json.dumps(result,indent=2)+'\n')
