"""Sensitivity checks for the unchanged catalogue linker. Paired perturbations."""
import argparse
from collections import Counter
import json

import numpy as np

from scripts.rubin.rubin_pilot import DIST, FRAME, ROOT, SEED, inject, load, owner, simulate
from scripts.rubin.rubin_link import Night, link, observer


def main(device):
    rng = np.random.default_rng(SEED+1)
    t0, sky = load()
    old = (-3652.5, observer(t0-3652.5, FRAME))
    distances = np.repeat(DIST, 4)
    result = {mode: Counter() for mode in ['random70', 'noise025']}
    for _ in range(150):
        fake, _ = simulate(rng, sky, distances, old)
        for mode, stats in result.items():
            mask = np.ones((7, len(distances)), dtype=bool)
            points = fake
            if mode == 'random70':
                mask = rng.random(mask.shape) < .7
            else:
                extra = np.sqrt(.25**2 - .12**2)
                points = [Night(n.xy + rng.normal(0,extra,n.xy.shape),n.t,n.earth,n.ids) for n in fake]
            good = (mask[:5].sum(axis=0) >= 4) & mask[5:].any(axis=0)
            stats['injected'] += len(distances)
            stats['eligible'] += int(good.sum())
            nights = inject(sky, points, mask)
            found = set()
            for a,b in link(nights[:5],nights[5:],device=device):
                k = owner(b.ids)
                if k == 'mixed':
                    stats['mixed'] += 1
                if isinstance(k,int) and len(b.ids)>len(a.ids):
                    assert good[k]
                    found.add(k)
            stats['clean'] += len(found)
    print(result)
    (ROOT/'simulation').mkdir(exist_ok=True)
    (ROOT/'simulation'/'stress.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu'],required=True)
    main(parser.parse_args().device)
