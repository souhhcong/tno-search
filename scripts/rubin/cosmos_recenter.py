"""Repeat the dense and displaced-control screen after registration to Rubin sources."""
import warnings

import numpy as np
import pandas as pd

from scripts.rubin.cosmos_measure import preflight, sample, verify
from scripts.rubin.cosmos_plan import NIGHTS
from scripts.rubin.cosmos_archive import OUT, read
from scripts.rubin.cosmos_score import analyze


def run(lead, positions):
    rows = read(OUT/f'ccds_{lead}.json')
    controls = np.load(OUT/f'{lead}.npz')
    dense = np.load(OUT/f'dense_{lead}.npz')
    shifts = np.r_[0,np.arange(-60,0,6),np.arange(6,61,6)]
    sky = np.stack([controls[r['key']] for r in rows],axis=1)[:,:,None,:]
    sky = sky + np.array([np.zeros_like(shifts),shifts])[:,None,:,None]/3600
    grid = np.stack([dense[r['key']] for r in rows],axis=1)
    bank = np.concatenate([grid,sky.reshape(2,len(rows),-1)],axis=-1)[:,:,None,:]
    with preflight(rows):
        for r in rows:
            verify(r)
        for j,r in enumerate(rows):
            loc = positions.loc[(lead,r['key'])]
            assert loc.ccd == r['ext']
            data = sample(r,bank,(loc.dx_px,loc.dy_px))
            np.save(OUT/f'aligned_dense_flux_{lead}_{j}.npy', data[:,:,:65536])
            np.save(OUT/f'aligned_flux_{lead}_{j}.npy', data[:,:,65536:].reshape(len(rows),21,8192))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        analyze(lead,True,'aligned_')


if __name__ == '__main__':
    positions = pd.read_csv(OUT/'positions.csv').set_index(['lead','exposure'])
    for lead in NIGHTS:
        run(lead, positions)
