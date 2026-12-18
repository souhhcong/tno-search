"""Plot representative registered predictions over verified local DECam images."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from scripts.rubin.cosmos_archive import OUT, read
from scripts.rubin.cosmos_measure import files, preflight, verify


def plot():
    locations = pd.read_csv(OUT/'positions.csv').set_index(['lead','exposure'])
    leads = [315,245,231,185]
    rows = [read(OUT/f'ccds_{lead}.json')[0] for lead in leads]
    fig, axes = plt.subplots(1,4,figsize=(12,6.9),layout='constrained')
    with preflight(rows):
        for row in rows:
            verify(row)
        for ax, lead, row in zip(axes,leads,rows):
            key = row['key']
            pos = locations.loc[lead,key]
            with fits.open(files(row)['img']) as hdus:
                w = WCS(hdus[1].header)
                data = hdus[1].data.astype(float)
            with np.load(OUT/f'dense_{lead}.npz') as paths:
                x,y = w.all_world2pix(*paths[key],1)
            med = np.nanmedian(data)
            sigma = 1.4826*np.nanmedian(abs(data-med))
            h,b = data.shape
            ax.imshow(data,origin='lower',extent=(.5,b+.5,.5,h+.5),cmap='gray',
                      vmin=med-1.5*sigma,vmax=med+6*sigma)
            ax.scatter(x+pos.dx_px,y+pos.dy_px,s=.35,c='#00fafa',alpha=.15,linewidths=0)
            for color, width in [('black',4),('#ffad29',2)]:
                ax.plot(pos.x_fits+pos.dx_px,pos.y_fits+pos.dy_px,'+',ms=16,mew=width,color=color)
            ax.set(xlim=(.5,b+.5),ylim=(.5,h+.5),xlabel='FITS x (pixels)',
                   title=f'{lead} AU  /  {pos.ccd}\n{pos.utc[:19].replace("T"," ")} UTC')
            ax.tick_params(labelsize=8)
    axes[0].set_ylabel('FITS y (pixels)')
    fig.suptitle('DECam predictions   •   Cyan shows sampled orbits on the CCD   /   Orange cross marks the nominal fit',fontsize=14)
    fig.savefig(OUT/'locations.png',dpi=160)


if __name__ == '__main__':
    plot()
