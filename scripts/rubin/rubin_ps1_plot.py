"""Local diagnostic of the measured PS1 sources and held-out F51 positions."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.rubin.rubin_ps1 import ROOT, reference
from scripts.common.image_cache import images


def draw():
    visits = json.loads((ROOT/'manifest.json').read_text())
    paths = {row['stamp']:ROOT/row['path'] for row in visits}
    with (ROOT/'scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig,axes = plt.subplots(2,3,figsize=(10,7.8),facecolor='#102131')
    fig.subplots_adjust(left=.035,right=.965,top=.83,bottom=.095,hspace=.26,wspace=.07)
    fig.text(.046,.93,'Pan-STARRS   /   Known-object recovery',color='white',size=19,weight='bold')
    fig.text(.046,.88,'Each panel spans 20″ around the assisted pointing. North is up and east is left.',
             color='#c9d8e1',size=11)
    with images(*paths.values()):
        for column,key in enumerate(['Gonggong','Ritona','612584']):
            for ax,r in zip(axes[:,column],[x for x in rows if x['key']==key],strict=True):
                data,h = fits.getdata(paths[r['date']],header=True)
                w = WCS(h,naxis=2)
                sky = np.nanmedian(data)
                sigma = np.nanmedian(np.abs(data-sky))*1.4826
                ax.imshow(data,cmap='gray',origin='lower',vmin=sky-2*sigma,vmax=sky+6*sigma)
                ref = reference(key)[r['date']]
                def pos(row):
                    return w.all_world2pix([[float(row['ra']),float(row['dec'])]],0)[0]
                ax.add_patch(Circle(pos(ref),7,fill=False,ec='#ffcc54',lw=1.6))
                if r['ra']:
                    ax.plot(*pos(r),marker='+',ms=12,mew=1.6,color='#54ffe0')
                ax.set(xlim=(87.5,167.5),ylim=(87.5,167.5))
                ax.axis('off')
                ax.set_title(key+'   /   '+r['date'][:10],loc='left',color='white',size=11)
                label = f"{float(r['error']):.2f}″ offset" if r['ra'] else 'No match'
                ax.text(.04,.05,label,transform=ax.transAxes,color='white',bbox=dict(fc='#102131',ec='none',alpha=.88))
    fig.text(.046,.038,'+   Selected peak',color='#54ffe0',size=11)
    fig.text(.30,.038,'○   Published position',color='#ffcc54',size=11)
    fig.text(.68,.038,'PS1 single exposures  /  MAST',color='#c9d8e1',size=10)
    fig.savefig(ROOT/'recovery.png',dpi=140)


if __name__=='__main__':
    draw()
