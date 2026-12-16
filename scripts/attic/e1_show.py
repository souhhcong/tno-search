"""Display matched-filter maps around fixed E1 predictions, with no re-centering."""
import numpy as np
from astropy.time import Time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from e1_followup import ROOT, read, Motion
from html import escape
rows=read(ROOT/'results.json')
tasks=read(ROOT/'predictions.json')
def date(t):
    return Time(t,format='mjd').iso[5:10]
fig,axs=plt.subplots(3,5,figsize=(11,7.4))
fig.subplots_adjust(left=.145,right=.985,top=.85,bottom=.13,wspace=.07,hspace=.2)
fig.text(.025,.945,'E1   /   Five follow-up nights',fontsize=19,weight='bold')
fig.text(.025,.903,'2016 UTC     •     Nightly matched-filter maps     •     Rings mark predicted positions     •     30″ per panel',fontsize=11)
for n,(tile,i,arm) in enumerate([('t-02-04',1,'old'),('t+02+03',0,'old'),('t+02+03',0,'new')]):
    task=tasks[tile]
    p=next(p for p in task['peaks'] if p['index']==i)
    row=next(r for r in rows if r['tile']==tile and r['index']==i)
    with np.load(ROOT/tile/'seed_0/nightly.npz') as z:
        t=z['mjd']
        xy=Motion(t,float(z['ref']),task['point']).track(np.array(p[arm]))*np.array([-1,1])/float(z['pix'])+np.array([z['nx'],z['ny']])/2-.5
        psi,phi=z['psi'],z['phi']
    axs[n,0].set_ylabel(tile+' #'+str(i)+'\n'+('Original' if arm=='old' else 'Refined'),rotation=0,ha='right',va='center',labelpad=10,fontsize=11)
    for j,ax in enumerate(axs[n]):
        x,y=xy[j]
        yy,xx=np.mgrid[-30:31,-30:31]
        a,b=[map_coordinates(img[j],[yy+y,xx+x],order=1) for img in (psi,phi)]
        snr=np.divide(a,np.sqrt(b),out=np.full_like(a,np.nan),where=b>0)
        np.testing.assert_allclose(snr[30,30],row['snr_per_night'][int(arm=='new')][j],atol=1e-4)
        ax.imshow(snr,origin='lower',vmin=-4,vmax=6,cmap=plt.get_cmap('gray').with_extremes(bad='#36546a'))
        ax.add_patch(plt.Circle((30,30),5,fill=False,color='#ffac30',lw=1.25))
        ax.text(.04,.04,f'{snr[30,30]:+.2f}',transform=ax.transAxes,color='white',bbox=dict(facecolor='black',alpha=.8,edgecolor='none',pad=2))
        ax.set_xticks([]);ax.set_yticks([])
        if n==0: ax.set_title(Time(t[j],format='mjd').datetime.strftime('%d %b'))
fig.text(.025,.06,'Numbers show signal-to-noise at the ring center. White is ≥ +6, black is ≤ −4, and blue indicates no usable data.',fontsize=10)
fig.savefig(ROOT/'followup.png',dpi=135)
dates=sorted(set(date(t) for r in rows for t in r['mjd']))
table=['<!doctype html><meta charset=utf-8><title>E1 follow-up</title><style>body{font:16px system-ui;max-width:1050px;margin:3em auto}td,th{padding:7px 10px;text-align:right}table{border-collapse:collapse;font-variant-numeric:tabular-nums}tr:nth-child(even){background:#eff4f6}td:first-child{text-align:left}strong{color:#006452}</style><h1>E1 follow-up · 2016 UTC</h1><p>All 36 peaks remain unconfirmed. Each row shows signal-to-noise at a fixed prediction. A dash means missing coverage. Bold values reach +3, a screening guide only. The combined score caps each night at ±4 and weights by image quality. The minimum for evaluation is three usable nights.</p>']
for status,title in [(True,'At least three nights'),(False,'Insufficient coverage')]:
    table.append('<h2>'+title+'</h2><table><tr><th>Tile and index<th>Prediction<th>'+'<th>'.join(dates)+'<th>Combined')
    for r in sorted(rows,key=lambda r:-max(r['scores'])):
        if r['eligible']!=status:continue
        for k in range(2 if r['status']=='fit' else 1):
            vals={date(t):v for t,v in zip(r['mjd'],r['snr_per_night'][k])}
            table.append(f"<tr><td>{escape(r['tile'])} #{r['index']}<td>{['Original','Refined'][k]}")
            for d in dates:
                v=vals.get(d)
                table.append('<td>'+('—' if v is None else f'<strong>{v:+.2f}</strong>' if v>=3 else f'{v:+.2f}'))
            table.append('<td>'+(f"{r['scores'][k]:+.2f}" if status else '—'))
    table.append('</table>')
(ROOT/'nights.html').write_text(''.join(table))
