"""Plot historical errors from the local rehearsal, no network access."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
import numpy as np
from scripts.rubin.rubin_history import OUT


def plot():
    with (OUT/'errors.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['site']=='W84' and r['mode']=='all_three']
    def select(year,name=None):
        return [float(r['error_arcsec'])/60 for r in rows
                if r['date'].startswith(str(year)) and (not name or r['name']==name)]

    years = np.arange(2013,2026)
    names = sorted({r['name'] for r in rows},key=lambda n:np.median(select(2016,n)))
    fig,(ax,bar)=plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={'width_ratios':[1.3,1]})
    ink,teal,blue='#152d40','#007e76','#3264a1'
    fig.subplots_adjust(left=.07,right=.94,bottom=.2,top=.76,wspace=.48)
    fig.text(.03,.915,'How far did the three-night predictions miss?',fontsize=19,weight='bold',color=ink)
    fig.text(.03,.855,'All measurements on the first three Rubin nights  •  12 objects  •  641 historical positions at Cerro Tololo',fontsize=11,color=ink)
    for axis in (ax,bar):
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=ink,length=0,pad=6,labelsize=9)
        axis.set_axisbelow(True)
    ax.set_title('Error by year, arcminutes (log scale)',loc='left',fontsize=12,color=ink,pad=12)
    ax.set_yscale('log')
    ax.set_ylim(.1,230)
    ax.yaxis.set_major_locator(FixedLocator([.1,1,10,60,180]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.grid(axis='y',color='#dae2e6')
    ax.set_xticks(years[::2])
    for label,data,c in [('90th percentile',[np.percentile(select(y),90) for y in years],blue),
                         ('Median',[np.median(select(y)) for y in years],ink),
                         ('Gonggong median',[np.median(select(y,'Gonggong')) for y in years],teal)]:
        ax.plot(years,data,'o-',label=label,color=c,markersize=4,lw=2)
    ax.legend(loc='lower left',frameon=False,fontsize=9)
    bar.set_title('2016 median error, arcminutes',loc='left',fontsize=12,color=ink,pad=12)
    v=[np.median(select(2016,n)) for n in names]
    bars=bar.barh(names,v,color=[teal if n=='Gonggong' else blue for n in names],height=.66)
    bar.invert_yaxis()
    bar.set_xlim(0,140)
    bar.set_xticks([0,30,60,90,120])
    bar.grid(axis='x',color='#dae2e6')
    bar.bar_label(bars,fmt='%.1f',padding=4,color=ink,fontsize=9)
    fig.text(.03,.055,'Reference: JPL Horizons (W84). Monthly samples above 30° altitude and at least 90° from the Sun. No archive images used.',color=ink,fontsize=9)
    fig.savefig(OUT/'history.png',dpi=155)


if __name__=='__main__':
    plot()
