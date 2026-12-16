"""Chart measured positions only. Run after the MPC replay."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
from scripts.rubin.rubin_progressive import DEST


def draw():
    with (DEST/'actual.csv').open() as src:
        rows = list(csv.DictReader(src))
    fig,axes=plt.subplots(1,2,figsize=(12,5.3))
    fig.subplots_adjust(left=.08,right=.965,bottom=.23,top=.74,wspace=.26)
    ink,teal,blue='#172f42','#007e76','#4269aa'
    fig.text(.032,.91,'What changes after the first archival match?',size=19,weight='bold',color=ink)
    fig.text(.032,.842,'Known objects   /   Start with three Rubin nights, then work backward through published measurements',
             size=11,color=ink)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink,length=0,pad=7,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dce5e8')
        ax.set_yscale('log')
    for ax,case,name,field,title in [
        (axes[0],'PS','Gonggong','error','Gonggong   /   Pan-STARRS error (arcsec)'),
        (axes[1],'W84','2016 NY210','area','2016 NY210   /   DECam search area (arcsec²)')]:
        sample=[r for r in rows if r['case']==case and r['name']==name]
        x=np.arange(len(sample))
        ax.set_title(title,loc='left',fontsize=12,color=ink,pad=13)
        for prefix,label,col,shape in [('direct_','Rubin only',blue,'o'),('','Progressive refit',teal,'s')]:
            y=[float(r[prefix+field]) for r in sample]
            ax.plot(x,y,marker=shape,linewidth=2,color=col,label=label,markersize=5)
        if field=='error':
            ax.set_xticks(x[::2],[r['date'][:4] for r in sample[::2]])
            ax.legend(loc='center right',frameon=False)
            ticks=[.1,1,10,100,1000]
        else:
            ax.set_xticks(x,[r['date'][2:10].replace('-','/') for r in sample],rotation=35,ha='right')
            ticks=[1,100,10000,1000000]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.1f}' if v<1 else f'{v:,.0f}'))
    fig.text(.032,.045,'Log scales. Each forecast precedes its measurement. Areas are nominal 95% ellipses from the linearized covariance.',color=ink,fontsize=10)
    fig.savefig(DEST/'progressive.png',dpi=145)


if __name__=='__main__':
    draw()
