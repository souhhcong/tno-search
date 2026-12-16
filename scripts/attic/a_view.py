from a_tracks import *
from astropy.time import Time
def night(r):return Time(int(r["mjd"]-.625)+1,format="mjd").iso[:10]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
def plot(label,model,name,title,subset=None):
    rows=read(out/(label+'.json'))
    a=np.load(out/(label+'_cutouts.npy'),mmap_mode='r')
    dates=sorted(set(night(r) for r in rows)) if subset is None else subset
    fig,axes=plt.subplots(len(dates),4,figsize=(8,len(dates)*1.83+1.2),squeeze=False)
    fig.subplots_adjust(left=.16,right=.985,top=1-.86/fig.get_figheight(),bottom=.48/fig.get_figheight(),wspace=.035,hspace=.04)
    fig.text(.03,1-.28/fig.get_figheight(),title,weight='bold',fontsize=14)
    fig.text(.03,1-.57/fig.get_figheight(),'Signal-to-noise at each prediction   /   18″ across   /   No recentering',fontsize=10)
    for j,day in enumerate(dates):
        axes[j,0].set_ylabel(day,rotation=0,ha='right',va='center',labelpad=7)
        counts=dict(r=0,i=1,z=2)
        for h,r in enumerate(rows):
            if night(r)!=day or r['model']!=model:continue
            b=r['band']; ax=axes[j,counts[b]];counts[b]+=1
            ax.imshow(a[h,4,30:91,30:91],origin='lower',cmap=plt.get_cmap('gray').with_extremes(bad='#33546b'),vmin=-4,vmax=6)
            ax.add_patch(Circle((30,30),5,fill=False,color='orange',lw=1))
            v=r['snr']
            ax.text(.03,.05,b+('  %+.2f'%v if v is not None else '  unavailable'),transform=ax.transAxes,color='white',bbox=dict(color='black',pad=1))
        for ax in axes[j]:
            ax.set_xticks([]);ax.set_yticks([])
            if not ax.images:ax.axis('off')
    fig.text(.03,.14/fig.get_figheight(),'Orange circles mark the predicted position. Blue masks unusable pixels. Blank panels have no exposure.',fontsize=9)
    fig.savefig(out/(name+'.png'),dpi=125)
    plt.close(fig)
if __name__=='__main__':
    plot('audit','old','discovery','Candidate A   /   2016 original track')
    plot('audit','new','refined','Candidate A   /   2016 refined track')
    plot('audit','bound','bound','Candidate A   /   2016 speed-constrained test')
    plot('audit','old','december','Candidate A   /   December follow-up',['2016-12-08','2016-12-18'])
    if (out/'extra.json').exists():
        for m in ('old','new','bound'):plot('extra',m,'extra_'+m,'Candidate A   /   Other seasons   /   '+m)
    if (out/'august.json').exists():
        for m in ('old','new','bound'):plot('august',m,'august_'+m,'Candidate A   /   August 2017   /   '+m)
