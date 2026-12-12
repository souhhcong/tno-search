"""Robustness checks with nightly stacks and blank positions."""
from a_tracks import *
from astropy.time import Time
def night(r):return Time(int(r["mjd"]-.625)+1,format="mjd").iso[:10]
from scipy.ndimage import maximum_filter
import warnings,sys
warnings.filterwarnings('ignore',category=RuntimeWarning)
def run(label):
    rows=read(out/(label+'.json'))
    arr=np.load(out/(label+'_cutouts.npy'),mmap_mode='r')
    yy,xx=np.mgrid[-60:61,-60:61]*.3
    rad=np.hypot(xx,yy)
    sky=(rad>5)&(rad<16)
    summary=[]
    for model in ['old','new','bound']:
        for day in sorted(set(night(r) for r in rows)):
            ids=[i for i,r in enumerate(rows) if r['model']==model and night(r)==day and r['snr'] is not None]
            item=dict(model=model,day=day,n=len(ids))
            if ids:
                maps=arr[ids,4]
                stack=np.sum(np.clip(maps,-4,4),axis=0)
                noise=1.4826*np.nanmedian(abs(stack[sky]-np.nanmedian(stack[sky])))
                s=(stack-np.nanmedian(stack[sky]))/noise
                item['snr']=float(s[60,60])
                peaks=(s==maximum_filter(np.nan_to_num(s,nan=-1e5),size=5))&(rad<=1.5)&(s>=4)
                if peaks.any():
                    i,j=np.unravel_index(np.nanargmax(np.where(peaks,s,np.nan)),s.shape)
                    item.update(peak=float(s[i,j]),offset=[float(xx[i,j]),float(yy[i,j])],individual=[float(v) for v in maps[:,i,j]])
            summary.append(item)
        print(model,[(r['day'],r['n'],round(r.get('snr',0),2),r.get('peak')) for r in summary if r['model']==model])
    write(out/(label+'_nightly.json'),summary)
if __name__=='__main__':run(sys.argv[1])
