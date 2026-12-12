"""Exploratory stack centroid, not a reportable position."""
from a_nights import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates

def measure(label):
    rows=read(out/(label+'.json'))
    arr=np.load(out/(label+'_cutouts.npy'),mmap_mode='r')
    result=[]
    for row in read(out/(label+'_nightly.json')):
        if 'peak' not in row:continue
        model=row['model']
        ids=[i for i,r in enumerate(rows) if r['model']==model and night(r)==row['day'] and r['snr'] is not None]
        tm=np.mean([rows[i]['mjd'] for i in ids])
        cube=arr[ids,4]
        stack=np.sum(np.clip(cube,-4,4),axis=0)
        width=rows[ids[0]]['target']/2.355*np.sqrt(2)
        y,x=np.mgrid[-9:10,-9:10]*.3
        def psf(a,b):return np.exp(-.5*((x-a)**2+(y-b)**2)/width**2)
        def fit(img,start):
            def f(z):
                a,b,h,c=z
                return (c+h*psf(a,b)-img).ravel()
            return least_squares(f,[*start,np.ptp(img),np.median(img)],bounds=([-2,-2,0,-np.inf],[2,2,np.inf,np.inf])).x
        z=fit(stack[51:70,51:70],row['offset'])
        tests=[]
        for j in range(15,106,12):
            for i in range(15,106,12):
                if np.hypot(i-60,j-60)<22:continue
                cut=stack[j-9:j+10,i-9:i+10]
                if np.isfinite(cut).all():tests.append(fit(cut+z[2]*psf(0,0),[0,0])[:2])
        q=tracks[model] if model!='bound' else np.array(read(out/'tracks.json')['new']['bound'])
        ra,dec=w.pixel_to_world_values(*(predict([tm],q)[0]+z[:2]))
        item=dict(model=model,mjd=float(tm),offset=z[:2].tolist(),ra=float(ra),dec=float(dec),local_trials=len(tests),
                  noise_rms_arcsec=np.sqrt(np.mean(np.array(tests)**2,axis=0)).tolist() if tests else None)
        print(item)
        result.append(item)
    write(out/(label+'_centroids.json'),result)
if __name__=='__main__':measure(sys.argv[1])
