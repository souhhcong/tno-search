"""Independent local pixel audit, preserving each exposure and its mask."""
from a_tracks import *
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares
import warnings,sys
warnings.filterwarnings('ignore',category=RuntimeWarning)
warnings.filterwarnings('ignore',module='astropy')
pix=.3
models=dict(tracks,bound=np.array(read(out/'tracks.json')['new']['bound']))
def scatter(a):
    return 1.4826*np.nanmedian(np.abs(a-np.nanmedian(a)))
def blur(a,s):
    b=gaussian_filter(np.isfinite(a).astype(float),s)
    return np.where(b>.98,gaussian_filter(np.nan_to_num(a),s)/np.maximum(b,1e-8),np.nan)
def project(raw,row,x0,y0,shape):
    key,im,_,want=row
    h,l=shape
    gy,gx=np.mgrid[0:h+16:16,0:l+16:16]
    ra,dec=w.pixel_to_world_values(x0+gx*pix,y0+gy*pix)
    coords=np.indices(shape)/16
    stack=np.full(shape,np.nan)
    for _,ext in want:
        if ext not in ('S23','S18','S24'):continue
        with fits.open(raw/f'{key}_{ext}_img.fits') as f:
            hdr=f[1].header
            c=WCS(hdr)
            xx,yy=c.all_world2pix(ra,dec,0)
            if xx.max()<0 or yy.max()<0 or xx.min()>=hdr['NAXIS1'] or yy.min()>=hdr['NAXIS2']:continue
            assert abs(f[0].header['MJD-OBS']+f[0].header['EXPTIME']/172800-im['mjd_obs'])<1e-6
            zp=f[0].header.get('MAGZERO') or hdr['MAGZERO']
            width=hdr['FWHM']*.263
            data=f[1].data.astype(float)
        with fits.open(raw/f'{key}_{ext}_dqm.fits') as f:
            data[f[1].data!=0]=np.nan
        y,x=[map_coordinates(k,coords,order=1) for k in [yy,xx]]
        v=map_coordinates(data,[y,x],order=1,cval=np.nan)
        good=np.isfinite(v)
        if good.any():
            stack[good]=(v[good]-np.nanmedian(v))*10**(.4*(25-zp))
    if not np.isfinite(stack).any():return stack,0
    return stack,width
def run(label,raws):
    rows=sorted([(r[0],raw,r) for raw in raws for r in read(raw/'plan.json')])
    t=np.array([r[1]['mjd_obs'] for _,_,r in rows])
    nights=(t-.625).astype(int)
    bands=np.array([r[1]['ifilter'][0] for _,_,r in rows])
    pos={k:predict(t,q) for k,q in models.items()}
    allxy=np.vstack(list(pos.values()))
    start=np.floor(allxy.min(0)-28)
    shape=tuple(np.ceil((allxy.max(0)+28-start)/pix).astype(int)[::-1])
    print(label,len(t),shape,flush=True)
    cache=out/(label+'_grid.npz')
    if not cache.exists():
        planes,widths=zip(*(project(raw,r,*start,shape) for _,raw,r in rows))
        np.savez(cache,t=t,planes=np.array(planes,dtype='f'),widths=widths,start=start)
    with np.load(cache) as z:
        assert np.array_equal(z['t'],t) and np.array_equal(z['start'],start)
        planes,widths=z['planes'],z['widths']
    target=max(1.6,np.max(widths[widths<=2.1]))
    imgs=np.stack([blur(a,np.sqrt(max(0,target**2-b**2))/(2.355*pix)) if 0<b<=2.1 else a*np.nan for a,b in zip(planes,widths)])
    sig=target/(2.355*pix)
    results=[]; stamps=[]
    yy,xx=np.mgrid[-60:61,-60:61]
    rad=np.hypot(yy,xx)*pix
    for i,(key,raw,r) in enumerate(rows):
        for k,xy in pos.items():
            x,y=(xy[i]-start)/pix
            def cut(a):return map_coordinates(a,[y+yy,x+xx],order=1,cval=np.nan)
            scene=np.stack([cut(imgs[j]) for j in np.where((bands==bands[i])&(nights!=nights[i]))[0]])
            template=np.nanmedian(scene,axis=0)
            template[np.isfinite(scene).sum(0)<2]=np.nan
            src=cut(imgs[i])
            diff=src-template
            matched=blur(diff,sig)
            sky=(rad>5)&(rad<17)
            noise=scatter(matched[sky])
            s=(matched-np.nanmedian(matched[sky]))/noise
            stamps.append(np.stack([cut(planes[i]),src,template,diff,s]))
            item=dict(key=key,mjd=t[i],date=Time(t[i],format='mjd').iso,band=bands[i],model=k,fwhm=widths[i],target=target,
                      snr=float(s[60,60]) if np.isfinite(s[60,60]) else None)
            if item['snr'] is not None:
                peaks=(s==maximum_filter(np.nan_to_num(s,nan=-1e5),size=5))&(rad<1.5)&(s>=4)
                if peaks.any():
                    u,v=np.unravel_index(np.nanargmax(np.where(peaks,s,np.nan)),s.shape)
                    region=(rad<3)&np.isfinite(diff)
                    def resid(z):
                        a,b,amp,c=z
                        return (amp*np.exp(-((xx[region]-a)**2+(yy[region]-b)**2)/(2*sig**2))+c-diff[region])
                    fit=least_squares(resid,[v-60,u-60,2*matched[u,v],0],bounds=([-6,-6,0,-np.inf],[6,6,np.inf,np.inf]))
                    item['peak']=float(s[u,v])
                    item['offset_arcsec']=(fit.x[:2]*pix).tolist()
                    item['noise_only_error_arcsec']=float(target/(2.355*s[u,v]))
                    item['residual_ratio']=float(scatter(fit.fun)/scatter(diff[sky]))
            results.append(item)
    write(out/(label+'.json'),results)
    np.save(out/(label+'_cutouts.npy'),np.array(stamps,dtype='f'))
    for k in models:
        a=[r for r in results if r['model']==k and r['snr'] is not None]
        print(k,len(a),[(r['key'],round(r['snr'],1),r.get('peak')) for r in a if r['snr']>3 or 'peak' in r])
        print([(b,len(q),round(sum(q)/np.sqrt(len(q)),2)) for b in 'riz' if (q:=[r['snr'] for r in a if r['band']==b])])
if __name__=='__main__':
    if 'august' in sys.argv:run('august',[out/'august'])
    elif 'extra' in sys.argv:run('extra',[out/'seasons'])
    else:run('audit',[base/'raw',outer/'raw'])
