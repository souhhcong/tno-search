"""Compare FITS providers on the same compressed survey file pairs."""
import warnings,sys,numpy as np,time,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'data/decam_single_season/v8/vendor')
import fitsio
from astropy.io import fits
warnings.filterwarnings('ignore')

def decode(src,p):
    a=(fits.getdata(p,1) if src=='astropy' else fitsio.read(str(p),ext=1))
    return hashlib.sha256(a.tobytes()).hexdigest()
if __name__=='__main__':
    files=sorted(Path('data/decam_single_season/v3/c1/raw').glob('*.fits'))[:48]
    by_name={}
    result={}
    for workers in (3,5):
        for src in ('astropy','fitsio','fitsio','astropy'):
            t=time.monotonic()
            with ThreadPoolExecutor(workers) as pool:
                hashes=list(pool.map(lambda p:decode(src,p),files))
            elapsed=time.monotonic()-t
            if by_name:
                assert hashes==list(by_name.values())
            by_name={p.name:h for p,h in zip(files,hashes)}
            result.setdefault(f'{src}_{workers}',[]).append(elapsed)
            print(src,workers,elapsed,flush=True)
    with Path('data/decam_single_season/v8/decode.json').open('x') as f:
        json.dump(dict(fitsio=fitsio.__version__,seconds=result,hashes=by_name),f,indent=2)
