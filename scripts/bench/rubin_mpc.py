"""Public MPC astrometry for the twelve known controls only."""
import argparse
import time
import requests

from scripts.bench.rubin_history import targets
from scripts.bench.rubin_progressive import DEST

MPC = DEST/'mpc'


def fetch():
    MPC.mkdir(parents=True,exist_ok=True)
    for key,rows,_ in targets():
        name=rows[0]['f:sso_name']
        path=MPC/(key+'.json')
        if path.exists():
            continue
        response=requests.get('https://data.minorplanetcenter.net/api/get-obs',
                              json={'desigs':[name],'output_format':['ADES_DF']},timeout=45)
        if not response.ok:
            raise ValueError((response.status_code,response.text[:280]))
        data=response.json()
        print(name,len(data[0]['ADES_DF']),flush=True)
        path.write_bytes(response.content)
        time.sleep(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true',required=True)
    if parser.parse_args().fetch:
        fetch()
