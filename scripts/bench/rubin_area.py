"""Estimate accumulated area and idealized whole-chip counts for the replay."""
import csv
import numpy as np
from scripts.bench.rubin_progressive import DEST,write


def chips(row,prefix):
    # Expected count in a gapless grid with uniformly random pointing phase:
    # area after Minkowski addition of a CCD rectangle, divided by CCD area.
    a,b,pa = [float(row[prefix+k]) for k in ('major','minor','pa')]
    c,s = np.cos(np.deg2rad(pa)),np.sin(np.deg2rad(pa))
    w,h = 2048*.263,4096*.263
    return 1+2*np.hypot(a*s,b*c)/w+2*np.hypot(a*c,b*s)/h+np.pi*a*b/(w*h)


def totals(case,name,rows,goal):
    b = rows if goal=='every' else [rows[-1]]
    return dict(case=case,name=name,goal=goal,n=len(rows),
                direct_hits=sum(int(x['direct_hit']) for x in b),
                hits=sum(int(x['hit']) for x in b),
                direct_area=sum(float(x['direct_area']) for x in b)/3600**2,
                area=sum(float(x['area']) for x in rows)/3600**2,
                direct_chips=sum(chips(x,'direct_') for x in b),
                progressive_chips=sum(chips(x,'') for x in rows),
                direct_last_error=float(rows[-1]['direct_error']),
                last_error=float(rows[-1]['error']))


def run():
    rows=[]
    for f in ['actual','replay']:
        with (DEST/(f+'.csv')).open() as src:
            rows.extend(csv.DictReader(src))
    if (DEST/'sampled.csv').exists():
        with (DEST/'sampled.csv').open() as src:
            for row in csv.DictReader(src):
                row['case'] = 'bound_'+row['case']
                rows.append(row)
    out=[]
    for case in dict.fromkeys(x['case'] for x in rows):
        for name in dict.fromkeys(x['name'] for x in rows):
            r=[x for x in rows if x['name']==name and x['case']==case]
            if not r:
                continue
            if not case.endswith('PS_to_sim2016'):
                out.append(totals(case,name,r,'every'))
            if case in ('annual','sparse'):
                r=[x for x in r if x['date'][:4]>='2016']
            out.append(totals(case,name,r,'last'))
    write(DEST/'area.csv',out)
    for key in dict.fromkeys((x['case'],x['goal']) for x in out):
        a=[x for x in out if (x['case'],x['goal'])==key]
        d,p,n,m=[sum(x[k] for x in a) for k in ('direct_area','area','direct_chips','progressive_chips')]
        print(*key,len(a),sum(x['hits'] for x in a),f'{d:.6f} to {p:.6f} ({d/p:.1f}x) chips {n:.1f} to {m:.1f} ({n/m:.1f}x)')


if __name__=='__main__':
    run()
