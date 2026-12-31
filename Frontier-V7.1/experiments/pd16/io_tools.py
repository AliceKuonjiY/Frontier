"""Helpers for the PD-only experiment and its portable evidence archive."""
import csv, hashlib, json, math, sys, os, statistics as stats
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass,asdict
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def num(v):
    try:return int(v)
    except (ValueError,TypeError):
        try:return float(v)
        except (ValueError,TypeError):return v
def data(p):return [{k:num(v)for k,v in r.items()} for r in read(p)]
def write(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    if not rows:raise ValueError('no rows '+str(p))
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def js(p):return json.loads(Path(p).read_bytes())
def check(ok,why):
    if not ok:raise ValueError(why)
def median(t,k):return stats.median(x[k]for x in t)
def avg(t,k):return stats.fmean(x[k]for x in t)
def close(a,b,why='',tol=1.e-6):
    if not math.isclose(a,b,rel_tol=1.e-9,abs_tol=tol):raise ValueError((why,a,b))
def quantile(v,p):
    s=sorted(v);q=(len(s)-1)*p;k=math.floor(q)
    return s[k]+(s[math.ceil(q)]-s[k])*(q-k)

