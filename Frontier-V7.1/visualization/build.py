"""Build a portable offline Timeline page from the unmodified V7.1 trace exports."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        yield from csv.DictReader(fp)


def key(row):
    return int(row['qps']), int(row['seed']), row['mode']


def values(row, cols):
    return [round(float(row[k]), 9) for k in cols.split()]


def require(test, description):
    if not test:
        raise ValueError(description)


def extract(path):
    events = defaultdict(list)
    requests = defaultdict(list)
    for row in rows(path / 'events.csv'):
        events[key(row)].append(row)
    for row in rows(path / 'requests.csv'):
        requests[key(row)].append(row)
    pairs = {}
    for record in rows(path / 'runs.csv'):
        k = key(record)
        qps, seed, mode = k
        require(mode in ['v71', 'ffn20_30', 'ops20_30', 'high_only'], k)
        pair = pairs.setdefault((qps,seed), {'qps':qps, 'seed':seed, 'runs':[]})
        run = dict(mode=mode, lanes=[[],[]], req=[], metrics=values(record,'duration_ms tps ttft tpot e2e'))
        pair['runs'].append(run)
        # Immutable back references from A / step to its 36 actual service spans.
        steps = {}
        for r in events[k]:
            w, idx = int(r['replica']),int(r['index'])
            tag = ['prefill','kv','attention_ffn','blocked_launch'].index(r['stage'])
            s,b,e = values(r,'start_ms stage_end_ms end_ms')
            ids = list(map(int,r['request_ids'].split()))
            require(s <= b <= e and len(ids)==int(r['request_count']), (k,w,idx,'time'))
            item = {'t':tag, 'i':idx, 's':s, 'b':b, 'e':e,'ids':ids}
            if tag == 2:
                parts=values(r,'h200_attention_ms m2n_ms hpp2_ops_ms hpp2_reduce_ms ffn_queue_ms cycle_overhead_ms')
                require(abs(sum(parts)-(b-s))<1e-6 and len(ids)==int(r['active']), (k,w,idx,'stage budget'))
                item.update(op=int(r['operator_width']), g=int(r['graph_width']), parts=parts, f=[])
                steps[w,idx]=item
            if tag == 1:
                item['ready']=round(float(r['ready_ms']),9)
            run['lanes'][w].append(item)
        require(len(steps)==int(record['decode_steps']), (k,'steps'))
        for r in sorted(requests[k],key=lambda j:int(j['seq'])):
            n=int(r['seq'])
            times=values(r,'arrival_ms prefill_start_ms prefill_end_ms kv_start_ms kv_end_ms ready_ms first_step_ms first_ms last_ms end_ms')
            require(n==len(run['req']) and int(r['d'])==n%2 and int(r['p'])==n%2,(k,n,'routing'))
            require(all(a<=b for a,b in zip(times,times[1:])), (k,n,'sequence'))
            require(abs(times[-1]-times[0]-float(r['e2e']))<1e-7 and
                    abs(times[7]-times[0]-float(r['ttft']))<1e-7 and
                    abs((times[8]-times[7])/63-float(r['tpot']))<1e-7,(k,n,'request'))
            run['req'].append({'m':times,'steps':[],'tokens':[]})
        require(len(run['req'])==128, (k,'must have 128 requests'))
        name=f'q{qps}_s{seed}_{mode}'
        for r in rows(path / (name+'_tokens.csv')):
            n,step,w=int(r['seq']),int(r['step']),int(r['replica'])
            req=run['req'][n]
            require(key(r)==k and int(r['token'])==len(req['steps'])+1 and n in steps[w,step]['ids'],(k,n,'token'))
            req['steps'].append(step)
            req['tokens'].append(round(float(r['token_ms']),9))
        for req in run['req']:
            require(len(req['steps'])==64 and req['tokens'][0]==req['m'][7] and
                    req['tokens'][-1]==req['m'][8],(k,'tokens'))
        for r in rows(path / (name+'_ffn.csv')):
            w,idx=int(r['replica']),int(r['step'])
            it=steps[w,idx]
            require(key(r)==k and int(r['layer'])==1+len(it['f']),(k,w,idx,'layer'))
            a,b,c=values(r,'f_arrival_ms ffn_start_ms ffn_end_ms')
            require(it['s']<=a<=b<=c<=it['b'], (k,w,idx,'layer interval'))
            it['f'].append([a,b,c])
        for it in steps.values():
            f=it['f']
            require(len(f)==36 and abs(sum(b-a for a,b,c in f)-it['parts'][4])<1e-6 and
                    abs(sum(c-b for a,b,c in f)-sum(it['parts'][2:4]))<1e-6, (k,'layer sum'))
    for k,pair in pairs.items():
        modes=[r['mode'] for r in pair['runs']]
        require(modes[0]=='v71' and len(modes)<=2 and len(set(modes))==len(modes), (k,'variants'))
        if len(modes)==2:
            require([r['m'][0] for r in pair['runs'][0]['req']]==[r['m'][0] for r in pair['runs'][1]['req']],(k,'arrivals'))
    require(bool(pairs),'no input groups')
    return dict(schema='frontier-af16-timeline/1', pairs=list(pairs.values()))


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True,help='Folder written by timeline.py')
    ap.add_argument('--output',type=Path,help='New self-contained viewer .html')
    ap.add_argument('--json',type=Path,help='Optional additional data file for the viewer')
    args=ap.parse_args(argv)
    if not (args.output or args.json):ap.error('Specify --output and/or --json')
    d=extract(args.data)
    encoded=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    print('Trajectories',len(d['pairs']),'runs',sum(len(x['runs']) for x in d['pairs']))
    if args.output:
        page=(HERE/'template.html').read_text(encoding='utf8')
        for tag,text in [('__STYLES__',(HERE/'styles.css').read_text(encoding='utf8')),
                         ('__CODE__',(HERE/'viewer.js').read_text(encoding='utf8')),
                         ('__DATASET__',encoded)]:
            require(page.count(tag)==1,tag)
            page=page.replace(tag,text)
        with args.output.open('x',encoding='utf8',newline='\n') as fp:
            fp.write(page)
        print(args.output,args.output.stat().st_size,'bytes')
    if args.json:
        with args.json.open('x',encoding='utf8',newline='\n') as fp:
            fp.write(encoded)


if __name__=='__main__':
    main()
