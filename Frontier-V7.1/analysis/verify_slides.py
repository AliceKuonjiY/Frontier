"""Read-only regression test. Verify all result table cells, native charts,
linked XLSX caches, frontiers and selected labels against engine exports."""
import argparse,csv,hashlib,io,math,posixpath,re,zipfile
from xml.etree import ElementTree as ET
from pathlib import Path
def load(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def fmt(v,b=0):return f'{float(v):,.{b}f}'
def text(x):return ''.join(z.text or '' for z in x.findall('.//{*}t'))
def num(x):
    if not x:return ''
    try:return float(x)
    except:return x
def matrix(x):return [[text(y) for y in r.findall('{*}tc')]for r in x.findall('{*}tr')]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--deck',type=Path)
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--measure',type=Path,default=Path('analysis/measure'))
    opt=p.parse_args()
    root=opt.evidence.resolve()
    file=opt.deck or next(Path('report').glob('*.pptx'))
    with zipfile.ZipFile(file)as z:
        assert not z.testzip()
        rd=lambda f:ET.fromstring(z.read(f))
        assert len(rd('ppt/presentation.xml').find('{*}sldIdLst'))==20
        assert len([l for l in z.namelist() if l.endswith('.xlsx')])==9
        tabs={};words={}
        for i in range(1,21):
            s=rd(f'ppt/slides/slide{i}.xml')
            words[i]=text(s)
            assert '异构 P / A / F' not in words[i] and '等算力'not in words[i]
            assert not s.findall('.//{*}pic')
            assert len(text(rd(f'ppt/notesSlides/notesSlide{i}.xml')))>35
            if i in [1,2,5,9,10,11,12,13,14,15]:
                assert len(s.findall('.//{*}tbl'))==1
                tabs[i]=matrix(s.find('.//{*}tbl'))
            if i in [10,11,13,14,15,17,18,19,20]:
                assert len(s.findall('.//{*}chart'))==1
        peaks=load(next((root/'deliverables').glob('17_*.csv')))
        grid={int(r['总卡数']):float(r['异构QPS']) for r in peaks}
        for row,info in zip(tabs[15][1:],peaks):
            assert row==[info['总卡数']]+[info[t+'P卡']+' / '+info[t+'D卡']for t in ('同构','异构')]
            assert info['同构合格轮数']==info['异构合格轮数']=='60'
        rf=load(root/'summary/pairs.csv');bygoal={}
        for goal,index in [('fast',9),('lat',12)]:
            picked=sorted([v for v in rf if v['paired']=='1'and v['goal']==goal and (v['tag'] in ['wide4','wide','wide16','wide20']or v['tag']=='primary' and float(v['qps'])==grid[int(v['total'])])],key=lambda x:(float(x['total']),float(x['qps'])))
            assert len(picked)==len(tabs[index])-1==19
            bygoal[goal]=picked
            assert tabs[index][0]==['基准卡','每卡 QPS','总 QPS','同构 P / D','D 并行','异构 P / D','异构总卡','全 H200 速度','异构速度','整机吞吐 (TPS)','TTFT (ms)','TPOT (ms)','速度增益','端到端增益']
            for v,u in zip(picked,tabs[index][1:]):
                assert v['gpu_passed']==v['sram_passed']=='10'and float(v['max_gap_pct'])<=1
                for device in ['gpu','sram']:
                    assert int(v[device+'_p'])+int(v[device+'_d'])==int(v['total'])
                h=lambda k:v[k+'_p']+' / '+v[k+'_d']
                def r(k,b):return ' / '.join(fmt(v[d+'_'+k],b)for d in ['gpu','sram'])
                fixed=[v['total'],f"{float(v['per_card']):g}",fmt(v['qps']),h('gpu'),'TP2',h('sram'),v['total'],fmt(v['gpu_user'],2),fmt(v['sram_user'],2),r('tps',0),r('ttft',2),r('tpot',3),'+'+fmt(v['user_pct'],2)+'%','+'+fmt(v['e2e_pct'],2)+'%']
                assert fixed==u,(index,v['qps'],fixed,u)
            for u,v in zip(tabs[index+1][1:],[x for x in picked if float(x['per_card'])==4]):
                assert u==[v['total'],fmt(v['qps']),'+'+fmt(v['user_pct' if index==9 else 'e2e_pct'],2)+'%']
            for u,v in zip(tabs[index+2][1:],[x for x in picked if int(x['total'])==256]):
                assert u==[fmt(v['qps']),fmt(v['sram_user' if index==9 else 'sram_e2e'],2),'+'+fmt(v['user_pct' if index==9 else 'e2e_pct'],2)+'%']
        points=load(opt.measure/'all_points.csv')
        assert len(points)==712 and sum(int(r['on_frontier'])for r in points)==377
        assert len(load(opt.measure/'by_seed.csv'))==7120
        total=0;labels=0;markers=0
        for i in range(1,10):
            file1=f'ppt/slides/charts/chart{i}.xml'
            c=rd(file1)
            link=rd(f'ppt/slides/charts/_rels/chart{i}.xml.rels')
            wbpath=posixpath.normpath(posixpath.join(posixpath.dirname(file1),next(e.get('Target')for e in link if e.get('Target','').endswith('.xlsx')))).lstrip('/')
            wb=zipfile.ZipFile(io.BytesIO(z.read(wbpath)))
            assert not wb.testzip()
            sheet=ET.fromstring(wb.read('xl/worksheets/sheet1.xml'))
            wbnum={u.get('r'):num(u.findtext('{*}v')) for u in sheet.findall('.//{*}c')}
            series=c.findall('.//{*}ser')
            assert len(series)==(6 if i>=6 else 2)
            for j,w in enumerate(series):
                dev=['gpu','sram'][j%2];fmtmap={}
                if i<=4:
                    goal='fast' if i<=2 else'lat'
                    sub=[k for k in bygoal[goal]if (float(k['per_card'])==4 if i%2 else k['total']=='256')]
                    vals=[float(r[dev+('_user' if i<=2 else'_e2e')])for r in sub]
                    fmtmap=({'val':vals} if i%2 else {'xVal':[float(r['qps'])for r in sub],'yVal':vals})
                elif i==5:fmtmap={'val':[float(r[['同构','异构'][j]+'主窗口吞吐token每秒'])/1000 for r in peaks]}
                else:
                    n=[32,64,128,256][i-6]
                    pp=[k for k in points if int(k['total'])==n and k['device']==dev.upper()]
                    eligible=[k for k in pp if k['on_frontier']=='0']
                    top=sorted((k for k in pp if k['on_frontier']=='1'),key=lambda x:float(x['tps']))
                    if j<4:
                        hit=eligible if j<2 else top
                        markers+=len(hit)
                        if j>=2:
                            row=top[-1]
                            for x in [fmt(row['tps'])+' TPS',fmt(row['qps'])+' QPS',fmt(row['user'],1)+' TPS/user','C = '+fmt(row['concurrency'],1),'P'+row['p']+' / D'+row['d'],'TTFT '+fmt(row['ttft'],1)+' ms','TPOT '+fmt(row['tpot'],2)+' ms']:assert x in words[i+11],(i,x)
                    else:
                        hits=[text(v)for v in w.findall('.//{*}dLbl')]
                        assert len(hits)==(5 if j==4 else 3)
                        labels+=len(hits)
                        # Multiple deployments can share the target rate and C rounded to one decimal.
                        # Match the full XY coordinate first and require the printed text to match it.
                        ax=[float(v.text) for v in w.find('{*}xVal').findall('.//{*}pt/{*}v')]
                        ay=[float(v.text) for v in w.find('{*}yVal').findall('.//{*}pt/{*}v')]
                        hit=[next(v for v in top if abs(float(v['user'])-ax[ii])<.00000051 and abs(float(v['tps'])-ay[ii])<.00000051 and v['qps']+' / '+fmt(v['concurrency'],1)==k) for ii,k in enumerate(hits)]
                    fmtmap={'xVal':[float(r['user'])for r in hit],'yVal':[float(r['tps'])for r in hit]}
                for k,vals in fmtmap.items():
                    axis=w.find('{*}'+k);pts=axis.findall('.//{*}pt')
                    assert len(pts)==len(vals)
                    col=re.search(r'!\$([A-Z]+)\$2:',axis.find('.//{*}f').text).group(1)
                    for idx,(pt,expect) in enumerate(zip(pts,vals)):
                        v=float(pt.findtext('{*}v'))
                        assert idx==int(pt.get('idx'))
                        assert abs(wbnum[col+str(idx+2)]-v)<1e-7 and abs(v-expect)<.00000051,(i,j,k,v,expect)
                        total+=1
        print('OK: 20 editable slides, 10 tables; 38 accepted rows; 9 charts linked to 9 native XLSX files.',markers,'valid points,',labels,'labels,',total,'numeric values crosschecked.')
        print('SHA256',hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=='__main__':main()
