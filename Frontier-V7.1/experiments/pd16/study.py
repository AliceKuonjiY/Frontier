"""Predeclared experiment groups. 4B is run first, followed by 3B."""
from .runner import *
BASE=Param()
CARDS=[('GPU',2),('DDR',16),('HBM',16)]
RATES=sorted(set(list(range(10,201,10))+[25,75,125,175,250,350,450]+list(range(220,521,20))+list(range(550,1001,50))+list(range(1100,1701,100))))
TARGETS=(25,50,100,160,200,250,300,400,500,600,700,800,900,1000,1200)
def bound(tab,c,x=BASE):
    k=tab.kv(c,x);curve,_=tab.curve(c,x)
    p=c.np*max(1000*b/tab.P[b]for b in range(1,9))
    d=c.nd*max(1000*b/(curve[b]*64)for b in range(1,c.cap+1))
    receiver=1000*c.nd/k['service_ms'];sender=1000*c.np/k['sender_ms']
    return dict(p_bound=p,d_bound=d,rx_bound=receiver,tx_bound=sender,upper=min(p,d,receiver,sender))
def grid(tab,c,x,rates,allow=1.):
    # Simulate one point beyond a necessary fluid bound. Keep rejected load points in the data.
    limit=bound(tab,c,x)['upper']*allow
    rates=sorted(set(rates));m=next((r for r in rates if r>limit),rates[-1])
    return [(c,x,q)for q in rates if q<=m]
def configs(tab):
    items=set()
    for p in range(2,16,2):
        for t in tab.D:
            if (16-p)%t==0:
                for cap in (32,128):
                    items.add(LayoutPD(p,t,'GPU',cap))
        for m in ('DDR','HBM'):
            for t in [8,16]:
                if (16-p)%(t//2)==0:
                    for cap in (32,128):
                        items.add(LayoutPD(p,t,m,cap))
    return sorted(items,key=lambda c:c.key)
def census(tab):
    return [LayoutPD(8,t,m,b)for m,t in CARDS for b in [16,32,64,128]]
def main_scan(tab):
    return [v for c in census(tab)for v in grid(tab,c,BASE,RATES)]
def sweep(tab):
    cs=configs(tab)
    write(tab.d/'results'/tab.model/'capacity_bounds.csv',[dict(config=c.key,**asdict(c),**bound(tab,c))for c in cs])
    return [p for c in cs if c not in census(tab)for p in grid(tab,c,BASE,TARGETS)]
def variants(tab,mem):
    modes=[Param('no_block',block=0.),Param('half_block',block=.5),Param('serial',sender='serial'),Param('old_schedule',sender='serial',dispatch='reserve')]
    if mem=='GPU':
        if tab.model=='4B':
            modes.extend([Param('old_AX',sender='serial',dispatch='reserve',variant='legacy'),Param('busy',variant='busy')])
        else:modes.append(Param('same4',variant='same4'))
    else:
        modes.extend([Param('bw50',bw_util=.5),Param('bw100',bw_util=1.),Param('host',route='HostBounce'),Param('double_core',factor=2.),Param('double_dispatch',gap_mult=2.),Param('sol_only',no_floor=True)])
        if tab.model=='3B':modes.extend([Param('same4',variant='same4'),Param('nofan',variant='nofan')])
    return modes
def sensitive(tab):
    return [r for m,t in CARDS for c in (LayoutPD(8,t,m,32),LayoutPD(8,t,m,128))for x in variants(tab,m) for r in grid(tab,c,x,[25,40,50,80,100,120,140,160,180,200,225,250,280,300,320,350,380,400,420,450,480,500,550,600,700,800,900,1000,1100,1300,1500])]
# Fixed-P/D evidence band. Every displayed point is simulated twice with disjoint seed sets.
LONG_RATES=sorted(set(RATES+list(range(10,251,5))+list(range(90,201,2))+list(range(255,451,5))+list(range(460,1110,10))+list(range(1120,1601,20))))
FREE_RATES=sorted(set(list(TARGETS)+list(range(20,301,20))+list(range(325,651,25))+list(range(700,1601,50))))
def points(tab,stage):
    if stage in ('long','replicate'):
        return ([r for c in census(tab)for r in grid(tab,c,BASE,LONG_RATES)],CONFIRM if stage=='long'else BLIND)
    if stage in ('free','free_replicate'):
        return ([r for c in configs(tab) if c not in census(tab) for r in grid(tab,c,BASE,FREE_RATES)],CONFIRM if stage=='free' else BLIND)
    if stage in ('fine','fine_replicate'):
        # Reuse earlier long-window points, adding the rest of the complete main-study grid.
        items=[]
        for c in configs(tab):
            if c in census(tab):continue
            already=set(grid(tab,c,BASE,FREE_RATES))
            items.extend(r for r in grid(tab,c,BASE,LONG_RATES)if r not in already)
        return items,CONFIRM if stage=='fine'else BLIND
    if stage=='risk_confirm':
        return points(tab,'risk')[0],BLIND
    if stage=='risk':
        return ([r for m,t in CARDS for x in variants(tab,m) for c in (LayoutPD(8,t,m,32),LayoutPD(8,t,m,128))for r in grid(tab,c,x,[25,50,75,100,120,140,160,180,200,240,250,280,300,340,360,380,400,450,500,600,700,800,900,1000,1100,1200,1300,1400])],CONFIRM)

    if stage=='scan':return main_scan(tab),SCAN
    if stage=='extended':return sweep(tab),SCAN
    if stage=='sensitivity':return sensitive(tab),SCAN
    raise ValueError(stage)
if __name__=='__main__':
    d=Path(sys.argv[1]);tab=Tables(d,sys.argv[2]);tab.export()
    for stage in sys.argv[3:]:
        v,clock=points(tab,stage)
        execute(tab,stage,v,clock,int(os.environ.get('PD_THREADS','10')))

