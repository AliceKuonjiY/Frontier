"""Chinese figures. The labelled 29-load view uses the V7.1 chart layout."""
import argparse
from io import BytesIO
import math
import os
from pathlib import Path
from pypdf import PdfReader,PdfWriter

from compare import dataset,MODELS,GROUPS,thresholds,read_pts
from projection import Q25_CASE,Q3_CASE,online,write_json
from robustness import caps,winner
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from experiments.pareto.chart import (_font,_figure,_label as txt,_rule as rule,STYLES,
                                      LEFT,RIGHT,ASIDE,SLATE,INK,RULE)
from experiments.pareto.online_chart import sidebar

MODEL_NAMES={'Q3':'Qwen3-4B','Q25':'Qwen2.5-3B'}
BLUE,ORANGE=[STYLES[g][1] for g in GROUPS]
TEAL='#006C65'
BG='#F0F5F8'
MUTED='#577083'
def blank():
    fig=Figure(figsize=(14.6,9),dpi=120,facecolor='white')
    FigureCanvasAgg(fig)
    return fig

def legend(fig,x,y,dx=.135,size=11):
    for i,(label,color,marker) in enumerate(STYLES.values()):
        start=x+i*dx
        fig.add_artist(Line2D([start,start+.014,start+.028],[y]*3,transform=fig.transFigure,
                              color=color,lw=2.1,marker=marker,ms=7,markevery=[1],mec='white',mew=.8))
        txt(fig,start+.035,y,label,size,INK)

def explain_original(fig,groups,meta,joint):
    q25=meta['case']=='Q25'
    scale=meta.get('scale',1.18 if q25 else 1.)
    fig.set_size_inches(14.6*scale,9*scale)
    model=MODEL_NAMES[meta['case']]
    txt(fig,.048,.936,'16 卡 AF 分离的 Decode 帕累托前沿（泊松到达）',21.8,INK,True)
    txt(fig,.954,.935,model+'    /    Frontier V7.1 '+('换模估算' if q25 else '基线复现'),11.6,TEAL if q25 else SLATE,True,'right')
    txt(fig,.048,.878,'点旁标注为 QPS / C。QPS 为目标到达率，C 为统计窗口内的平均在途请求数（含排队）。',11.2,INK)
    txt(fig,.954,.878,'全 H200 扫描 21 种配比，异构扫描 3 种配比（F = 8）',10.55,SLATE,False,'right')
    legend(fig,LEFT,.823,.121,11.2)
    txt(fig,RIGHT,.823,'浅色为通过筛查的点，实线连接组内前沿',10,SLATE,False,'right')
    h,l=[online.peak(groups[g]) for g in GROUPS]
    txt(fig,ASIDE,.823,f'异构峰值为全 H200 的 {100*l["tps"]/h["tps"]:.2f}%',10.75,INK,True)
    sidebar(fig,h,.754)
    rule(fig,ASIDE,.947,.466)
    sidebar(fig,l,.433)
    rule(fig,.048,.954,.144)
    txt(fig,.048,.112,'原图 25–430 QPS，共 29 档。输入 512、输出 64 token。每轮预热 5 秒，统计 30 秒内发出的 token，各项取 5 个随机种子的中位数。',10.35)
    txt(fig,.048,.076,'每用户速度 = 1000 / 平均 TPOT（ms）。目标负载不超过理论上界，且至少 4/5 轮通过积压筛查。未设首字时延门槛。P、A、F 均按物理卡计。',10.1)
    source='H200 从 Qwen3-4B 算子计时外推，未做 3B 实机校准。' if q25 else 'H200 计时沿用 Qwen3-4B 实测校准。'
    txt(fig,.048,.040,source+'HPP2 按理想全驻留 SOL 估算，FP8 权重与 BF16 激活。A–F 每个 A 副本每方向 18 GB/s。',10.0)
    for a in fig.texts:
        a.set_fontsize(a.get_fontsize()*scale)
    for line in fig.artists:
        if isinstance(line,Line2D):
            line.set_markersize(line.get_markersize()*scale)
            line.set_linewidth(line.get_linewidth()*scale)

def reference_chart(data,case):
    eligible=[r for r in data if r['eligible']]
    groups={g:[r for r in eligible if r['group']==g] for g in GROUPS}
    fig=_figure(eligible,groups,dict(case=case.name),False,decorate=explain_original,key='qps_c')
    if case==Q25_CASE:
        ax=fig.axes[0]
        ax.tick_params(labelsize=13)
        for axis in [ax.xaxis,ax.yaxis]:
            axis.label.set_fontsize(15)
        for line in ax.lines:
            line.set_linewidth(2.55)
    return fig

def heading(fig,title,subtitle,tag='16 卡 AF 分离    /    Frontier V7.1'):
    txt(fig,.05,.937,title,21.9,INK,True)
    txt(fig,.95,.935,tag,10.9,MUTED,False,'right')
    txt(fig,.05,.878,subtitle,12.1,SLATE)

def footer(fig,line1,line2):
    rule(fig,.05,.95,.119)
    txt(fig,.05,.085,line1,10.6,SLATE)
    txt(fig,.05,.044,line2,10.2,SLATE)

def axes_style(ax,ylab=False):
    ax.set_xlim(95,505)
    ax.set_ylim(0,31000)
    ax.set_xticks([100,150,200,250,300,350,400,450,500])
    ax.set_yticks(list(range(0,30001,5000)))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.grid(lw=.75,color='#DFE6ED')
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE,labelsize=10.1,length=0,pad=6)
    for k,s in ax.spines.items():
        s.set_visible(k in ('left','bottom'))
        s.set_color('#B9C9D6')
    ax.set_xlabel('每用户解码速度（TPS/user）',fontsize=11.2,color=INK,fontweight='bold',labelpad=9)
    if ylab:
        ax.set_ylabel('整机输出吞吐（TPS）',fontsize=11.2,color=INK,fontweight='bold',labelpad=10)

def twin(sets,dense=False):
    fig=blank()
    h3,h25=[caps(s) for s in sets]
    delta=h25['ratio_pct']-h3['ratio_pct']
    if dense:
        title='加密扫描下的 16 卡吞吐边界'
        description='每 5 QPS 取一档，覆盖 25–500 QPS。峰值按 30 秒窗口筛选，圆点与菱形标出两组的离散前沿。'
    else:
        title='换模后，异构与全 H200 的峰值差距缩小'
        description=f'沿用原图 29 档泊松到达负载，异构峰值占比从 {h3["ratio_pct"]:.2f}% 升至 {h25["ratio_pct"]:.2f}%，增加 {delta:.2f} 个百分点。'
    heading(fig,title,description)
    legend(fig,.05,.813,.141,11.4)
    txt(fig,.95,.813,'同一坐标范围，越靠右上越好。浅色点通过筛查，实线连接组内前沿。',10.5,SLATE,False,'right')
    rule(fig,.05,.95,.777)
    for i,(c,points) in enumerate(zip(MODELS,sets)):
        xl=.099+i*.467
        width=.383
        ax=fig.add_axes([xl,.225,width,.448])
        axes_style(ax,i==0)
        stat=caps(points)
        txt(fig,xl,.724,c.model.model,16.7,INK,True)
        txt(fig,xl+width,.724,f'异构 / 全 H200   {stat["ratio_pct"]:.2f}%',12.3,TEAL,True,'right')
        for g in GROUPS:
            _,color,mark=STYLES[g]
            subset=[r for r in points if r['group']==g and r['eligible']]
            ax.scatter([r['tps_user'] for r in subset],[r['tps'] for r in subset],s=10 if dense else 15,
                       color=color,marker=mark,alpha=.065 if dense else .12,lw=0,zorder=1)
            front=sorted([r for r in subset if r['group_frontier']],key=lambda r:r['tps_user'])
            xx=[r['tps_user'] for r in front]
            yy=[r['tps'] for r in front]
            ax.plot(xx,yy,lw=2,color=color,zorder=3)
            ax.scatter(xx,yy,marker=mark,color=color,s=10 if dense else 16,
                       linewidth=.35,edgecolor='white',zorder=4)
            p=winner(subset,g)
            coord=p['tps_user'],p['tps']
            ax.scatter(*coord,marker=mark,color=color,edgecolor='white',s=88 if g=='h200' else 63,lw=1,zorder=5)
            raise_by=14 if g=='hpp2' else 0
            ax.annotate(f"{p['tps']:,.0f} TPS",coord,xytext=(11,6+raise_by),textcoords='offset points',
                        weight='bold',color=color,fontsize=12.3,va='center',ha='left',zorder=6)
            ax.annotate(f"{p['qps']} QPS   ·   {p['passed_seeds']}/5",coord,xytext=(11,-10+raise_by),textcoords='offset points',
                        color=SLATE,fontsize=9.6,va='center',ha='left',zorder=6)
    if dense:
        footer(fig,'两组均以不少于 4/5 轮通过筛查为准。全 H200 在 405 和 440 QPS 的短窗峰值，换用 300 秒窗口后分别仅 4/10、0/10 轮通过。',
               '两模型各自重新扫描全部配比。Qwen2.5-3B 的 H200 计时从旧模型外推，HPP2 采用理想全驻留 SOL。长窗结果见复验页。')
    else:
        footer(fig,'全 H200 峰值均为 P4 / A8 / F4，异构峰值均为 P2 / A6 / F8。两边各自选峰，所处负载不同。每轮预热 5 秒、统计 30 秒，未设首字门槛。',
               '全 H200 扫描 21 种配比，异构扫描 3 种。Qwen3-4B 沿用 H200 校准，Qwen2.5-3B 按算子形状外推。HPP2 均为理想全驻留 SOL 估算。')
    return fig

def compare_long(out):
    fig=blank()
    records=read_pts(out/'confirmation/comparison.csv')
    heading(fig,'用 300 秒窗口复验已选配比','每个点固定配比与目标负载，使用 10 条新的泊松轨迹。下表按每项约束统计通过轮数。','16 卡 AF 分离    /    独立复验')
    cols=[.05,.284,.423,.559,.692,.818,.95]
    labels=['选择条件','模型','全 H200 TPS','异构 TPS','异构占比','通过轮数','变化（百分点）']
    for j,(x,lbl) in enumerate(zip(cols,labels)):
        txt(fig,x,.793,lbl,10.9,SLATE,True,'left' if j<2 else 'right')
    rule(fig,.05,.95,.762)
    methods=[
        ('original29','原图 29 档峰值'),
        ('five_of_five_120s','120 秒复验全过的最高档'),
        ('one_step_below','上述两侧各降 5 QPS'),
        ('ttft200','首字 P95 ≤ 200 ms'),
        ('ttft75','首字 P95 ≤ 75 ms'),
        ('speed250','每用户 ≥ 250 TPS')]
    for i,(m,desc) in enumerate(methods):
        block=[next(r for r in records if r['selection']==m and r['model']==t) for t in ('Q3','Q25')]
        y=.715-i*.100
        if i%2==0:
            fig.add_artist(Rectangle((.046,y-.050),.912,.098,transform=fig.transFigure,color=BG,lw=0,zorder=-1))
        txt(fig,cols[0],y,desc,10.85,INK,True)
        for j,r in enumerate(block):
            sy=y+.021-.042*j
            for k,st in enumerate([MODEL_NAMES[r['model']],f'{r["H_tps"]:,.0f}',f'{r["L_tps"]:,.0f}',f'{r["ratio_pct"]:.2f}%',
                                      f'{r["H_pass"]} / {r["L_pass"]}'],start=1):
                txt(fig,cols[k],sy,st,10.35,[None,INK,BLUE,ORANGE,INK,SLATE][k],j==1 and k in (1,4),'left' if k==1 else 'right')
        d=block[1]['ratio_pct']-block[0]['ratio_pct']
        txt(fig,cols[-1],y,f'{d:+.2f}',11.7,TEAL if d>=0 else '#894320',True,'right')
    footer(fig,'通过轮数按全 H200 / 异构排列，各 10 轮。占比 = 异构吞吐 / 全 H200 吞吐。附加门槛在每条轨迹上单独检查，表内变化按未舍入值计算。',
           '前 3 组复验只检查队列与输出，后 3 组另加相应条件。Qwen2.5-3B 为时序外推。表内为已锁定点的复验结果，不代表连续负载的全局最优。')
    return fig

def by_speed(sets):
    """Upper output envelope over observed points meeting each speed floor."""
    fig=blank()
    focus=250
    heading(fig,'每用户至少 250 TPS 时，异构的整机吞吐优势缩小',
            '按原图 29 档负载，分别找出满足速度门槛的最高整机吞吐。竖线标出 250 TPS/user，两模型均未设首字时延门槛。')
    legend(fig,.05,.814,.14,11.4)
    txt(fig,.95,.814,'阶梯表示最优配比或目标 QPS 发生变化。蓝线结束处为全 H200 可达的最高用户速度。',10.55,SLATE,False,'right')
    rule(fig,.05,.95,.777)
    for i,(c,pts) in enumerate(zip(MODELS,sets)):
        xl=.099+i*.467
        width=.383
        ax=fig.add_axes([xl,.26,width,.401])
        axes_style(ax,i==0)
        ax.set_xlim(188,332)
        ax.set_xticks([190,210,230,250,270,290,310,330])
        ax.set_xlabel('每用户最低解码速度（TPS/user）',fontsize=11.1,color=INK,fontweight='bold',labelpad=9)
        if i==0:
            ax.set_ylabel('达标配置的最高整机吞吐（TPS）',fontsize=11.1,color=INK,fontweight='bold',labelpad=10)
        ax.axvline(focus,color=MUTED,ls=(0,(4,3)),lw=1.2)
        stat=thresholds(pts,focus)
        gain=stat['gain_pct']
        desc='约 0%' if abs(gain)<.005 else f'{gain:+.2f}%'
        txt(fig,xl,.722,c.model.model,16.5,INK,True)
        txt(fig,xl+width,.722,'250 门槛下异构增益   '+desc,12.2,TEAL,True,'right')
        for g,prefix in zip(GROUPS,('H','L')):
            _,color,marker=STYLES[g]
            front=[r for r in pts if r['group']==g and r['group_frontier']]
            last=min(max(r['tps_user'] for r in front),332.)
            xx=sorted({188.,last,*[r['tps_user'] for r in front if 188.<r['tps_user']<last]})
            yy=[max(r['tps'] for r in front if r['tps_user']>=x) for x in xx]
            ax.step(xx,yy,where='pre',lw=2.5 if g=='h200' else 2.1,color=color,
                    ls='solid' if g=='h200' else (0,(5,2)),zorder=3)
            y=stat[prefix+'_tps']
            ax.scatter(focus,y,color=color,edgecolor='white',lw=.8,s=96 if g=='h200' else 45,marker=marker,zorder=5 if g=='h200' else 6)
            ax.annotate(f"{y:,.0f} TPS",(focus,y),xytext=(9,13) if g=='hpp2' else (-9,-14),
                        textcoords='offset points',ha='left' if g=='hpp2' else 'right',va='center',
                        weight='bold',color=color,fontsize=11.2)
        txt(fig,xl+width/2,.151,
            f"全 H200 选 {stat['H_qps']} QPS，异构选 {stat['L_qps']} QPS。两组分别达到 {stat['H_tps_user']:.1f} 和 {stat['L_tps_user']:.1f} TPS/user。",
            9.9,SLATE,False,'center')
    footer(fig,'速度门槛作用于 5 个种子的中位数。曲线只使用通过原图筛查的离散点，不在两个负载之间插值。相同门槛下，两组可选不同的配比和负载。',
           'Qwen2.5-3B 的 H200 计时按形状外推，HPP2 为理想全驻留 SOL。300 秒复验页采用逐轮达标要求，并从加密网格选点，数值会有差异。')
    return fig

def check_figure(fig):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    bad=[]
    for a in fig.texts:
        bbox=a.get_window_extent(renderer)
        if not fig.bbox.padded(.25).contains(*bbox.min) or not fig.bbox.padded(.25).contains(*bbox.max):
            bad.append(a.get_text())
    labels=[a for ax in fig.axes for a in ax.texts if a.get_text()]
    hits=[]
    for i,a in enumerate(labels):
        abox=a.get_window_extent(renderer)
        if not fig.bbox.contains(*abox.min) or not fig.bbox.contains(*abox.max):
            bad.append(a.get_text())
        for b in labels[i+1:]:
            if abox.overlaps(b.get_window_extent(renderer)):
                hits.append((a.get_text(),b.get_text()))
    if bad or hits:
        raise ValueError((bad,hits))
    return dict(texts=len(fig.texts),axis_labels=len(labels),overlap_count=len(hits),outside=len(bad))

def render(data,out,draft=False):
    target=out/'figures'
    target.mkdir(exist_ok=True,parents=True)
    original=[dataset(data,c,'original',draft=draft) for c in MODELS]
    dense=[dataset(data,c,'dense') for c in MODELS]
    with mpl.rc_context({'font.family':_font(),'axes.unicode_minus':False,
         'pdf.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'q25-af16','path.simplify':False}):
        pages=[('01_Qwen2.5-3B_16卡泊松前沿',reference_chart(original[1],Q25_CASE)),
               ('02_两模型同坐标对照',twin(original)),
               ('03_加密负载前沿',twin(dense,True)),
               ('04_长窗复验',compare_long(data)),
               ('05_Qwen3-4B_基线复现',reference_chart(original[0],Q3_CASE)),
               ('06_同一速度门槛下的吞吐',by_speed(original))]
        qa={}
        stream=BytesIO()
        with PdfPages(stream,metadata={'CreationDate':None,'Title':'16 卡 AF 分离的泊松前沿对比','Author':'Frontier V7.1'}) as pdf:
            for name,fig in pages:
                qa[name]=check_figure(fig)
                fig.savefig(target/(name+'.png'),dpi=200)
                fig.savefig(target/(name+'.svg'),metadata={'Date':None})
                pdf.savefig(fig)
                print(name,qa[name],flush=True)
        src=PdfReader(stream)
        dst=PdfWriter()
        dst.add_metadata({'/Title':'16 卡 AF 分离的泊松前沿对比','/Author':'Frontier V7.1'})
        assert len(src.pages)==len(pages)
        for i,(name,_) in enumerate(pages):
            page=dst.add_page(src.pages[i])
            if abs(float(page.mediabox.width)-14.6*72)>.001:
                page.scale_to(14.6*72,9*72)
                page.compress_content_streams()
            dst.add_outline_item(title=name.split('_',1)[1].replace('_',' '),page_number=i)
        with (out/'16卡泊松前沿对比.pdf').open('wb') as f:
            dst.write(f)
        write_json(target/'layout_check.json',qa)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--draft',action='store_true')
    a=ap.parse_args()
    render(a.data,a.out,a.draft)
