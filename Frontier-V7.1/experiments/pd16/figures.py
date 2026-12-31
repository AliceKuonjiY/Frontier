"""Publication views of the tested nondominated points. No fitted curve or synthetic load samples."""
from .io_tools import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
family=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans CN','SimHei')if any(t.name==f for t in fm.fontManager.ttflist)),'DejaVu Sans')
mpl.rcParams.update({'font.family':family,'axes.unicode_minus':False,'svg.fonttype':'none','axes.linewidth':.85,
                     'svg.hashsalt':'FrontierPD16','xtick.major.size':0,'ytick.major.size':0,'figure.facecolor':'white'})
ink='#102E47';slate='#405A70';blue='#25588D';gold='#B85413';teal='#007564'
colors=dict(GPU=blue,DDR=gold,HBM=teal)
labels={'GPU':'全 H200','DDR':'H200 + HPP2（DDR 估算）','HBM':'H200 + HPP2（HBM 估算）'}
markers=dict(GPU='o',DDR='s',HBM='^')
def fg(d,model,mode='fixed'):
    src=Path(d)/'results'/model/'summary'
    points=data(src/(mode+'_frontier.csv'));peaks=data(src/(mode+'_peaks.csv'))
    target=Path(d)/'deliverables';target.mkdir(exist_ok=True,parents=True)
    figure=plt.figure(figsize=(14.5,8.3),dpi=145)
    full=figure.add_axes([.080,.227,.53,.536]);zoom=figure.add_axes([.692,.227,.280,.536])
    q='Qwen3-4B' if model=='4B'else 'Qwen2.5-3B-Instruct'
    fixed=mode=='fixed'
    fullmax=100
    title=q+' 的 16 卡 PD 分离帕累托前沿'
    sub=('8 张 H200 负责预填充，另 8 张卡完成全部解码。全 H200 用 4 个 TP2 副本，HPP2 用 1 个 TP16 副本。'
         if fixed else '两侧独立选择预填充卡数和解码并行度。HPP2 每个解码副本用 4 或 8 张卡，跨设备 KV 时间包含外推。')
    figure.text(.035,.93,title,color=ink,size=24,weight='bold',va='center')
    figure.text(.035,.863,sub,color=slate,size=12.4,va='center')
    figure.text(.080,.794,'全部合格负载的非支配点',size=14,weight='bold',color=ink,va='center')
    figure.text(.692,.794,'DDR 与全 H200 的交叉区间',size=13.4,weight='bold',color=ink,va='center')
    for ax in (full,zoom):
        ax.set_axisbelow(True)
        ax.grid(which='major',axis='y',color='#D9E3EA',lw=.85)
        for k in ['top','right','left']:ax.spines[k].set_visible(False)
        ax.spines['bottom'].set_color('#A2B6C4')
        ax.tick_params(labelsize=10.1,colors=slate,pad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t,p:f'{int(t):,}'))
        ax.set_xlabel('整机输出（千 token/s）',fontsize=11.1,color=ink,labelpad=8)
        ax.set_ylabel('单用户生成速度（token/s）',fontsize=11.1,color=ink,labelpad=8)
    full.set(xlim=(0,fullmax),ylim=(0,1600),xticks=range(0,fullmax+1,10),yticks=range(0,1601,200))
    xmax=16 if fixed else 40
    zoom.set(xlim=(0,xmax),ylim=(0,600),xticks=range(0,xmax+1,xmax//4),yticks=range(0,601,100))
    handles=[]
    for idx,dev in enumerate(('GPU','DDR','HBM')):
        clr=colors[dev];s=[r for r in points if r['memory']==dev]
        assert all(a['user']>b['user'] and a['tps']<b['tps']for a,b in zip(s,s[1:]))
        for ax in ([full] if dev=='HBM' else [full,zoom]):
            tx=[r['tps']/1e3 for r in s];ty=[r['user']for r in s]
            ax.plot(tx,ty,color=clr,lw=2.3,solid_capstyle='round',zorder=4+idx)
            ax.scatter(tx,ty,s=9 if fixed else 16,marker=markers[dev],color=clr,edgecolors='none',zorder=5+idx)
            ax.scatter(tx[-1],ty[-1],s=48,marker=markers[dev],color=clr,edgecolors='white',linewidth=.9,zorder=8)
        handles.append(Line2D([],[],color=clr,linewidth=2.4,marker=markers[dev],markersize=6,label=labels[dev]))
    full.legend(handles=handles,loc='upper right',frameon=False,labelcolor=ink,fontsize=11.2,handlelength=2.1,borderaxespad=.35,labelspacing=.73)
    for r in peaks:
        dev=r['memory'];ax=full
        if dev=='DDR':ax=zoom
        if dev=='GPU':delta=(-2,22);ha='right'
        elif dev=='HBM':delta=(16,22);ha='left'
        else:delta=(7,-20);ha='center'
        ax.annotate(f"{r['tps']/1000:.2f} 千",(r['tps']/1e3,r['user']),xytext=delta,textcoords='offset points',
                    fontsize=10.5,color=colors[dev],ha=ha,va='center',fontweight='bold',arrowprops=dict(arrowstyle='-',color=colors[dev],lw=.9,shrinkB=4))
    note=('均采用泊松到达，输入 512、输出 64 个 token。每点 10 轮，每轮 120 秒。仅保留各轮队列稳定、首字 P95 不超过 200 ms 的非支配点。')
    figfoot=('HPP2 算子耗时为模型估算，片外带宽取标称值的 70%。KV 交接采用 H200 代理测量。' if model=='4B' else
             'HPP2 算子耗时为模型估算，片外带宽取标称值的 70%。3B 跨机 KV 时间由 4B 数据外推。')
    figure.text(.035,.093,note,size=10.25,color=slate,va='center')
    figure.text(.035,.046,figfoot+'  末端标注为整机吞吐量。',size=10.25,color=slate,va='center')
    name='Frontier_'+model+'_PD16_'+('Pareto' if fixed else 'variable_split')
    for suf in ('png','svg'):
        figure.savefig(target/(name+'.'+suf),dpi=160,metadata={'Creator':'Frontier PD16',**({'Date':None} if suf=='svg'else {})})
    plt.close(figure)
    print(name,len(points))
if __name__=='__main__':
    for mode in ['fixed','free']:fg(Path(sys.argv[1]),sys.argv[2],mode)

