"""Recreate the actual Pareto figures from the frozen, validated input points."""
import os,sys,math
from pathlib import Path
from experiments.pd16.io_tools import data
from .run import DEVICES
def figure(root):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties,fontManager
    fontfile=Path('C:/Windows/Fonts/msyh.ttc')
    if fontfile.exists():
        fontManager.addfont(str(fontfile))
        name=FontProperties(fname=str(fontfile)).get_name()
    else:
        name=next((x.name for x in fontManager.ttflist if 'CJK SC'in x.name or 'Hei'in x.name),'DejaVu Sans')
    mpl.rcParams.update({'font.family':name,'axes.unicode_minus':False,'svg.fonttype':'path','axes.spines.top':False,
       'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ABC0D0','xtick.color':'#395368','ytick.color':'#395368',
       'xtick.labelsize':12,'ytick.labelsize':12,'axes.labelcolor':'#183C56','text.color':'#15354D'})
    root=Path(root);out=root/'deliverables';out.mkdir(parents=True,exist_ok=True)
    pts=data(root/'summary'/'frontier.csv')
    colors=['#214F87','#AD4C11','#007A67'];names=['全 H200','H200 + HPP2 DDR','H200 + HPP2 HBM']
    fig=plt.figure(figsize=(15,8.65),facecolor='white')
    ax=fig.add_axes([.081,.213,.862,.547])
    fig.text(.048,.91,'Qwen2.5-3B 的 16 卡纯 PD 仿真前沿',weight='bold',fontsize=26)
    fig.text(.049,.848,'同一整机吞吐下，曲线越高，用户生成越快。横轴采用仿真窗口内实际输出。',fontsize=15,color='#425F73')
    ax.set_axisbelow(True)
    ax.grid(axis='y',linewidth=.8,color='#DAE4EB')
    for i,d in enumerate(DEVICES):
        rows=sorted([r for r in pts if r['device']==d],key=lambda r:r['tps'])
        x=[p['tps']/1000 for p in rows];y=[p['user']for p in rows]
        ax.plot(x,y,marker=['o','s','^'][i],markersize=3.5,markeredgewidth=0,
          color=colors[i],label=names[i],linewidth=2.4,solid_capstyle='round')
        ax.plot(x[-1],y[-1],marker='o',color=colors[i],markersize=7,markeredgecolor='white',markeredgewidth=1)
        off=[(5,10),(6,9),(6,9)][i]
        ax.annotate(f'{x[-1]:.2f}',xy=(x[-1],y[-1]),xytext=off,textcoords='offset points',color=colors[i],fontsize=12,weight='bold')
    ax.set_ylim(0,1600);ax.set_xlim(0,122);ax.set_xticks(range(0,121,10));ax.set_yticks(range(0,1601,200))
    ax.tick_params(axis='both',length=0,pad=8)
    ax.set_xlabel('整机输出（千 token/s）',fontsize=14,labelpad=12)
    ax.text(0.,1.048,'单用户生成速度（token/s）',transform=ax.transAxes,fontsize=14,weight='bold')
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.016),ncol=3,frameon=False,handlelength=2.2,borderpad=0.,fontsize=12)
    fig.text(.05,.084,'主实验使用连续打包和异步接收。每档负载独立搜索卡数与副本，10 轮均稳定且首字时间 P95 不超过 200 ms。',fontsize=11.5,color='#425F73')
    fig.text(.05,.038,'H200 用 AI Lab 的 TP2 整图实测校准。HPP2 用理论模型，跨机 KV 来自 H200 代理测试和外推。末点数字表示最高合格整机输出。',fontsize=11.5,color='#425F73')
    for ext in ('png','svg'):fig.savefig(out/('Frontier_Qwen25_3B_PD16_Pareto.'+ext),dpi=140)
    plt.close(fig)

if __name__=='__main__':figure(Path(sys.argv[1]))
