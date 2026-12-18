"""Verify the V7.1 history8 replay and draw a one-page measured-versus-simulated chart.

Requires Python 3.10+, Matplotlib and a CJK typeface (Microsoft YaHei or Noto Sans CJK SC).
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import csv
import json
import math
import re

KEYS = ("tps", "ttft", "tpot")
EXPECTED_LAYOUTS = (
    [f"CO-TP{i}" for i in (1, 2, 4, 8)]
    + [f"PD-P4TP{i}-D4TP{j}" for i in (1, 2, 4) for j in (1, 2, 4)]
)
FIXTURE = "data/fixtures/local8.json"
ROOT = Path(__file__).resolve().parents[2]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def valid(r):
    return r["suite"] == "history8" and r["version"] == "V7"


def verify(replay, repo):
    meta = json.loads((replay / "sol_assumptions.json").read_bytes())
    require(meta["model_revision"] == "V7.1", "Use output from the V7.1 replay")
    manifest = json.loads((replay / "manifest.json").read_bytes())
    refs = [r for r in read(replay / "v7.csv") if valid(r)]
    require(len(refs) == 39 and len({r["case"] for r in refs}) == 39, "Expected 39 cases")
    lookup = {r["case"]: r for r in refs}
    cases = [r for r in read(replay / "cases.csv") if valid(r)]
    require(len(cases) == 39 and {r["case"]: r for r in cases} == lookup, "Case tables differ")
    rounds = [r for r in read(replay / "rounds.csv") if valid(r)]
    require(len(rounds) == 195 and len({r["run"] for r in rounds}) == 195, "Expected 195 distinct runs")
    if repo:
        source = repo / FIXTURE
        require(sha256(source.read_bytes()).hexdigest() == manifest[FIXTURE], "Fixture hash mismatch")
        captured = {r["run"]:r for r in json.loads(source.read_bytes()) if r["suite"]=="history8"}
        require(set(captured) == {r["run"] for r in rounds}, "Fixture runs differ")
    groups = defaultdict(list)
    for r in rounds:
        key = r["case"]
        require(key == r["layout"] + "-B" + r["batch"], "Invalid deployment label")
        if repo:
            raw = captured[r["run"]]
            require(raw["case"] == key and len(raw["inputs"]) == int(r["batch"]), "Fixture identity")
            require(all(float(r["real_"+k]) == raw["truth"][k] for k in KEYS), "Measured values changed")
        groups[key].append(r)
    require(set(groups) == set(lookup), "Rounds not aligned with cases")
    require(sum(int(r["batch"]) for r in rounds) == 7280, "Unexpected request count")
    rows = []
    for layout in EXPECTED_LAYOUTS:
        for n in (16, 32, 64):
            key = layout + "-B" + str(n)
            target, rr = lookup[key], groups[key]
            require(len(rr) == int(target["n"]) == 5, "Expected five paired runs per case")
            row = dict(case=key, layout=layout, batch=n, rounds=5)
            for k in KEYS:
                real, sim = [median(float(x[prefix+k]) for x in rr) for prefix in ("real_", "sim_")]
                require(all(math.isfinite(z) and z > 0 for z in (real, sim)), "Invalid times or TPS")
                require((real,sim) == (float(target["real_"+k]),float(target["sim_"+k])), "Median mismatch")
                err = 100 * (sim / real - 1)
                require(math.isclose(err, float(target[k+"_error_pct"]), abs_tol=1e-10), "Error mismatch")
                row["real_"+k] = real
                row["sim_"+k] = sim
                row[k+"_delta"] = sim - real
                row[k+"_error_pct"] = err
                row[k+"_abs_error_pct"] = abs(err)
                row[k+"_within_5pct"] = abs(err) <= 5
            row["all_within_5pct"] = all(row[k+"_within_5pct"] for k in KEYS)
            rows.append(row)
    source_summaries = {r["arch"]: r for r in read(replay / "ablation.csv") if valid(r)}
    sums = []
    for arch in ("all","CO","PD"):
        selected = [r for r in rows if arch == "all" or r["layout"].startswith(arch)]
        ref = source_summaries[arch]
        require(len(selected) == int(ref["groups"]), "Wrong deployment count")
        record = dict(arch=arch, cases=len(selected), paired_rounds=5*len(selected))
        for k in KEYS:
            ape = [r[k+"_abs_error_pct"] for r in selected]
            record[k+"_mape_pct"] = mean(ape)
            record[k+"_within_5pct"] = sum(v<=5 for v in ape)
            record[k+"_bias_pct"] = mean(r[k+"_error_pct"] for r in selected)
            record[k+"_worst_pct"] = max(ape)
            record[k+"_worst_case"] = max(selected,key=lambda r:r[k+"_abs_error_pct"])["case"]
            require(math.isclose(mean(ape),float(ref[k+"_mape"]),abs_tol=1e-10), "MAPE mismatch")
        record["all_within_5pct"] = sum(r["all_within_5pct"] for r in selected)
        sums.append(record)
    return rows, sums


def draw(rows, summary, out, font):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.patches import Rectangle

    # Coordinates use a single grid in typographic points. The PDF retains searchable text.
    W, H = 1272, 1562
    fig = plt.figure(figsize=(W/72,H/72),dpi=100,facecolor="white")
    ax = fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    matplotlib.rcParams["pdf.fonttype"] = 42
    if font is None:
        names = {f.name for f in fm.fontManager.ttflist}
        font = next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","WenQuanYi Zen Hei")
                     if f in names), None)
    require(font, "Provide a Chinese font family via --font")
    navy,muted,light,precise = "#102C43","#476178","#D4DFE8","#134B71"
    down,up="#2169A4","#C45118"
    xmargin=36
    xend=W-xmargin
    x0=255
    span=(xend-x0)/3
    title_y=46
    table_y=243
    line_h=29
    limit=40
    hbar=54
    zero=215
    labels=[]
    def txt(x,y,label,s=14,c=navy,align="left",bold=False,num=False):
        face="DejaVu Sans" if num else font
        t=ax.text(x,y,str(label),va="center",ha=align,fontsize=s,fontfamily=face,
                  fontweight="bold" if bold else "normal",color=c)
        labels.append(t)
        return t
    def line(x1,y1,x2,y2,col=light,lw=.8):
        ax.plot([x1,x2],[y1,y2],color=col,lw=lw,solid_capstyle="butt",zorder=1)
    def rect(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,edgecolor="none",facecolor=c,linewidth=0,zorder=0))
    txt(xmargin,title_y,"8 卡 H200 的 39 组仿真与实测对比",31,bold=True)
    txt(xend,title_y,"Qwen3-4B   /   Frontier V7.1",17,muted,"right",num=True)
    txt(xmargin,92,"每组回放 5 轮，沿用实测请求的到达时间和路由。输入 512 token，输出 64 token。",16,muted)
    line(xmargin,119,xend,119,navy,1.6)
    txt(xmargin,145,"39 组平均绝对百分比误差",15,navy,bold=True)
    txt(xmargin,179,"三项误差均在 ±5% 内",14,muted)
    txt(xmargin+169,179,f"{summary['all_within_5pct']} 组",16,navy,bold=True)
    groupnames=("总吞吐 TPS（token/s）","首 token 时延 TTFT（ms）","后续每 token 用时 TPOT（ms）")
    for j,(m,title) in enumerate(zip(KEYS,groupnames)):
        x=x0+j*span
        line(x,130,x,198)
        txt(x+13,145,title,16,bold=True)
        txt(x+13,180,f"{summary[m+'_mape_pct']:.2f}%",24,precise,bold=True,num=True)
        txt(x+span-15,180,f"{summary[m+'_within_5pct']} / 39 组在 ±5% 内",14,muted,"right")
    rect(xmargin,207,xend-xmargin,36,"#E9F0F6")
    txt(xmargin+9,225,"部署方式",14,bold=True)
    txt(x0-12,225,"请求数",14,align="right",bold=True)
    for j in range(3):
        a=x0+j*span
        txt(a+78,225,"实测",14,align="right",bold=True)
        txt(a+151,225,"仿真",14,align="right",bold=True)
        txt(a+240,225,"相对误差",14,align="center",bold=True)
    yend=table_y+39*line_h
    for g in range(13):
        y=table_y+3*g*line_h
        if g%2:rect(xmargin,y,xend-xmargin,3*line_h,"#F4F8FB")
        label=rows[3*g]["layout"]
        if label.startswith("CO"):
            title=label.replace("CO-","CO    ")
            txt(xmargin+9,y+1.5*line_h,title,15,bold=True,num=True)
        else:
            p,d=re.fullmatch(r"PD-P4TP(\d)-D4TP(\d)",label).groups()
            txt(xmargin+9,y+line_h,"PD   P4 / D4",14,bold=True,num=True)
            txt(xmargin+9,y+2*line_h,f"TP{p}  /  TP{d}",14,muted,num=True)
        if g:line(xmargin,y,xend,y,navy if g==4 else light,1.35 if g==4 else .75)
    for j in range(3):
        a=x0+j*span
        line(a,207,a,yend)
        line(a+zero,table_y,a+zero,yend,"#B9CAD8",.85)
    for i,r in enumerate(rows):
        y=table_y+line_h*(i+.5)
        txt(x0-17,y,r["batch"],14,navy,"right",num=True)
        for j,m in enumerate(KEYS):
            a=x0+j*span
            precision=(0,2,3)[j]
            value=lambda k:f"{r[k+'_'+m]:,.{precision}f}"
            txt(a+79,y,value("real"),14,navy,"right",num=True)
            txt(a+153,y,value("sim"),14,navy,"right",num=True)
            v=r[m+"_error_pct"]
            require(abs(v)<=limit,"Increase chart axis range")
            c=down if v<0 else up
            width=abs(v)*hbar/limit
            if width>0:
                center=a+zero
                rect(center if v>=0 else center-width,y-5.4,width,10.8,c)
            signed=f"{v:+.2f}%".replace("-","−")
            txt(a+span-8,y,signed,13.2,c,"right",abs(v)>5,num=True)
    line(xmargin,yend,xend,yend,navy,1.4)
    txt(xmargin,yend+30,"相对误差 =（仿真值 − 实测值）/ 实测值。",14,navy)
    txt(xmargin+305,yend+30,"蓝色向左表示低估",14,down,bold=True)
    txt(xmargin+445,yend+30,"橙色向右表示高估",14,up,bold=True)
    txt(xend,yend+30,"三列误差条使用同一比例尺（−40% 至 +40%）。粗体表示超出 ±5%。",14,muted,"right")
    txt(xmargin,yend+65,"每轮对请求时延取平均，逐组对实测和仿真分别取 5 轮中位数。平均绝对百分比误差（MAPE）按 39 组等权计算，使用未取整数据。",14,muted)
    txt(xmargin,yend+97,"CO 表示预填充与解码共用设备，PD 将两阶段各分配 4 张卡。PD 的 TP 数值依次表示预填充和解码的张量并行度。",14,muted)
    case=next(r for r in rows if r["case"]=="PD-P4TP4-D4TP2-B64")
    signed=lambda x:f"{x:+.2f}%".replace("-","−")
    comment=("PD 的 TP4 / TP2 配置在 64 个请求下，吞吐误差仅 "+signed(case['tps_error_pct'])+
             "，但 TTFT 误差为 "+signed(case['ttft_error_pct'])+"，TPOT 误差为 "+signed(case['tpot_error_pct'])+"。")
    txt(xmargin,yend+145,comment,16,navy,bold=True)
    fig.canvas.draw()
    boxes=[(t,t.get_window_extent()) for t in labels]
    for i,(t,b) in enumerate(boxes):
        require(b.x0>0 and b.y0>0 and b.x1<fig.bbox.width and b.y1<fig.bbox.height,
                "Out of bounds "+t.get_text())
        for u,b2 in boxes[i+1:]:
            if b.overlaps(b2):
                raise ValueError(f"Labels overlap: {t.get_text()} and {u.get_text()}")
    fig.savefig(out/"accuracy39.png",dpi=180)
    fig.savefig(out/"accuracy39.pdf",metadata={"Title":"Frontier V7.1 | Qwen3-4B | 8 H200 | 39 cases"})
    plt.close(fig)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repo",type=Path,default=ROOT)
    p.add_argument("--no-plots",action="store_true")
    p.add_argument("--font",help="Installed CJK font family override")
    args=p.parse_args()
    rows,sums=verify(args.replay,args.repo)
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.no_plots:
        draw(rows,sums[0],args.out,args.font)
    write(args.out/"accuracy39.csv",rows)
    write(args.out/"accuracy39_summary.csv",sums)
    print(f"Verified {len(rows)} cases and {sum(r['rounds'] for r in rows)} runs")
    print(sums[0])


if __name__=="__main__":
    main()
