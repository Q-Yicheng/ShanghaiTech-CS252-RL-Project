"""Figures for noisy progress signals and deployment readouts, drawn from raw CSVs."""
import argparse

import plot_results as style
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.stats import t

from plot_results import NAVY, ORANGE, TEAL, GRAY, panel, read_csv


LABELS = {
    "Break-even tariff": "临界通信单价",
    "Moderate specialists, tariff 0.15": "中等专长强度，通信单价 0.15",
    "Signal error probability": "进度信号误判概率",
    "Network break-even price": "专家网络的临界通信单价",
    "Gain over large model (%)": "相对大模型的效率增幅（%）",
    "Adaptive network": "自适应专家网络", "Fixed schedule": "预定调用顺序",
    "Type-aware, no handoff": "按类型选择专家并锁定", "Large-model reference": "大模型基准",
    "Readout change at 8,000 tasks": "第 8,000 题时的策略读出效果",
    "Efficiency change (×1,000)": "效率变化（放大 1,000 倍）",
    "Paired mean and 95% CI": "配对均值与 95% 置信区间",
    "Cheap": "低通信成本", "Near boundary (0.85)": "临界点附近（0.85）",
    "Above boundary (0.90)": "临界点以上（0.90）", "Rare hard": "难题稀少",
    "Price conflict": "成本定价冲突", "Epoch handover": "跨分段交接策略",
    "Tail mixture": "尾部策略混合", "Last actor": "末次策略",
    "Final policies at tariff 0.85": "通信单价为 0.85 时的最终策略",
    "Deployment efficiency": "部署效率", "Fraction of seeds at or below": "不超过该效率的种子比例",
    "Large oracle": "大模型最优效率",
    "At a hard-task epoch boundary": "难题策略跨分段时",
    "Handover minus last (×1,000)": "交接相对末次的效率差（×1,000）",
    "SC-WNPG reset": "SC-WNPG 重置", "COLD shadow": "COLD 对照事件",
    "Mean and 95% CI": "均值与 95% 置信区间",
    "Win counts at tariff 0.85": "通信单价 0.85 时的胜出次数",
    "Seeds beating the large model": "优于单一大模型的种子数",
    "Pooling gain by setting": "各设置下合并计数带来的增益",
    "Paired efficiency gain ×1,000 (mean ± 95% CI)": "配对效率增益 ×1,000（均值 ± 95% 区间半宽）",
    "Training tasks": "训练任务数", "Raw SC actor": "原始 SC 策略",
    "Unpooled": "独立估计", "Pooled": "合并估计",


}
SCENARIOS = {
    "cheap": "Cheap", "boundary_low": "Near boundary (0.85)",
    "boundary_high": "Above boundary (0.90)", "rare": "Rare hard", "conflict": "Price conflict",
}
READOUTS = {
    "last": ("Last actor", GRAY, "--"), "handover": ("Epoch handover", NAVY, "-"),
    "tail8": ("Tail mixture", TEAL, "-."),
}


def observation():
    edges, grid = read_csv("observation_thresholds"), read_csv("observation_grid")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25,3.13), layout="constrained")
    panel(a, "Break-even tariff")
    panel(b, "Moderate specialists, tariff 0.15")
    for s, col, ls, marker in [(1, NAVY, "-", "o"), (.9, TEAL, "--", "s"),
                                (.5, ORANGE, "-.", "^")]:
        branch = sorted([r for r in edges if r["system"] == "network" and
                         np.isclose(float(r["strength"]), s)], key=lambda r: float(r["noise"]))
        assert len(branch) >= 2
        x = [float(r["noise"]) for r in branch]
        y = [float(r["threshold"]) if r["threshold"] and np.isfinite(float(r["threshold"]))
             else np.nan for r in branch]
        a.plot(x,y,ls,marker=marker,ms=3.2,color=col,label=rf"$z={s:g}$")
    # The precommitted schedule ignores the signal. The large-model reference
    # is separately optimized at each noise level.
    filtered = [r for r in grid if np.isclose(float(r["strength"]), .5) and
                np.isclose(float(r["price"]), .15)]
    ref = {float(r["noise"]):float(r["ratio"]) for r in filtered if r["system"]=="large"}
    for system, label, color, marker, line in [
        ("network","Adaptive network",NAVY,"o","-"),("scheduled","Fixed schedule",TEAL,"s","--"),
        ("locked","Type-aware, no handoff",ORANGE,"^","-.")]:
        branch = sorted([r for r in filtered if r["system"]==system],key=lambda r:float(r["noise"]))
        assert branch and len(branch)==len(ref)
        x = [float(r["noise"]) for r in branch]
        y = [100*(float(r["ratio"])/ref[eps]-1) for eps,r in zip(x,branch)]
        b.plot(x,y,line,marker=marker,ms=3.2,color=color,label=label)
    b.axhline(0, color=GRAY, lw=.85, ls=":", zorder=0)
    a.set_ylabel("Network break-even price")
    b.set_ylabel("Gain over large model (%)")
    for ax in (a,b):
        ax.set(xlabel="Signal error probability", xlim=(-.01,.51), xticks=[0,.1,.2,.3,.4,.5])
        ax.legend(fontsize=7.7, loc="best", frameon=True, edgecolor="none", facecolor="white")
    style.save(fig,"observation")


def readout():
    rows = read_csv("readout_runs")
    data = {(r["scenario"],r["method"],r["readout"],int(r["seed"])):float(r["final_ratio"]) for r in rows}
    assert len(data) == len(rows), "Multiple final evaluations for one policy seed"
    fig, (a,b) = plt.subplots(1,2,figsize=(7.4,3.06),layout="constrained",
                              gridspec_kw={"width_ratios":[1.13,1.]})
    panel(a, "Readout change at 8,000 tasks")
    panel(b, "At a hard-task epoch boundary")
    for i, scenario in enumerate(SCENARIOS):
        seeds = sorted(k[3] for k in data if k[:3]==(scenario,"SC-WNPG","last"))
        assert len(seeds)>=2
        baseline = np.array([data[scenario,"SC-WNPG","last",seed] for seed in seeds])
        for readout, offset, marker in [("handover",-.13,"o"),("tail8",.13,"s")]:
            label,color,_ = READOUTS[readout]
            current = np.array([data[scenario,"SC-WNPG",readout,seed] for seed in seeds])
            delta = 1000*(current - baseline)
            half = t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
            a.errorbar(delta.mean(),i+offset,xerr=half,fmt=marker,color=color,ms=4,
                       capsize=2.1,lw=1.3,label=label if i==0 else None)
    a.axvline(0,color=GRAY,lw=.9,ls=":")
    ticklabels = list(SCENARIOS.values())
    font = None
    if style.LANGUAGES == ["zh"]:
        ticklabels = [LABELS[label] for label in ticklabels]
        font = style.sc_font()
    a.set(yticks=np.arange(len(SCENARIOS)),
          ylim=(len(SCENARIOS)-.48,-.52), xlabel="Efficiency change (×1,000)")
    a.set_yticklabels(ticklabels,fontproperties=font,fontsize=8)
    a.xaxis.set_major_locator(MaxNLocator(5))
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="outside lower center", ncol=2)
    events = read_csv("readout_event_runs")
    for i, method in enumerate(("SC-WNPG","COLD")):
        event = {(r["readout"], int(r["seed"])):float(r["final_ratio"])
                 for r in events if r["method"]==method and int(r["event_observed"])==1}
        seeds = sorted(seed for readout,seed in event if readout=="last")
        deltas = np.array([1000*(event["handover",seed]-event["last",seed]) for seed in seeds])
        assert len(seeds)>=2
        half = t.ppf(.975,len(seeds)-1)*deltas.std(ddof=1)/np.sqrt(len(seeds))
        # Horizontal offsets only separate same-method seeds; they encode no statistic.
        color = NAVY if i==0 else GRAY
        b.scatter(i+np.linspace(-.14,.14,len(seeds)),deltas,s=14,
                  color=color,alpha=.36,linewidth=0)
        b.errorbar(i+.23,deltas.mean(),yerr=half,fmt="D",ms=4.3,color="#222222",
                   capsize=2.5,lw=1.5,label="Mean and 95% CI" if i==0 else None)
    event_labels = ["SC-WNPG reset","COLD shadow"]
    if style.LANGUAGES == ["zh"]:
        event_labels = [LABELS[label] for label in event_labels]
    b.set_xticks([0,1],event_labels,fontproperties=font,fontsize=8)
    b.set_ylabel("Handover minus last (×1,000)")
    b.set_xlim(-.28,1.36)
    b.axhline(0,color=GRAY,lw=1,ls=":")
    b.legend(fontsize=7.5,loc="upper right",frameon=True,edgecolor="none",facecolor="white")
    style.save(fig,"readout")


def decode():
    """Deployment-only comparison on a seed set independent of epoch handover."""
    records = read_csv("decode_runs")
    ratios = {(r["scenario"],int(r["episodes"]),r["readout"],int(r["seed"])):
              float(r["ratio"]) for r in records}
    assert len(ratios) == len(records), "Repeated deployment evaluation"
    horizons = (1000,8000)
    fig, (a,b) = plt.subplots(1,2,figsize=(7.5,3.1),layout="constrained",
                              gridspec_kw={"width_ratios":[1,1.03]})
    panel(a,"Win counts at tariff 0.85")
    b.set_title("Pooling gain by setting",loc="left",pad=8)
    for j,(key,label,color) in enumerate([("last","Raw SC actor",GRAY),
                                         ("unpooled","Unpooled",TEAL),("pooled","Pooled",NAVY)]):
        counts = []
        for horizon in horizons:
            block = [r for r in records if r["scenario"]=="boundary_low" and
                     int(r["episodes"])==horizon and r["readout"]==key]
            assert len(block)==64 and len({r["seed"] for r in block})==64
            counts.append(sum(float(r["ratio"]) > float(r["large_oracle"])+1e-12 for r in block))
        bars = a.bar(np.arange(2)+(j-1)*.24,counts,width=.22,color=color,label=label)
        a.bar_label(bars,padding=1.7,fontsize=8)
    a.set(xticks=[0,1],xticklabels=["1,000","8,000"],xlabel="Training tasks",
          ylabel="Seeds beating the large model",ylim=(0,72),yticks=[0,16,32,48,64])
    handles,labels = a.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="outside lower center",fontsize=8)
    gain = np.empty((len(SCENARIOS),len(horizons)))
    half = np.empty_like(gain)
    for i,setting in enumerate(SCENARIOS):
        for j,h in enumerate(horizons):
            seeds = sorted(seed for sc,k,method,seed in ratios
                           if (sc,k,method)==(setting,h,"pooled"))
            assert len(seeds)==64
            diff = np.array([1000*(ratios[setting,h,"pooled",seed]-
                                   ratios[setting,h,"unpooled",seed]) for seed in seeds])
            gain[i,j] = diff.mean()
            half[i,j] = t.ppf(.975,len(seeds)-1)*diff.std(ddof=1)/np.sqrt(len(seeds))
    limit = max(np.abs(gain).max(),1e-12)
    palette = LinearSegmentedColormap.from_list("pooling",["#eab391","#fbfbf9","#97c6d3"])
    b.imshow(gain,aspect="auto",cmap=palette,vmin=-limit,vmax=limit,interpolation="nearest")
    for i,j in np.ndindex(gain.shape):
        b.text(j,i,f"{gain[i,j]:+.3f} ± {half[i,j]:.3f}",ha="center",va="center",fontsize=8)
    chinese = style.LANGUAGES==["zh"]
    row_labels = [LABELS[label] if chinese else label for label in SCENARIOS.values()]
    b.set_yticks(np.arange(len(row_labels)),row_labels,
                 fontproperties=style.sc_font() if chinese else None,fontsize=8)
    b.set_xticks([0,1],["1,000","8,000"])
    b.set_xlabel("Paired efficiency gain ×1,000 (mean ± 95% CI)",fontsize=8)
    b.tick_params(length=0)
    for spine in b.spines.values():
        spine.set_visible(False)
    # Keep each cell legible at report-column scale.
    b.set_xticks([.5],minor=True)
    b.set_yticks(np.arange(.5,len(row_labels)-.5,1),minor=True)
    b.tick_params(which="minor",length=0)
    b.grid(which="minor",color="white",lw=1.4)
    style.save(fig,"decode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures",nargs="*",help="observation, readout and/or decode; defaults to all")
    parser.add_argument("--language",choices=["en","zh","both"],default="both")
    options = parser.parse_args()
    style.ZH_LABELS.update(LABELS)
    languages = ["en","zh"] if options.language=="both" else [options.language]
    plots = {"observation":observation,"readout":readout,"decode":decode}
    for name in options.figures or plots:
        if name not in plots:
            parser.error(f"Unknown figure {name}.")
        for language in languages:
            style.LANGUAGES = [language]
            plots[name]()
