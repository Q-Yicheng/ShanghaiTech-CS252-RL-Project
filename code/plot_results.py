"""Build report and slide figures from the experiment CSV files.

Run with no arguments for the full set, or pass phase, policy, quality or learning.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
import atexit
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "figures"
NAVY, ORANGE, TEAL, GRAY = "#174b72", "#ba4b08", "#007d6c", "#626976"
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "font.family": "DejaVu Sans", "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#222222",
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.axisbelow": True, "lines.linewidth": 1.8, "pdf.fonttype": 42,
    "legend.frameon": False,
})


def read_csv(stem):
    with (RES / f"{stem}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


ZH_LABELS = {
    "Specialization strength": "专家专长强度",
    r"Communication price $\lambda$": r"通信单价 $\lambda$",
    "Optimized break-even price": "策略优化后的临界通信单价",
    "Network efficiency gain\nvs. large model (%)": "网络相对大模型的效率增幅（%）",
    "Efficiency at full specialization": "专长强度为 1 时的效率",
    "Selected policy by price": "各通信单价下的最优策略",
    "Network": "专家网络", "Single large": "单一大模型",
    "Frozen at zero price": "固定零单价下的策略", "No handoff": "禁止交接",
    "Success / total cost": "成功数 / 总成本",
    "Handoffs / task": "每题交接次数", "Easy-task success": "常规题成功率",
    "Hard-task success": "难题成功率", "Expected value per task": "每题期望值",
    "Efficiency near the quality limit": "难题成功率门槛与效率",
    "Cost to match both quality floors": "同时达到两项质量门槛的成本",
    "Required hard-task success probability": "要求的难题成功率",
    "Best feasible success / cost": "可行策略的最高效率",
    "Minimum total cost per task": "每题最低总成本",
    "Balanced mix": "均衡任务分布", "Rare hard tasks": "难题稀少的分布",
    "Tasks observed (log scale)": "已观测任务数（对数刻度）",
    "Realized cumulative success / cost": "实际累计成功数 / 总成本",
}


@lru_cache(maxsize=1)
def sc_font():
    """Select the Simplified Chinese face even when fonts share a TTC file."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont
    family = "Noto Sans CJK SC"
    font = subprocess.check_output(["fc-match","-f","%{family}\n%{file}\n%{index}",family],text=True)
    selected, file_name, index = font.strip().splitlines()
    if family not in selected:
        raise RuntimeError("Install Noto Sans CJK SC to render Chinese figures, or use --language en.")
    scratch = tempfile.TemporaryDirectory(prefix="si252-font-")
    atexit.register(scratch.cleanup)
    dest = Path(scratch.name) / "plot-glyphs.ttf"
    with TTFont(file_name,fontNumber=int(index)) as source:
        # Matplotlib Type 42 embedding requires quadratic TrueType outlines.
        # Convert only the plotted characters from the installed Noto CFF face.
        chars = set("".join(ZH_LABELS.values()) + "0123456789−. lp")
        cmap = {ord(c): g for c in chars if (g := source.getBestCmap().get(ord(c)))}
        names = [".notdef", *sorted(set(cmap.values()) - {".notdef"})]
        upm = source["head"].unitsPerEm
        glyph_set = source.getGlyphSet()
        glyphs = {}
        for name in names:
            pen = TTGlyphPen(None)
            glyph_set[name].draw(Cu2QuPen(pen, max_err=.001*upm, reverse_direction=True))
            glyphs[name] = pen.glyph()
        output = FontBuilder(upm, isTTF=True)
        output.setupGlyphOrder(names)
        output.setupCharacterMap(cmap)
        output.setupGlyf(glyphs)
        output.setupHorizontalMetrics({n:source["hmtx"][n] for n in names})
        output.setupHorizontalHeader(ascent=source["hhea"].ascent, descent=source["hhea"].descent)
        info = {"familyName":"SI252 Chinese Figure Subset","styleName":"Regular",
                "psName":"SI252-Chinese-Figures","fullName":"SI252 Chinese Figure Subset"}
        for key, index in [("copyright", 0),("licenseDescription", 13),("licenseInfoURL", 14)]:
            if value := source["name"].getDebugName(index):
                info[key] = value
        output.setupNameTable(info)
        output.setupOS2(sTypoAscender=source["OS/2"].sTypoAscender,
                        sTypoDescender=source["OS/2"].sTypoDescender,
                        usWinAscent=source["OS/2"].usWinAscent, usWinDescent=source["OS/2"].usWinDescent)
        output.setupPost()
        output.save(dest)
    return font_manager.FontProperties(fname=dest)



def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    for language in LANGUAGES:
        suffix = "" if language == "en" else "_zh"
        if language == "zh":
            face = sc_font()
            for label in fig.findobj(Text):
                translated = ZH_LABELS.get(label.get_text())
                if translated:
                    size = label.get_fontsize()
                    label.set_fontproperties(face)
                    label.set_fontsize(size)
                    label.set_text(translated)
        fig.savefig(FIGS / f"{name}{suffix}.pdf", bbox_inches="tight", pad_inches=0.08,
                    metadata={"Creator": "SI252 course project, plot_results.py",
                              "CreationDate": None, "ModDate": None})
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, loc="left", pad=8)
    ax.grid(axis="y", color="#d9dfe3", lw=.6)


def phase():
    rows = read_csv("oracle_grid")
    large = {(float(r["strength"]), float(r["price"])): float(r["ratio"])
             for r in rows if r["system"] == "large"}
    net = {(float(r["strength"]), float(r["price"])): float(r["ratio"])
           for r in rows if r["system"] == "network"}
    s = np.array(sorted({k[0] for k in net}))
    p = np.array(sorted({k[1] for k in net}))
    delta = np.array([[100*(net[x, y]/large[x, y] - 1) for x in s] for y in p])
    # Cell edges are halfway between the evaluated points; clip plot to grid domain.
    fig, ax = plt.subplots(figsize=(6.9, 3.2), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("efficiency", ["#b75e27", "#fcf8ed", "#18698f"])
    lim = np.ceil(np.max(np.abs(delta))/10)*10
    img = ax.pcolormesh(s, p, delta, shading="nearest", cmap=cmap,
                        norm=TwoSlopeNorm(0.0, -lim, lim), rasterized=False)
    ax.set(xlabel="Specialization strength", ylabel=r"Communication price $\lambda$",
           xlim=(s.min(), s.max()), ylim=(p.min(), p.max()))
    threshold = [r for r in read_csv("thresholds") if r["status"] == "crosses"]
    ax.plot([float(r["strength"]) for r in threshold],
            [float(r["oracle_threshold"]) for r in threshold],
            color="#191919", lw=1.6, marker=".", ms=3.6, label="Optimized break-even price")
    ax.legend(loc="upper left", frameon=True, framealpha=.9, facecolor="white",
              edgecolor="none", handlelength=2.0, fontsize=9)
    cbar = fig.colorbar(img, ax=ax, pad=.02, shrink=.94, aspect=21)
    cbar.set_label("Network efficiency gain\nvs. large model (%)")
    save(fig, "phase")


def policy():
    grid = [r for r in read_csv("oracle_grid") if float(r["strength"]) == 1.]
    def system(name):
        return sorted([r for r in grid if r["system"] == name], key=lambda r: float(r["price"]))
    net, large, locked = [system(n) for n in ("network", "large", "locked")]
    prices = np.array([float(r["price"]) for r in net])
    def vec(data, k):
        return np.array([float(r[k]) for r in data])
    zero = net[0]
    frozen = float(zero["success"])/(float(zero["compute"]) + prices*float(zero["messages"]))
    edge = next(r for r in read_csv("thresholds") if float(r["strength"]) == 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.08), layout="constrained")
    panel(left, "Efficiency at full specialization")
    panel(right, "Selected policy by price")
    lines = []
    for y, label, c, ls in [(vec(net,"ratio"),"Network",NAVY,"-"),
                             (frozen,"Frozen at zero price",TEAL,"--"),
                             (vec(large,"ratio"),"Single large",ORANGE,"-."),
                             (vec(locked,"ratio"),"No handoff",GRAY,":")]:
        lines += left.plot(prices,y, ls, label=label, color=c)
    left.set(xlabel=r"Communication price $\lambda$", ylabel="Success / total cost")
    left.legend(handles=lines, fontsize=7.8, loc="upper right")
    for k, col in [("oracle_threshold", NAVY), ("frozen_threshold", TEAL)]:
        left.scatter(float(edge[k]), float(large[0]["ratio"]), s=24, color=col,
                     edgecolor="white", linewidth=.6, zorder=3)
    for k, label, c, marker in [("messages","Handoffs / task",NAVY,"s"),
                                 ("easy_a_success","Easy-task success",ORANGE,"^"),
                                 ("hard_success","Hard-task success",TEAL,"o")]:
        # Policies can jump between evaluated prices. Mark only the observed points.
        right.plot(prices, vec(net,k), linestyle="none", marker=marker, ms=3.5,
                   color=c, label=label)
    right.set(xlabel=r"Communication price $\lambda$", ylabel="Expected value per task",
              ylim=(0,1.05))
    right.legend(fontsize=7.8, loc="lower left")
    for ax in (left, right):
        ax.set_xlim(0, 1.5)
    save(fig, "policy")


def quality():
    rows = [r for r in read_csv("quality") if float(r["strength"]) == .9 and
            float(r["price"]) == .9 and int(r["feasible"])]
    fig, (left, right) = plt.subplots(1,2, figsize=(7.2, 2.9), layout="constrained")
    panel(left, "Efficiency near the quality limit")
    panel(right, "Cost to match both quality floors")
    matched = [r for r in read_csv("matched_quality")
               if float(r["strength"]) == .9 and int(r["feasible"])]
    styles = [("network", "Network", NAVY, "o", "-"),
              ("large", "Single large", ORANGE, "^", "--")]
    for sys, label, color, marker, ls in styles:
        branch = sorted([r for r in rows if r["objective"] == "ratio" and
                         r["system"] == sys and float(r["floor"]) >= .55],
                        key=lambda r: float(r["floor"]))
        costs = sorted([r for r in matched if r["system"] == sys],
                       key=lambda r: float(r["price"]))
        for ax, series, horizontal, vertical in [(left,branch,"floor","ratio"),
                                                 (right,costs,"price","cost")]:
            ax.plot([float(r[horizontal]) for r in series],
                    [float(r[vertical]) for r in series], ls, marker=marker,
                    label=label, color=color, ms=3.8)
    for ax in (left,right):
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.legend(fontsize=8, loc="best")
    left.set(xlim=(.54,.75), xlabel="Required hard-task success probability",
             ylabel="Best feasible success / cost")
    right.set(xlabel=r"Communication price $\lambda$", ylabel="Minimum total cost per task")
    save(fig, "quality")


def learning():
    rows = read_csv("online_runs")
    label_order = ["SC-WNPG", "COLD", "SC-local", "SC-no-price"]
    seen_methods = set(r["method"] for r in rows)
    assert set(label_order) <= seen_methods, seen_methods
    fig, axes = plt.subplots(1,2, figsize=(7.2,3.2), sharey=True, layout="constrained")
    for ax, scenario, title in zip(axes, ["balanced","rare_hard"],
                                   ["Balanced mix", "Rare hard tasks"]):
        panel(ax, title)
        for meth, color, marker, line in zip(label_order, [NAVY, ORANGE, TEAL, GRAY],
                                             ["o","^","s","D"], ["-","--","-.",":"]):
            sub = [r for r in rows if r["method"] == meth and r["scenario"] == scenario]
            assert sub, (meth, scenario)
            ks = sorted({int(r["episodes"]) for r in sub})
            ys, hs = [], []
            for k in ks:
                at_k = [r for r in sub if int(r["episodes"]) == k]
                assert len({r["seed"] for r in at_k}) == len(at_k) >= 2
                samples = np.array([float(r["cumulative_ratio"]) for r in at_k])
                ys.append(samples.mean())
                hs.append(student_t.ppf(.975,len(samples)-1)*samples.std(ddof=1)/np.sqrt(len(samples)))
            ax.errorbar(ks,ys, yerr=hs, capsize=2.1, elinewidth=.9, lw=1.6, color=color,
                        marker=marker, linestyle=line, ms=4.4, label=meth)
        ax.set_xscale("log")
        ax.set_xticks(ks, [f"{k:,}" for k in ks], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("Tasks observed (log scale)")
    axes[0].set_ylabel("Realized cumulative success / cost")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center", ncol=4, fontsize=8)
    save(fig, "learning")


if __name__ == "__main__":
    plots = {"phase": phase, "policy": policy, "quality": quality, "learning": learning}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", help="default: all figures")
    parser.add_argument("--language", choices=["en", "zh", "both"], default="both")
    args = parser.parse_args()
    LANGUAGES = ["en", "zh"] if args.language == "both" else [args.language]
    for name in args.figures or plots:
        if name not in plots:
            parser.error(f"Unknown figure {name}. Choose from {', '.join(plots)}")
        plots[name]()
