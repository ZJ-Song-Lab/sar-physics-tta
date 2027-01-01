"""Full-width vector charts for the frozen-proposal SAR study.

Run from the experiment checkout with the phase19 score tables in place.
Every point in a seed-level summary averages the VV and VH proposal streams
first. Both streams use a dual-channel image and the DSSDD scenes are shared.
"""
from __future__ import annotations

import ast
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "papers" / "figures_journal"
FONT, W = "Times New Roman", 6.82
BLUE, TEAL, ORANGE = "#265B88", "#087F78", "#C76225"
INK, SLATE, GRID = "#172632", "#738696", "#DCE3E8"
SPLITS = ["new", "blind", "external", "rescaled"]
DS = SPLITS[2:]
SEEDS = [42, 123, 827, 2026, 3407]
POL = ["vv", "vh"]
METRICS = ["ap50", "ap75", "map5095"]
LABELS = ["AP50", "AP75", "AP50:95"]
KEY = ["split", "seed", "pol"]
TITLES = ["New", "Blind", "External", "Rescaled"]
SCHEME = [(BLUE, "o"), (TEAL, "s")]


def style():
    for weight in ("normal", "bold"):
        findfont(FontProperties(family=FONT, weight=weight), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": FONT, "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": "black", "axes.titlepad": 6, "axes.labelsize": 9,
        "axes.labelcolor": INK, "axes.edgecolor": SLATE, "axes.linewidth": .55,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.formatter.useoffset": False, "axes.unicode_minus": True,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "legend.fontsize": 9, "legend.frameon": False, "legend.handlelength": 1.4,
        "legend.handletextpad": .45, "legend.columnspacing": 1.7,
        "grid.color": GRID, "grid.linewidth": .55, "figure.dpi": 144,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.bbox": None,
    })


def tint(c, level):
    return 1 - (1 - np.array(to_rgb(c))) * level


def marker(c, m, label, line="none"):
    return Line2D([], [], color=c, marker=m, markeredgewidth=.65, ms=5,
                  linestyle=line, lw=1.2, label=label)


def legend(fig, handles):
    fig.legend(handles=handles, ncols=len(handles), loc="lower center",
               bbox_to_anchor=(.5, .018), borderaxespad=0, borderpad=.1)


def panels(n, height, left=.09, right=.98, bottom=.23, wspace=.2, ratios=None):
    fig, axes = plt.subplots(1, n, figsize=(W, height), width_ratios=ratios)
    fig.subplots_adjust(left=left, right=right, top=1-.32/height, bottom=bottom,
                        wspace=wspace)
    return fig, axes


def title(ax, j, name):
    ax.set_title(f"({chr(97+j)})  {name}")


def save(fig, stem):
    """Keep the TeX insertion size exact. Fail on clipped or overlapping text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        assert t.get_rotation() == 0 and t.get_fontsize() in (9, 10), t
        bounds = t.get_window_extent(renderer)
        if not fig.bbox.contains(*bounds.get_points()[0]) or not fig.bbox.contains(*bounds.get_points()[1]):
            raise ValueError(f"{stem} clipped text {t.get_text()} at {bounds}")
        for s, other in boxes:
            if bounds.overlaps(other):
                raise ValueError(f"{stem} overlap {s} / {t.get_text()} at {bounds}")
        boxes.append((t.get_text(), bounds))
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=400)
    print(f"{stem}  {W:.2f} x {fig.get_figheight():.2f} in")
    plt.close(fig)


def scores(name, splits=SPLITS, extra=()):
    frame = pd.read_csv(HERE / name)
    if "rounded" in frame:
        frame = frame[frame.rounded == 0].copy()
    if "invalid" in frame:
        assert frame.invalid.eq(0).all(), name
    assert np.isfinite(frame[METRICS]).all().all(), name
    group = ["mode", *extra]
    expected = set(product(splits, SEEDS, POL))
    for key, g in frame.groupby(group):
        if len(g) != len(expected) or set(g[KEY].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete or duplicate seed-stream scores for {name} {key}")
    assert not frame.duplicated(group + KEY).any(), name
    return frame


def run(frame, mode):
    return frame[frame["mode"] == mode].set_index(KEY)[METRICS].sort_index()


def per_seed(table):
    return table.groupby(level=["split", "seed"]).mean()


def summary(table):
    by_split = per_seed(table).groupby(level="split")
    return by_split.mean(), by_split.std(ddof=1)


def row_axis(ax, labels, show_labels=True):
    for k in range(0, len(labels), 2):
        ax.axhspan(k-.5, k+.5, color="#F4F7F9", lw=0, zorder=-5)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_yticks(range(len(labels)), labels if show_labels else [""]*len(labels))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def stability(delta):
    fig, axes = panels(3, 2.38, left=.083, bottom=.24, wspace=.135)
    changes = per_seed(delta)
    for j, (ax, metric, name) in enumerate(zip(axes, METRICS, LABELS)):
        title(ax, j, "Δ " + name)
        row_axis(ax, [str(s) for s in SEEDS], j == 0)
        ax.set_xlim(-1.6, 4.86)
        ax.set_xticks([-1, 0, 1, 2, 3, 4])
        ax.axvline(0, color=SLATE, lw=.8)
        for i, (split,(color, shape)) in enumerate(zip(DS, SCHEME)):
            v = changes.loc[split, metric].reindex(SEEDS).values
            y = np.arange(len(v)) + (i-.5)*.3
            ax.hlines(y, 0, v, lw=1.1, color=color)
            ax.scatter(v, y, s=19, c=color, marker=shape, linewidth=.5,
                       edgecolor="white", zorder=3)
    axes[0].text(-.12, 1.05, "Seed", transform=axes[0].transAxes, ha="center")
    legend(fig, [marker(c, m, s.title(), "-") for s,(c,m) in zip(DS, SCHEME)])
    save(fig, "exp_seed_stability_v3")


def distribution(base, mean):
    fig, axes = panels(3, 2.55, left=.056, right=.987, bottom=.237, wspace=.24)
    for j, (ax, metric, name) in enumerate(zip(axes, METRICS, LABELS)):
        title(ax, j, name)
        all_values = [t.loc[sp,metric].values for sp in DS for t in (base,mean)]
        tolerance = np.ptp(np.concatenate(all_values)) * .061
        for i, split in enumerate(DS):
            for k, (table, color) in enumerate([(base, BLUE), (mean, TEAL)]):
                pos = i + (k-.5)*.39
                v = table.loc[split, metric].unstack().reindex(index=SEEDS, columns=POL)
                props = {"color": color, "linewidth": .85}
                ax.boxplot(v.values.ravel(), positions=[pos], widths=[.30], whis=1.5,
                           patch_artist=True, showfliers=False, manage_ticks=False,
                           boxprops={"facecolor":tint(color,.16), "edgecolor":color, "linewidth":.9},
                           capprops=props, whiskerprops=props, medianprops={"color":INK, "linewidth":1.2})
                # Dodge nearby observations horizontally without changing a score.
                occupied = {}
                points = sorted((value,p) for p in range(2) for value in v.iloc[:,p])
                for value,p in points:
                    slots = [-1, -2, 0, 1, 2] if p == 0 else [1, 2, 0, -1, -2]
                    slot = next(s for s in slots if value-occupied.get(s,-np.inf) > tolerance)
                    occupied[slot] = value
                    ax.scatter(pos + slot*.079, value, s=12 if p == 0 else 15, marker=["o","^"][p],
                               edgecolor=color, facecolor="white" if p == 0 else color,
                               linewidths=.65, zorder=4)
        ax.margins(y=.09)
        ax.set_xlim(-.51,1.51)
        ax.set_xticks([0,1], TITLES[2:])
        ax.grid(axis="y")
    legend(fig, [Patch(facecolor=tint(c,.2),edgecolor=c,label=n) for c,n in
                 [(BLUE,"Centre"),(TEAL,"25-view mean")]] + [
        Line2D([],[],color=INK,mfc="white",marker="o",ms=4,linestyle="none",label="VV"),
        marker(INK,"^","VH")])
    save(fig, "exp_pair_distribution_v3")


def view_counts(means):
    fig, axes = panels(4, 2.27, left=.063, right=.992, bottom=.238, wspace=.38)
    for j, (ax, sp, name) in enumerate(zip(axes, SPLITS, TITLES)):
        title(ax, j, name)
        color = [BLUE, BLUE, TEAL, TEAL][j]
        y = means.loc[sp].values
        x = np.arange(len(y))
        ax.plot(x, y, marker="o", ms=5, mec="white", mew=.65, lw=1.45, color=color)
        ax.set_xticks(x, means.columns.astype(str))
        ax.set_xlim(-.53, 3.53)
        ymin, ymax = min(y)-.32*np.ptp(y), max(y)+.32*np.ptp(y)
        step = .5 if np.ptp(y) < 1.6 else 1
        ax.set_yticks(np.arange(np.ceil(ymin / step)*step, ymax, step))
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y")
        for xx, yy in zip(x,y):
            low = yy < min(y)+.45*np.ptp(y)
            if xx == 0:
                low = yy < y[1]
            ax.annotate(f"{yy:.2f}", (xx,yy), xytext=(0,-6 if low else 6),
                        textcoords="offset points", ha="center", va="top" if low else "bottom",
                        bbox=dict(facecolor="white",edgecolor="none",pad=.15))
    fig.text(.5,.025,"Views per proposal",ha="center")
    save(fig, "exp_view_count_v2")


def tta_scores(delta):
    fig, axes = panels(3, 2.18, left=.114, right=.979, bottom=.19, wspace=.18)
    avg, sd = summary(delta)
    for j, (ax,metric,name) in enumerate(zip(axes,METRICS,LABELS)):
        title(ax, j, "Δ " + name)
        row_axis(ax,TITLES,j==0)
        ax.axvline(0,color=SLATE,lw=.85)
        for i, sp in enumerate(SPLITS):
            v, err = avg.loc[sp,metric], sd.loc[sp,metric]
            color = TEAL if v > 0 else ORANGE
            ax.errorbar(v,i,xerr=err,fmt="o",color=color,capsize=3,elinewidth=1.05,
                        capthick=.8,ms=5,mec="white",mew=.75)
        limits = [(-2.7,4.5),(-8.6,4.5),(-3.85,3.85)][j]
        ax.set_xlim(*limits)
        ax.set_xticks([[-2,0,2,4],[-8,-6,-4,-2,0,2,4],[-3,-2,-1,0,1,2,3]][j])
    save(fig, "exp_tta_scores_v2")


def efficiency(means):
    fig, axes = panels(2, 2.33, left=.064, right=.988, bottom=.25, wspace=.17)
    x = np.arange(3)
    views = means.columns.to_numpy()
    for j, ax in enumerate(axes):
        title(ax,j,["AP50:95 gain", "Gain per additional evaluation"][j])
        for k,(sp,c) in enumerate(zip(DS,[BLUE,TEAL])):
            y = np.diff(means.loc[sp].values)
            if j:
                y /= np.diff(views)
            bars = ax.bar(x+(k-.5)*.44, y, width=.387, edgecolor=c, linewidth=.8,
                          color=tint(c,.31 if k==0 else .60),label=sp.title())
            ax.bar_label(bars,fmt="%.4f" if j else "%.3f",padding=3)
        ax.set_xlim(-.56, 2.56)
        ax.set_ylim(0, .57 if j else 1.14)
        ax.set_xticks(x,[f"{i} → {k}" for i,k in zip(views,views[1:])])
        ax.grid(axis="y")
    legend(fig, axes[0].get_legend_handles_labels()[0])
    save(fig,"exp_view_efficiency_v3")


def controls(primary, sensor):
    records = [("raw","Upstream"), ("source","Source refiner"), ("independent","Independent gain"),
               ("scene","Scene reference"), ("uniform","Uniform reference"),
               ("consistent","Consistency"), ("nobin","No binning")]
    tables = [summary(run(sensor if mode=="nobin" else primary,mode))[0] for mode,_ in records]
    fig,axes = panels(2,2.56,left=.189, right=.982,bottom=.22,wspace=.14)
    y = np.arange(len(records))
    for j,(ax,metric,name) in enumerate(zip(axes,METRICS[1:],LABELS[1:])):
        title(ax,j,name)
        row_axis(ax,[n for _,n in records],j==0)
        values = np.array([[s.loc[sp,metric] for s in tables] for sp in DS])
        for yy,(start,end) in zip(y,values.T):
            ax.plot([start,end],[yy-.15,yy+.15],color="#68899C",lw=1.25)
        for i,(c,m) in enumerate(SCHEME):
            ax.scatter(values[i], y+(i-.5)*.30, color=c, marker=m, edgecolors="white", linewidths=.6,
                       s=24,zorder=3)
        ax.set_xlim(*[(-.36,7.2),(-1,25.9)][j])
        ax.set_xticks(np.arange(0,8) if not j else np.arange(0,26,5))
    legend(fig, [marker(c,m,s.title()) for s,(c,m) in zip(DS,SCHEME)])
    save(fig,"exp_radiometric_controls_v2")


def quantization(swaps):
    fig,axes = panels(3,2.47,left=.061,right=.992,bottom=.248,wspace=.25,ratios=[1,1,1.18])
    vals = swaps.groupby(["split","mode","pair","seed"]).map5095.mean().groupby(
        level=["split","mode","pair"]).mean().unstack("pair")
    effect = vals.QQ + vals.FF - vals.QF - vals.FQ
    print("Local-ring interaction (AP50:95)",effect.round(5).to_dict())
    for j,(ax,split) in enumerate(zip(axes[:2],DS)):
        title(ax,j,split.title())
        for i,(c,m) in enumerate(SCHEME):
            v = vals.loc[(split,"ideal")]
            v = [v[p+"FQ"[i]] for p in "FQ"]
            ax.plot([0,1],v,marker=m,ms=5,lw=1.35,ls="-" if i==0 else "--",
                    color=c,mec="white",mew=.6)
            for x,y in enumerate(v):
                ax.annotate(f"{y:.3f}",(x,y),xytext=(0,-6 if i==0 else 6),
                            textcoords="offset points",ha="center",va="top" if i==0 else "bottom")
        ax.set_xlim(-.37,1.37)
        ax.set_ylim(18.7,23.45)
        ax.set_yticks(np.arange(19,24))
        ax.set_xticks([0,1],["Float pixels","8-bit pixels"])
        ax.grid(axis="y")
    ax = axes[2]
    title(ax,2,"Interaction contrast")
    for i,(mode,color) in enumerate(zip(["ideal","nobin","pregrid"],[BLUE,TEAL,ORANGE])):
        v = effect.xs(mode,level="mode").reindex(DS).values
        bars=ax.bar(np.arange(2)+(i-1)*.296,v,.269,linewidth=.8,edgecolor=color,
                    color=tint(color,.54),label=["Ideal","No binning","Pre-grid"][i])
        ax.bar_label(bars,fmt="%.3f",padding=2)
    ax.set_xticks([0,1],TITLES[2:])
    ax.set_xlim(-.524,1.524)
    ax.set_ylim(0,1.04)
    ax.grid(axis="y")
    legend(fig, [marker(BLUE,"o","Float ring source","-"),marker(TEAL,"s","8-bit ring source","--")]
           + ax.get_legend_handles_labels()[0])
    save(fig,"exp_quantization_v2")


def residual(base):
    fig, axes = panels(3,2.37,left=.117,right=.983,bottom=.245,wspace=.19)
    modes = [("phys/residual_scores.csv","phys_residual","Physical"),
             ("edge/scores.csv","edge_residual","Boundary")]
    y=np.arange(4)
    for k,(path,mode,label) in enumerate(modes):
        x = summary(run(scores(path),mode)-base)[0].reindex(SPLITS)
        color = [BLUE,ORANGE][k]
        for j,(ax,metric) in enumerate(zip(axes, METRICS)):
            ax.barh(y+(k-.5)*.34, x[metric], height=.29, edgecolor=color,
                           color=tint(color,.48),linewidth=.8,label=label,zorder=2)
    for j,ax in enumerate(axes):
        title(ax,j,"Δ "+LABELS[j])
        row_axis(ax,TITLES,j==0)
        ax.set_xlim(*[(-.26,.78),(-.45,.77),(-.146,.50)][j])
        ax.set_xticks([[-.2,0,.2,.4,.6],[-.4,-.2,0,.2,.4,.6],[-.1,0,.1,.2,.3,.4]][j])
        ax.axvline(0,color=SLATE,lw=.85,zorder=3)
    legend(fig,axes[0].get_legend_handles_labels()[0])
    save(fig,"exp_residual_v2")


def cell(ax,x,y,text,color,strength,width=1,height=1):
    ax.add_patch(Rectangle((x-width/2,y-height/2),width,height,facecolor=tint(color,strength),
                           edgecolor="white",linewidth=1.15))
    ax.text(x,y,text,ha="center",va="center")


def sheet(height):
    """Absolute layout in PDF points at the final two-column width."""
    fig = plt.figure(figsize=(W, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W*72), ylim=(height, 0))
    ax.axis("off")
    def label(x, y, value, head=False, align="center"):
        ax.text(x, y, value, ha=align, va="center", color="black" if head else INK,
                weight="bold" if head else "normal", size=10 if head else 9)
    def rule(x1, x2, y, color=GRID, width=.55):
        ax.plot([x1, x2], [y, y], color=color, lw=width, solid_capstyle="butt")
    return fig, ax, label, rule


def sensor_matrix(frame):
    modes = ["postgrid", "pregrid", "balanced", "nobin"]
    labels = ["Post-grid", "Pre-grid", "Balanced", "No binning"]
    fig, ax, label, rule = sheet(133)
    for j, suffix in enumerate(("", "_ratio")):
        x = 2 + j*249
        label(x+2, 10, ["(a)  Conditional correction", "(b)  Always corrected"][j], True, "left")
        rule(x, x+238, 21, SLATE, .7)
        for k, name in enumerate(TITLES):
            label(x+76+45*k, 32, name)
        rule(x, x+238, 42)
        for i, (mode, name) in enumerate(zip(modes, labels)):
            y = 53+21*i
            if i == 3:
                ax.add_patch(Rectangle((x, y-10.5), 238, 21, fc="#EFF5F6", ec="none", zorder=0))
            label(x+3, y, name, align="left")
            row = summary(run(frame, mode+suffix))[0].loc[SPLITS, "map5095"]
            for k, v in enumerate(row):
                label(x+76+45*k, y, f"{v:.3f}")
        rule(x, x+238, 127, SLATE, .7)
    save(fig, "exp_sensor_matrix_v3")


def mechanism_matrix():
    groups=[
        ("Factor", ["factor","align","mixed","permuted"],
         ["Factor","Align","Mixed","Permuted"]),
        ("Coupling", ["clean5","main_effects","interaction","joint","unpaired"],
         ["Raw + 4 FF","Main effects","Interaction","Joint","Unpaired"]),
        ("Lattice", ["jensen","curvature","variance","scrambled","wrongside"],
         ["Jensen","Curvature","Variance","Scrambled","Wrong side"]),
    ]
    fig, ax, label, rule = sheet(248)
    # Shared horizontal coordinates within a column. The endpoints cover
    # the complete mean +/- one sample SD intervals with no clipping.
    limits = [(53, 58), (36, 42), (16, 24), (18, 26)]
    label(3, 11, "Family", True, "left")
    label(48, 11, "Control", True, "left")
    for k, name in enumerate(TITLES):
        x = 105 + 97*k
        label(x+45, 11, name, True)
        lo, hi = limits[k]
        for t in (0, .5, 1):
            xx = x+2+42*t
            ax.plot([xx,xx], [23,226], color=GRID, lw=.42, zorder=0)
        rule(x+2, x+44, 226, SLATE)
        label(x+2, 237, str(lo))
        label(x+44, 237, str(hi))
    rule(2, 489, 21, SLATE, .7)
    row_y = 30
    for j, (family, modes, labels) in enumerate(groups):
        frame = scores(f"{family.lower()}/all_scores.csv")
        label(3, row_y, family, align="left")
        for mode, name in zip(modes, labels):
            label(48, row_y, name, align="left")
            avg, dev = summary(run(frame, mode))
            for k, sp in enumerate(SPLITS):
                x = 105 + 97*k
                lo, hi = limits[k]
                m, sd = avg.at[sp, "map5095"], dev.at[sp, "map5095"]
                assert lo <= m-sd <= m+sd <= hi, (sp, mode, m, sd)
                centre = x+2+42*(m-lo)/(hi-lo)
                radius = 42*sd/(hi-lo)
                rule(centre-radius, centre+radius, row_y, "#748F9F", 1.05)
                ax.plot(centre, row_y, "o", ms=3.7, mec="white", mew=.38, mfc=BLUE)
                label(x+71, row_y, f"{m:.2f} ± {sd:.2f}")
            row_y += 14
        if j < len(groups)-1:
            rule(2, 489, row_y-5)
            row_y += 4
    save(fig,"exp_mechanism_matrix_v3")


def configurations():
    """Read the exact evaluated grids without importing training dependencies."""
    tree=ast.parse((HERE/"tta_ablate.py").read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t,ast.Name) and t.id=="CONFIGS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("Missing CONFIGS in tta_ablate.py")


def costs(ablation):
    grids=configurations()
    shifts={}
    for mode,(q,z) in grids.items():
        # Count nominal shifts in integer tenths, independently of FP32 rounding.
        counts=Counter(round(10*(a+b)) for a,b in product(q,z))
        n=sum(counts.values())
        assert set(ablation.loc[ablation["mode"]==mode,"views"])=={n}
        shifts[n]=counts
    assert set(shifts)==set(ablation.views)
    fig,axes=panels(3,2.36,left=.067,right=.986,bottom=.233,wspace=.285,ratios=[1.02,1.29,1.04])
    q,z=grids["cz5"]
    ax=axes[0]
    title(ax,0,"Nominal shift")
    ax.set_xlim(-.5,len(q)-.5)
    ax.set_ylim(-.5,len(z)-.5)
    ax.spines[["left","bottom"]].set_visible(False)
    for i,a in enumerate(q):
        for j,b in enumerate(z):
            v=round(10*(a+b))
            cell(ax,i,j,f"{v/10:g}".replace("-","−"),ORANGE if v<0 else BLUE,.075+.46*abs(v)/12)
    ax.set_xticks(range(len(q)), [f"{v:g}".replace("-","−") for v in q])
    ax.set_yticks(range(len(z)), [f"{v:g}".replace("-","−") for v in z])
    ax.tick_params(length=0,pad=4)
    ax.set_xlabel("q")
    ax.set_ylabel("z",rotation=0,va="center",ha="center",labelpad=6)
    ax=axes[1]
    title(ax,1,"Shift multiplicity")
    values=sorted(shifts[25])
    ax.bar(np.array(values)/10,[shifts[25][v] for v in values],width=.147,
           color=[tint(ORANGE if v<0 else BLUE,.64) if v else TEAL for v in values],
           linewidth=.65,edgecolor=[ORANGE if v<0 else BLUE if v else TEAL for v in values])
    ax.set_ylim(0,3.36)
    ax.set_yticks(range(4))
    ax.set_xlim(-1.36,1.36)
    ax.set_xticks([-1.2,-.6,0,.6,1.2],["−1.2","−0.6","0","0.6","1.2"])
    ax.set_xlabel("q + z")
    ax.grid(axis="y")
    ax=axes[2]
    title(ax,2,"Evaluations")
    views=sorted(shifts)
    distinct=np.array([len(shifts[n]) for n in views])
    repeats=np.array(views)-distinct
    print("Shift counts",shifts[25],"Distinct",distinct,"Repeated",repeats)
    x=np.arange(len(views))
    ax.bar(x,distinct,.7,label="Distinct",color=tint(BLUE,.46),edgecolor=BLUE,lw=.75)
    ax.bar(x,repeats,.7,bottom=distinct,label="Repeated",color=tint(TEAL,.53),edgecolor=TEAL,lw=.75)
    for xx,(d,r) in enumerate(zip(distinct,repeats)):
        ax.text(xx,d/2 if d>=4 else d+1.7,str(d),ha="center",va="center")
        if r:
            ax.text(xx,d+r/2 if r>=4 else d+r+1.7,str(r),ha="center",va="center")
    ax.set_xticks(x,[f"{len(q)}×{len(z)}" for q,z in grids.values()])
    ax.set_xlabel("Grid size")
    ax.set_yticks(range(0,26,5))
    ax.set_ylim(0,26)
    ax.grid(axis="y")
    ax.legend(loc="upper left",borderpad=0,borderaxespad=.35,handlelength=1)
    save(fig,"exp_inference_cost_v2")


def main():
    style()
    OUT.mkdir(parents=True,exist_ok=True)
    tta=scores("tta/all_scores.csv")
    ab=scores("tta/ablate.csv")
    base,mean=run(tta,"baseline"),run(tta,"mean")
    for table,mode in [(base,"single"),(mean,"cz5")]:
        pd.testing.assert_frame_equal(table,run(ab,mode),check_exact=True)
    delta=mean-base
    means=ab.groupby(["split","views","seed"]).map5095.mean().groupby(
        level=["split","views"]).mean().unstack("views")
    sensor=scores("sensor/all_scores.csv")
    stability(delta)
    distribution(base,mean)
    view_counts(means)
    tta_scores(delta)
    efficiency(means)
    controls(scores("all_scores.csv"),sensor)
    quantization(scores("swap.csv",DS,("pair",)))
    residual(base)
    sensor_matrix(sensor)
    mechanism_matrix()
    costs(ab)


if __name__=="__main__":
    main()
