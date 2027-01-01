"""Render the Chinese statistics and detector panels from their original data.

Examples from the project root:
    python -B code/pilot/phase19/journal_zh.py
    python -B code/pilot/phase19/journal_zh.py stats
    python -B code/pilot/phase19/journal_zh.py detector

Translations apply only inside the drawing context. The source modules and
the English assets remain unmodified. The refiner and detector use separate
data sources and retain their respective scoring protocols.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.font_manager import findfont
from matplotlib.text import Text


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "papers" / "figures_journal" / "zh"
LATIN, HEAD, BODY = "Times New Roman", "SimHei", "SimSun"
LABELS = {
    # These are proposal protocols. External and Rescaled share the same TIFFs.
    "New": "新增集", "Blind": "盲测集", "External": "原候选", "Rescaled": "重缩放",
    "Seed": "种子", "Centre": "中心视图", "25-view mean": "25 视图均值",
    "Views per proposal": "每个候选框的视图数",
    "AP50:95 gain": "AP50:95 增量", "Gain per additional evaluation": "每增加一次推理的平均增量",
    "Upstream": "原始检测框", "Source refiner": "源域精修器", "Independent gain": "独立增益",
    "Scene reference": "场景参考", "Uniform reference": "参考等权平均",
    "Consistency": "一致性训练", "No binning": "不取整",
    "Float pixels": "浮点像素", "8-bit pixels": "8 位像素",
    "Interaction contrast": "交互效应", "Ideal": "理想输入",
    "Float ring source": "浮点环带源", "8-bit ring source": "8 位环带源",
    "Physical": "物理残差", "Boundary": "边界残差",
    "Post-grid": "插值后取整", "Pre-grid": "插值前取整", "Balanced": "对称取整",
    "Conditional correction": "条件校正", "Always corrected": "全量校正",
    "Family": "类别", "Control": "对照设置", "Factor": "因子", "Align": "对齐",
    "Mixed": "混合", "Permuted": "置换", "Coupling": "耦合",
    "Raw + 4 FF": "原始 + 4 FF", "Main effects": "主效应", "Interaction": "交互项",
    "Joint": "联合训练", "Unpaired": "非配对", "Lattice": "格点",
    "Jensen": "Jensen 差", "Curvature": "曲率", "Variance": "方差",
    "Scrambled": "打乱顺序", "Wrong side": "边界错配", "Nominal shift": "名义偏移量",
    "Shift multiplicity": "偏移量出现次数", "Evaluations": "推理次数",
    "Distinct": "不同偏移", "Repeated": "重复偏移", "Grid size": "网格大小",
    # SSDD detector, independent of the DSSDD refiner.
    "Training loss": "训练损失", "Validation (%)": "验证集指标 (%)",
    "Validation AP (%)": "验证集 AP (%)", "Box": "框回归", "Cls": "分类",
    "Epoch": "训练轮次", "Precision": "精确率", "Recall": "召回率",
    "Server scores (%)": "服务器评测结果 (%)",
    "Precision at IoU 0.50 (%)": "IoU 为 0.50 时的精确率 (%)",
    "Recall (%)": "召回率 (%)", "Score curves (%)": "置信度与检测指标 (%)",
    "GT": "个标注", "pred.": "个预测",
    "Confidence": "置信度", "Annotation": "标注框", "Prediction": "预测框",
}


def tr(value):
    if not isinstance(value, str):
        return value
    found = re.fullmatch(r"(\([a-z]\)\s+)?(.*)", value, re.DOTALL)
    prefix, name = found.groups()
    return (prefix or "") + LABELS.get(name, name)


def chinese_style():
    mpl.rcParams.update({"font.family": [LATIN, BODY], "pdf.fonttype": 42,
                         "ps.fonttype": 42, "text.parse_math": False})


def render(sources):
    for family in (LATIN, HEAD, BODY):
        findfont(family, fallback_to_default=False)
    OUT.mkdir(parents=True, exist_ok=True)
    original_label, original_draw, original_save = Text.set_text, Figure.draw, Figure.savefig
    saved = {}

    def label(text, value):
        return original_label(text, tr(value))

    def draw(fig, *args, **kwargs):
        for text in fig.findobj(Text):
            if not text.get_visible():
                continue
            title = text.get_fontsize() >= 10
            family = [LATIN, HEAD if title else BODY]
            if text.get_fontfamily() != family:
                text.set_fontfamily(family)
        return original_draw(fig, *args, **kwargs)

    def save(fig, fname, *args, **kwargs):
        path = OUT / Path(fname).name
        if path.suffix not in {".pdf", ".png"} or abs(fig.get_figwidth() - 6.82) > 1e-6:
            raise ValueError(f"Unexpected export {path}, {fig.get_figwidth()} in")
        # Axes hidden by imshow case panels may still own unused tick text.
        hidden = {t for ax in fig.axes if not ax.axison
                  for axis in (ax.xaxis, ax.yaxis) for t in axis.findobj(Text)}
        labels = [x for x in fig.findobj(Text) if x not in hidden and
                  x.get_visible() and x.get_text().strip()]
        if path.stem.startswith("exp_detector") and path.suffix == ".pdf":
            renderer = fig.canvas.get_renderer()
            bounds = []
            for text in labels:
                rect = text.get_window_extent(renderer)
                if not all(fig.bbox.contains(*point) for point in rect.get_points()):
                    raise ValueError(f"{path.stem} clipped {text.get_text()!r}, {rect}")
                for name, box in bounds:
                    if rect.overlaps(box):
                        raise ValueError(f"{path.stem} overlap {name!r} and {text.get_text()!r}")
                bounds.append((text.get_text(), rect))
        assert all(t.get_fontsize() in (9, 10) for t in labels), path
        assert any(re.search(r"[\u4e00-\u9fff]", t.get_text()) for t in labels), path
        kwargs.update(dpi=400, bbox_inches=None)
        result = original_save(fig, path, *args, **kwargs)
        saved.setdefault(path.stem, set()).add(path.suffix)
        return result

    with patch.object(Text, "set_text", label), patch.object(Figure, "draw", draw), \
            patch.object(Figure, "savefig", save):
        if "stats" in sources:
            import journal_stats
            style = journal_stats.style
            original_stats_save = journal_stats.save

            def setup():
                style()
                chinese_style()

            def stats_save(fig, stem):
                if stem == "exp_pair_distribution_v3":
                    # AutoLocator may create invisible ticks outside the axes.
                    # Retain the exact visible tick locations before text checks.
                    for ax in fig.axes:
                        low, high = sorted(ax.get_ylim())
                        ax.set_yticks([y for y in ax.get_yticks() if low <= y <= high])
                original_stats_save(fig, stem)

            with mpl.rc_context(), patch.object(journal_stats, "style", setup), \
                    patch.object(journal_stats, "save", stats_save), \
                    patch.object(journal_stats, "OUT", OUT):
                journal_stats.main()
        if "detector" in sources:
            import journal_detector
            with mpl.rc_context():
                journal_detector.style()
                chinese_style()
                journal_detector.plot_all(out=OUT, tr=tr)
    assert saved and all(suffixes == {".pdf", ".png"} for suffixes in saved.values())
    print(f"Verified {len(saved)} paired exports in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", metavar="stats|detector")
    sources = set(parser.parse_args().sources or ["stats", "detector"])
    if sources - {"stats", "detector"}:
        parser.error("Select stats, detector, or both.")
    render(sources)
