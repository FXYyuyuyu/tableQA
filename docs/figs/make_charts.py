# -*- coding: utf-8 -*-
"""开题答辩 PPT 的三张数据图。所有数字均取自仓库实测记录:
  - 演进阶梯 / oracle 上界 : src/experiments/SUMMARY_2026-08.md, deployment_stack/README.md
  - 失败面分解             : deployment_stack/README.md 第 5 节
  - 去思维链按轮深         : e080_stack_nothink/README.md
配色取自 dataviz 参考调色板(已过 validate_palette.js:分类 all-pairs / 序数 / 发散 均 PASS)。
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))


def cjk_fonts(cache="/tmp/_cjk_sc"):
    """Noto Sans CJK 是 ttc,matplotlib 只读 face 0(日文);按需抽出 SC face 缓存到 /tmp。"""
    import tempfile
    from fontTools.ttLib import TTCollection
    d = cache if os.path.isdir(cache) else os.makedirs(cache) or cache
    out = []
    for src, name in (("Regular", "sc-Regular.otf"), ("Bold", "sc-Bold.otf")):
        dst = os.path.join(d, name)
        if not os.path.exists(dst):
            TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % src).fonts[2].save(dst)
        out.append(dst)
    return out


for f in cjk_fonts():
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

INK = "#0b0b0b"        # text-primary
INK2 = "#52514e"       # text-secondary
MUTED = "#8a8880"      # text-muted
SURF = "#ffffff"
GRID = "#e6e5e1"

# 序数蓝(light,起点不浅于 step 250)
ORD = ["#86b6ef", "#5598e7", "#3987e5", "#2a78d6", "#1c5cab", "#0d366b"]
# 分类槽 1/2/3
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
# 发散对
POS, NEG = "#2a78d6", "#e34948"


def _clean(ax, spines=("top", "right")):
    for s in spines:
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_color(GRID)
        s.set_linewidth(1)
    ax.tick_params(colors=INK2, length=0, labelsize=13)


# ------------------------------------------------------------ 图 A:演进阶梯
def chart_evolution():
    stages = [
        ("单候选基线 e017（think，无检索）", 65.09),
        ("6 配置执行共识", 67.00),
        ("＋级联免疫候选（仅历史问句）", 68.00),
        ("＋检索变体 / 换主候选 / 单模型收敛", 70.16),
        ("＋簇内代表：列名多数票", 71.07),
        ("＋收空结果签名（当前部署）", 71.40),
    ]
    labels = [s[0] for s in stages][::-1]
    vals = [s[1] for s in stages][::-1]
    cols = ORD[::-1]

    fig, ax = plt.subplots(figsize=(11.2, 4.5), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    y = range(len(vals))
    ax.barh(y, vals, height=0.52, color=cols, zorder=3)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=13, color=INK)
    ax.set_xlim(60, 86)
    ax.set_xticks([62, 66, 70, 74, 78, 82])
    ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    _clean(ax, ("top", "right", "left"))

    for i, v in enumerate(vals):
        ax.text(v + 0.28, i, "%.2f" % v, va="center", ha="left",
                fontsize=13.5, color=INK, fontweight="bold")

    ax.axvline(81.55, color=MUTED, linestyle=(0, (5, 4)), linewidth=1.6, zorder=4)
    ax.text(81.2, len(vals) - 0.30, "理想选择上界 81.55\n（8 候选任一正确）",
            fontsize=12, color=INK2, va="top", ha="right")
    ax.set_xlabel("QM-TS（%）　SParC dev 全量 1203 轮 · 官方 test-suite · 因果口径",
                  fontsize=12, color=INK2, labelpad=8)
    fig.tight_layout()
    p = os.path.join(HERE, "chart_evolution.png"); fig.savefig(p, facecolor=SURF); plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------ 图 B:失败面分解
def chart_failure():
    segs = [("已答对", 70.5, "#c9c8c1"), ("选择层", 11.1, C1),
            ("级联层", 3.0, C2), ("能力层", 15.5, C3)]
    fig, ax = plt.subplots(figsize=(11.2, 2.5), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    left = 0.0
    for name, v, c in segs:
        ax.barh([0], [v - 0.22], left=left, height=0.42, color=c, zorder=3)  # 2px 表面间隙
        if v > 4:
            ax.text(left + v / 2, 0, "%.1f%%" % v, ha="center", va="center",
                    fontsize=13, color="#ffffff" if name != "已答对" else INK,
                    fontweight="bold")
        else:
            ax.text(left + v / 2, 0.30, "%.1f%%" % v, ha="center", va="bottom",
                    fontsize=12, color=INK)
        left += v
    ax.set_xlim(0, 100); ax.set_ylim(-0.55, 0.75)
    ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in segs]
    texts = ["已答对 70.5%", "选择层 11.1pp：正解在池中未被选中",
             "级联层 3.0pp：换标注历史即可答对", "能力层 15.5pp：标注历史下 8 候选仍全错"]
    ax.legend(handles, texts, loc="upper center", bbox_to_anchor=(0.5, -0.05),
              ncol=2, frameon=False, fontsize=12.5, labelcolor=INK, handlelength=1.1,
              handleheight=1.1, columnspacing=2.4, borderpad=0)
    fig.tight_layout()
    p = os.path.join(HERE, "chart_failure.png"); fig.savefig(p, facecolor=SURF); plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------ 图 C:去思维链×轮深
def chart_depth():
    xs = ["第 0 轮\n（无历史）", "第 1 轮", "第 2 轮", "第 3 轮及以后"]
    vs = [-0.5, 1.2, 2.2, 6.7]
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    cols = [NEG if v < 0 else POS for v in vs]
    ax.bar(range(len(vs)), vs, width=0.5, color=cols, zorder=3)
    ax.axhline(0, color=INK2, linewidth=1.2, zorder=4)
    ax.set_xticks(range(len(vs))); ax.set_xticklabels(xs, fontsize=12.5, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(-2, 8)
    _clean(ax, ("top", "right", "bottom"))
    for i, v in enumerate(vs):
        ax.text(i, v + (0.35 if v > 0 else -0.75), "%+.1f" % v, ha="center",
                fontsize=13.5, color=INK, fontweight="bold")
    ax.set_ylabel("Δ QM-TS（百分点）", fontsize=12.5, color=INK2)
    ax.set_title("历史去思维链：增益随对话轮深单调增大",
                 fontsize=14, color=INK, pad=12, loc="left", fontweight="bold")
    fig.tight_layout()
    p = os.path.join(HERE, "chart_depth.png"); fig.savefig(p, facecolor=SURF); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    chart_evolution()
    chart_failure()
    chart_depth()
