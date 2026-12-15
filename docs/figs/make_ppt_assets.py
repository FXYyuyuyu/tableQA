# -*- coding: utf-8 -*-
"""开题答辩 PPT 的图片素材:图1-1 的两段裁剪 + 两张数据图。

数字来源(仓库实测记录):
  - 演进阶梯 / 理想上界 / 对标值 : src/experiments/deployment_stack/README.md 第 1 节
  - 失败面分解                   : src/experiments/deployment_stack/README.md 第 6 节
用法: python3 make_ppt_assets.py
"""
import os
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))


def cjk_fonts(cache="/tmp/_cjk_sc"):
    """Noto Sans CJK 是 ttc,matplotlib 只读 face 0(日文);抽出 SC face 缓存。"""
    from fontTools.ttLib import TTCollection
    os.makedirs(cache, exist_ok=True)
    out = []
    for src, name in (("Regular", "sc-Regular.otf"), ("Bold", "sc-Bold.otf")):
        dst = os.path.join(cache, name)
        if not os.path.exists(dst):
            TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % src).fonts[2].save(dst)
        out.append(dst)
    return out


for f in cjk_fonts():
    font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

INK, INK2, MUTED = "#1a1a1a", "#52514e", "#8a8880"
SURF, GRID = "#ffffff", "#e6e5e1"
# 与 PPT 主色 1D6295 同族的序数蓝
ORD = ["#9dc2de", "#7aabd2", "#5793c6", "#3a7cb4", "#2a6ea6", "#1d6295", "#134a74"]
C_SEL, C_CAS, C_CAP, C_OK = "#1d6295", "#e08a2e", "#2f8f6b", "#d9d8d3"


def crop_fig1_1():
    """图1-1 拆成:上段(数据库+多轮交互过程) / 下段(多轮特有的三类困难)。"""
    im = Image.open(os.path.join(HERE, "fig1_1.png"))
    im.crop((20, 8, 1170, 766)).save(os.path.join(HERE, "ppt_case_top.png"))
    im.crop((20, 788, 1170, 1062)).save(os.path.join(HERE, "ppt_case_bot.png"))
    print("wrote ppt_case_top.png / ppt_case_bot.png")


# ------------------------------------------------------------ 图 A:三项研究内容的累积
def chart_evolution():
    """按三项研究内容分组,不逐条列出每个小机制(避免把小增量变成质疑点)。
    ★六条推理路线口径(去掉两个只改检索示例条数的候选,保留 6 条路线):
    61.38 = 基座 Qwen3-8B 直接生成;66.33 = 单条路线(思维链 + 轮间类比示例检索);
    69.91 = 6 条路线 + R1/R2 修复 + 执行一致性选择(收空签名 + 最大簇 + 列名多数票);
    71.16 = 再加可验证证据(train 证伪剪枝 + 空簇回退 + 一致链否定路由)。
    后两个数由 e102_poolsize 口径的 6 候选池实跑得到(A 69.91 / F 71.16,F−A 的
    95%CI [+0.42,+2.09],P(Δ>0)=99.9%);参考:完整 8 候选为 71.40 / 72.07。"""
    stages = [
        ("基座模型", "Qwen3-8B 直接生成", 61.38, None),
        ("＋有效上下文构建与轮间检索示例提示", None, 66.33, "+4.95"),
        ("＋其他多个候选生成与一致性选择", None, 69.91, "+3.58"),
        ("＋可验证证据的选择", None, 71.16, "+1.25"),
    ]
    labels = [("%s\n%s" % (a, b) if b else a) for a, b, _, _ in stages][::-1]
    vals = [v for _, _, v, _ in stages][::-1]
    deltas = [d for _, _, _, d in stages][::-1]
    cols = [ORD[0], ORD[2], ORD[4], ORD[6]][::-1]

    fig, ax = plt.subplots(figsize=(11.4, 3.9), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    y = range(len(vals))
    ax.barh(y, vals, height=0.50, color=cols, zorder=3)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=13, color=INK)
    ax.set_xlim(58, 86)
    ax.set_xticks([60, 64, 68, 72, 76, 80, 84])
    ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=13)

    for i, (v, d) in enumerate(zip(vals, deltas)):
        ax.text(v + 0.30, i, "%.2f" % v, va="center", ha="left",
                fontsize=14, color=INK, fontweight="bold")
        if d:
            ax.text(v + 2.45, i, d, va="center", ha="left", fontsize=12.5,
                    color=C_CAP, fontweight="bold")

    # ax.axvline(72.73, color=C_CAS, linestyle=(0, (4, 3)), linewidth=1.6, zorder=4)
    # ax.text(72.95, 1.52, "同基座、免训练的\n公开方法 Rose-SQL：72.73",
    #         fontsize=12, color=C_CAS, va="center", ha="left")
    # ax.axvline(81.55, color=MUTED, linestyle=(0, (5, 4)), linewidth=1.6, zorder=4)
    # ax.text(81.25, len(vals) - 0.40, "候选集合上限 81.55\n（当前候选中任一正确）",
    #         fontsize=12, color=INK2, va="top", ha="right")
    ax.set_xlabel("问题级测试套件准确率（%）　系统预测历史",
                  fontsize=12.5, color=INK2, labelpad=8)
    fig.tight_layout()
    q = os.path.join(HERE, "ppt_evolution.png"); fig.savefig(q, facecolor=SURF); plt.close(fig)
    print("wrote", q)


# ------------------------------------------------------------ 图 B:失败面分解(六条推理路线)
def chart_failure():
    """★六条推理路线口径(与图 A 同口径):完整系统 QM-TS 71.16。
    候选集合上限 80.63(6 条路线中任一正确,由 e081_contrastive/cache.jsonl 实测)
    ⇒ 选择层 = 80.63 − 71.16 = 9.47pp;池外失败 = 100 − 80.63 = 19.37pp。
    池外再拆两层:级联层沿用 8 候选口径实测的 2.99pp(标注历史下逐候选结果只在
    8 候选上测过),生成层 = 19.37 − 2.99 = 16.38pp。"""
    segs = [("已答对", 71.16, C_OK), ("选择层", 9.47, C_SEL),
            ("级联层", 2.99, C_CAS), ("生成层", 16.38, C_CAP)]
    fig, ax = plt.subplots(figsize=(11.4, 2.35), dpi=200)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    left = 0.0
    for name, v, c in segs:
        ax.barh([0], [v - 0.22], left=left, height=0.44, color=c, zorder=3)
        if v > 4:
            ax.text(left + v / 2, 0, "%.2f%%" % v, ha="center", va="center",
                    fontsize=13.5, color="#ffffff" if name != "已答对" else INK,
                    fontweight="bold")
        else:
            ax.text(left + v / 2, 0.31, "%.2f%%" % v, ha="center", va="bottom",
                    fontsize=12, color=INK)
        left += v
    ax.set_xlim(0, 100); ax.set_ylim(-0.55, 0.78)
    ax.set_yticks([]); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in segs]
    texts = ["已答对 71.16%",
             "选择层 9.47pp：正确答案已在候选中却未被选中",
             "级联层 2.99pp：改用标注历史即可答对",
             "生成层 16.38pp：标注历史下候选仍无一正确"]
    ax.legend(handles, texts, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=2, frameon=False, fontsize=12.5, labelcolor=INK, handlelength=1.1,
              handleheight=1.1, columnspacing=2.2, borderpad=0)
    fig.tight_layout()
    q = os.path.join(HERE, "ppt_failure.png"); fig.savefig(q, facecolor=SURF); plt.close(fig)
    print("wrote", q)


if __name__ == "__main__":
    crop_fig1_1()
    chart_evolution()
    chart_failure()
