# -*- coding: utf-8 -*-
"""候选池规模与互补性的三张图(论文用)。

数据来源(全部实测,SParC dev 全量 1203 轮 / 422 段对话,单一 Qwen3-8B,免训练,pred-history):
  - e081_contrastive/pool_size.json   部署 8 候选池的全部 255 个子集穷举
  - e081_contrastive/pool_size2.json  扩展到 21 候选池:随机/强度贪心/最优贪心三条曲线 + 第9候选13次实测
  - e081_contrastive/pool_loo.json    留一测试
选择规则与部署一致(收空签名 + 最大簇 + 簇内列名多数票 + 形式规则);
指标为逐候选缓存的官方 test-suite 正确性。
配色沿用 make_charts.py(dataviz 参考调色板)。
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
E081 = os.path.join(ROOT, "src", "experiments", "e081_contrastive")


def cjk_fonts(cache="/tmp/_cjk_sc"):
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

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8880", "#e6e5e1"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
NEG = "#e34948"

SHORT8 = ['检索 k6', '检索 k4', '检索 k8', '检索 k6-向量',
          '无think-结构化', '无think-多重性', '检索 k2-同构', '仅问句历史']


def _clean(ax, spines=("top", "right")):
    for s in spines:
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_color(GRID); s.set_linewidth(1)
    ax.tick_params(colors=INK2, length=0, labelsize=11)
    ax.set_axisbelow(True)


ROWS = json.load(open(os.path.join(E081, "pool_size.json")))
D2 = json.load(open(os.path.join(E081, "pool_size2.json")))
LOO = json.load(open(os.path.join(E081, "pool_loo.json")))
CUR, DEPLOY_QM = D2["curves"], D2["deploy_qm"]
SOLO8 = {i: [r for r in ROWS if r["k"] == 1 and r["idxs"] == [i]][0]["qm"] for i in range(8)}
ORDER8 = sorted(range(8), key=lambda i: -SOLO8[i])


# ------------------------------------------------ 图 A:池子在长,收成不长
def fig_a():
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    k = np.arange(1, 22)
    orc = np.array(CUR["oracle_random"])
    m = np.array(CUR["random_mean"]); s = np.array(CUR["random_std"])

    ax.plot(k, orc, "-o", color=C3, lw=2.2, ms=4, label="池中含正确答案的比例(oracle)")
    ax.fill_between(k, m - s, m + s, color=C1, alpha=.13, lw=0)
    ax.plot(k, m, "-o", color=C1, lw=2.2, ms=4, label="实际得分 QM-TS(随机子集均值 ±1σ)")
    ax.plot(k, CUR["strength"], "--s", color=C2, lw=1.9, ms=4,
            label="实际得分:总是加当前最强的候选")

    ax.fill_between(k, m, orc, color=MUTED, alpha=.10, lw=0)
    ax.annotate("", xy=(19, orc[18]), xytext=(19, m[18]),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2))
    ax.text(18.5, (orc[18] + m[18]) / 2, f"选不出来\n{orc[18]-m[18]:.1f}pp",
            fontsize=10, color=INK2, ha="right", va="center", weight="bold")

    ax.plot([8], [DEPLOY_QM], "*", color=NEG, ms=19, zorder=6)
    ax.annotate(f"部署池 8 候选 {DEPLOY_QM:.2f}", xy=(8, DEPLOY_QM),
                xytext=(8.6, DEPLOY_QM - 4.2), fontsize=10.5, color=NEG, weight="bold",
                arrowprops=dict(arrowstyle="->", color=NEG, lw=1.2))

    ax.set_xlabel("候选数量 k", color=INK2, fontsize=12)
    ax.set_ylabel("准确率 (%)", color=INK2, fontsize=12)
    ax.set_xticks(range(1, 22, 2))
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.legend(frameon=False, fontsize=9.8, loc="lower right", labelcolor=INK2)
    ax.set_title("候选越多,正确答案越可能在池中 —— 但取不出来",
                 color=INK, fontsize=13.5, pad=11, loc="left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_pool_a.png"), facecolor="white")
    print("  fig_pool_a.png")


# ------------------------------------------------ 图 B:第 9 个候选,13 次全测
def fig_b():
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    n = D2["ninth"]                                   # (name, solo, qm, dq, oracle)
    solo = np.array([x[1] for x in n])
    dq = np.array([x[3] for x in n])
    dorc = np.array([x[4] - LOO["full_oracle"] for x in n])

    sc = ax.scatter(dorc, dq, s=150, c=solo, cmap="viridis", alpha=.92,
                    edgecolor="white", lw=1.3, zorder=4)
    cb = fig.colorbar(sc, ax=ax, pad=.02)
    cb.set_label("该候选单独的 QM-TS (%)", color=INK2, fontsize=10.5)
    cb.ax.tick_params(colors=INK2, labelsize=9.5, length=0)
    cb.outline.set_visible(False)

    ax.axhline(0, color=NEG, lw=1.6, zorder=2)
    ax.text(1.37, .025, "加入后没有变差的分界线", fontsize=9.8, color=NEG,
            va="bottom", ha="right")

    ax.text(.02, .90, "实际得分:13 / 13 全部持平或下降,0 个为正",
            transform=ax.transAxes, fontsize=10.5, color=NEG, ha="left",
            va="top", weight="bold")
    ax.text(.98, .06, "但 oracle 全部上升(最多 +1.25pp)\n—— 正确答案进得来,只是选不出来",
            transform=ax.transAxes, fontsize=10, color=C3, ha="right",
            va="bottom", weight="bold")

    ax.set_xlabel("加入第 9 个候选后 oracle 的变化 (pp)", color=INK2, fontsize=12)
    ax.set_ylabel("加入第 9 个候选后 QM-TS 的变化 (pp)", color=INK2, fontsize=12)
    ax.set_xlim(-.08, 1.4); ax.set_ylim(-.88, .22)
    ax.grid(color=GRID, lw=.9)
    ax.set_title("在当前 8 候选之上,13 个候选逐一试过:没有一个能提升",
                 color=INK, fontsize=13.5, pad=11, loc="left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_pool_b.png"), facecolor="white")
    print("  fig_pool_b.png")


# ------------------------------------------------ 图 C:组成 > 数量;8 个成员全部承重
def fig_c():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=200,
                                  gridspec_kw=dict(width_ratios=[1.18, 1]))

    data = [[r["qm"] for r in ROWS if r["k"] == kk] for kk in range(1, 9)]
    bp = ax.boxplot(data, positions=range(1, 9), widths=.56, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.6), whiskerprops=dict(color=MUTED),
                    capprops=dict(color=MUTED),
                    flierprops=dict(marker=".", ms=4, mfc=MUTED, mec="none"))
    for b in bp["boxes"]:
        b.set(facecolor=C1, alpha=.20, edgecolor=C1, lw=1.2)
    strength = [[r for r in ROWS if r["k"] == kk and sorted(r["idxs"]) == sorted(ORDER8[:kk])][0]["qm"]
                for kk in range(1, 9)]
    ax.plot(range(1, 9), strength, "--s", color=C2, lw=2, ms=5,
            label="取最强的 k 个候选", zorder=4)

    b4 = max([r for r in ROWS if r["k"] == 4], key=lambda r: r["qm"])
    w4 = min([r for r in ROWS if r["k"] == 4], key=lambda r: r["qm"])
    ax.plot([4], [b4["qm"]], "o", color=C3, ms=9, zorder=5)
    ax.annotate("", xy=(4, b4["qm"]), xytext=(4, w4["qm"]),
                arrowprops=dict(arrowstyle="<->", color=C3, lw=1.4))
    ax.text(4.22, (b4["qm"] + w4["qm"]) / 2, f"同为 4 个候选\n相差 {b4['qm']-w4['qm']:.1f}pp",
            fontsize=10, color=C3, ha="left", va="center", weight="bold")
    ax.text(5.0, 65.6, f"最优 4 候选组合 {b4['qm']:.2f}\n>  最强 6 候选 {strength[5]:.2f}",
            fontsize=10, color=C3, weight="bold", ha="left")
    ax.plot([8], [DEPLOY_QM], "*", color=NEG, ms=17, zorder=6, label="部署池")
    ax.set_xlabel("候选数量 k(部署池的全部 255 个子集)", color=INK2, fontsize=11.5)
    ax.set_ylabel("QM-TS (%)", color=INK2, fontsize=11.5)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.legend(frameon=False, fontsize=10, loc="lower right", labelcolor=INK2)
    ax.set_title("决定性能的是组成,不是数量", color=INK, fontsize=13, pad=10, loc="left")
    _clean(ax)

    d = LOO["delta"]
    o = sorted(range(8), key=lambda i: d[i])
    y = np.arange(8)
    cols = [C2 if "无think" in SHORT8[i] else (C3 if "仅问句" in SHORT8[i] else C1) for i in o]
    ax2.barh(y, [d[i] for i in o], color=cols, alpha=.88, height=.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{SHORT8[i]}  ({SOLO8[i]:.1f})" for i in o], fontsize=10, color=INK2)
    for j, i in enumerate(o):
        ax2.text(d[i] - .045, j, f"{d[i]:+.2f}", va="center", ha="right",
                 fontsize=9.8, color=INK2, weight="bold")
    ax2.axvline(0, color=INK, lw=1)
    ax2.set_xlabel("移除该候选后 QM-TS 的变化 (pp)", color=INK2, fontsize=11.5)
    ax2.set_xlim(min(d) * 1.42, 0.10)
    ax2.grid(axis="x", color=GRID, lw=.9)
    ax2.set_title("留一:8 个成员全部承重,最弱的两个损失最大",
                  color=INK, fontsize=12.5, pad=10, loc="left")
    ax2.text(1.0, -.155, "括号内为该候选单独的 QM-TS", transform=ax2.transAxes,
             fontsize=9.2, color=MUTED, ha="right", va="top")
    _clean(ax2)

    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_pool_c.png"), facecolor="white")
    print("  fig_pool_c.png")


# ------------------------------------------------ 图 D:采样噪声 vs 推理配置
def fig_d():
    A = json.load(open(os.path.join(ROOT, "src", "experiments", "e102_poolsize",
                                    "sampling_vs_config.json")))
    lab = ["同一提示\n温度采样 0.8\n(6 个)", "同为 think+检索\n只改检索超参\n(4 个)",
           "跨推理模式\n2 检索 + 2 无think\n(4 个)", "完整部署池\n8 种推理配置\n(8 个)"]
    order = [0, 2, 3, 1]                      # json 顺序:A, B, B', B" → 重排为递进
    bias = [A[i]["repeat_bias_pct"] for i in order]
    head = [A[i]["oracle"] - A[i]["main"] for i in order]
    same = [A[i]["all_same_pct"] for i in order]

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=200)
    x = np.arange(4)
    cols = [MUTED, C2, C3, C1]
    b = ax.bar(x, bias, width=.56, color=cols, alpha=.88)
    b[0].set_hatch("///"); b[0].set_edgecolor("white"); b[0].set_linewidth(0)
    for i, v in enumerate(bias):
        ax.text(i, v + 1.1, f"{v:.1f}%", ha="center", fontsize=12, color=INK, weight="bold")
    for i, v in enumerate(same):
        ax.text(i, 4.5, f"全部候选同答案\n{v:.1f}%", ha="center", fontsize=8.8, color="white")

    ax.set_ylabel("主候选答错时,其余候选也全错的比例", color=INK2, fontsize=11.5)
    ax.set_ylim(0, 92)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=10, color=INK2)
    ax.grid(axis="y", color=GRID, lw=.9)
    _clean(ax)

    ax2 = ax.twinx()
    ax2.plot(x, head, "-o", color=NEG, lw=2.4, ms=9, zorder=5)
    for i, v in enumerate(head):
        ax2.annotate(f"+{v:.2f}pp", (i, v), textcoords="offset points", xytext=(0, 12),
                     ha="center", fontsize=10.5, color=NEG, weight="bold")
    ax2.set_ylabel("oracle − 最强单候选(可用头寸)", color=NEG, fontsize=11.5)
    ax2.set_ylim(6, 19)
    ax2.tick_params(colors=NEG, length=0, labelsize=10.5)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    ax.set_title("重复采样只是在同一种误读上抖动 —— 有效多样性来自改变推理配置",
                 color=INK, fontsize=13.5, pad=12, loc="left")
    ax.text(0, -.255, "斜纹柱为 e021 预检(147 轮 / 旧配置,主候选 58.50),"
                      "其余三柱同为部署池全量 1203 轮;后三者主候选强度相同(66.6)",
            transform=ax.transAxes, fontsize=8.8, color=MUTED, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_pool_d.png"), facecolor="white")
    print("  fig_pool_d.png")


# ------------------------------------------------ 图 E:重复采样 vs 多条推理路线(同为 6 个)
def fig_resample():
    """单图,面向非本领域读者:不出现任何实验编号与自造术语。
    两臂各 6 个、同一批 147 个提问;数据 e102_poolsize/form_diversity.py。"""
    D = json.load(open(os.path.join(ROOT, "src", "experiments", "e102_poolsize",
                                    "form_dist.json")))
    A, B, n = D["arm_a"], D["arm_b"], D["n_turns"]
    lab = ["1 种", "2 种", "3 种", "4 种及以上"]
    # 4/5/6 种合并为一档
    pA = A["pct"][:3] + [sum(A["pct"][3:])]
    pB = B["pct"][:3] + [sum(B["pct"][3:])]

    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=200)
    x = np.arange(4); w = .34
    ax.bar(x - w / 2, pA, width=w, color=C2, edgecolor="white", lw=1.1,
           label=f"同一推理随机采样 6 次　　平均 {A['mean']:.2f} 种不同候选")
    ax.bar(x + w / 2, pB, width=w, color=C1, edgecolor="white", lw=1.1,
           label=f"6 条不同推理路径　　　　平均 {B['mean']:.2f} 种不同候选")
    for i in range(4):
        for dx, p, c in ((-w / 2, pA, C2), (w / 2, pB, C1)):
            ax.text(i + dx, p[i] + 1.2, f"{p[i]:.1f}", ha="center", fontsize=11,
                    color=c, weight="bold")

    # 两臂"只给出一种写法"的落差
    ax.annotate("", xy=(-w / 2 + .13, A["pct"][0] + 3.2), xytext=(w / 2 - .13, B["pct"][0] + 3.2),
                arrowprops=dict(arrowstyle="<|-|>,head_width=.22", color=INK2, lw=1.2,
                                connectionstyle="arc3,rad=-.30"))
    # ax.text(0.52, 46,
    #         "重复采样有 %.0f%% 的提问\n六次写法完全相同，\n换成六条推理路线只剩 %.0f%%"
    #         % (A["pct"][0], B["pct"][0]),
    #         ha="left", va="center", fontsize=11, color=INK, linespacing=1.7)
    # "4 种及以上"已并成一根柱子,原来的文字标注不再需要

    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=12, color=INK2)
    ax.set_ylabel("占全部提问的比例 (%)", color=INK2, fontsize=12)
    ax.set_xlabel("同一个提问下,6 个候选给出的不同查询写法种数", color=INK2, fontsize=12.5)
    ax.set_ylim(0, 72)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.legend(loc="upper right", frameon=False, fontsize=11.5, labelcolor=INK,
              handlelength=1.0, handleheight=1.0, borderpad=0, bbox_to_anchor=(1.0, 1.02))
    _clean(ax)
    ax.text(0, -.20,
            f"共 {n} 个提问,两组均为 6 个候选、同一批提问。左组为同一提示、温度 0.8 重复生成 6 次;\n"
            "右组为六条不同推理路线各生成 1 次。两条查询算作同一种写法,当且仅当归一化大小写、\n"
            "空白与引号风格后完全一致。在主候选答错、最需要备选假设的提问上,两组分别为 "
            f"{A['mean_main_wrong']:.2f} 种与 {B['mean_main_wrong']:.2f} 种。",
            transform=ax.transAxes, fontsize=9.2, color=MUTED, ha="left", va="top",
            linespacing=1.6)
    fig.subplots_adjust(bottom=.30)
    fig.savefig(os.path.join(HERE, "fig_resample.png"), facecolor="white",
                bbox_inches="tight", pad_inches=.25)
    print("  fig_resample.png")


if __name__ == "__main__":
    print("生成候选池图表:")
    fig_a(); fig_b(); fig_c(); fig_d(); fig_resample()
