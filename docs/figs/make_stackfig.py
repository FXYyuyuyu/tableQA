# -*- coding: utf-8 -*-
"""答辩用:当前部署栈架构图 + 轮间类比检索机制图。
内容与 src/experiments/deployment_stack/README.md 第 2、3 节逐条对应。
"""
import subprocess, os

HERE = os.path.dirname(os.path.abspath(__file__))
CJK = "Noto Sans CJK SC"
MONO = "Noto Sans Mono CJK SC"


def render(name, src, dpi=170):
    dot = os.path.join(HERE, name + ".dot")
    png = os.path.join(HERE, name + ".png")
    open(dot, "w").write(src)
    subprocess.run(["dot", "-Tpng", "-Gdpi=%d" % dpi, dot, "-o", png], check=True)
    print("wrote", png)


STACK = """digraph stack {
  rankdir=LR; bgcolor="white"; compound=true;
  graph [fontname="@CJK@", nodesep=0.22, ranksep=0.55];
  node  [fontname="@CJK@", fontsize=12, shape=box, style="rounded,filled",
         fillcolor="#dbe5f1", color="#2a78d6", penwidth=1.3, margin="0.14,0.09"];
  edge  [fontname="@CJK@", fontsize=10, color="#52514e"];

  inp [label="第 t 轮问句\\n+ 预测历史\\n（模型自身上一轮输出）",
       fillcolor="#fce4d6", color="#eb6834"];

  subgraph cluster_gen {
    label="① 多视角候选生成（单一 Qwen3-8B · 免训练 · 贪心解码）";
    fontname="@CJK@"; fontsize=11; color="#2a78d6"; style="rounded"; bgcolor="#f5f9fe";
    g1 [label="轮间类比检索 k=4/6/8/bge\\ne054 / e055 / e056 / e057"];
    g2 [label="Role-State 同构过滤 k=2\\ne020"];
    g3 [label="no-think 结构化 / 多重性约定\\ne005 / e007"];
    g4 [label="仅历史问句（级联免疫）\\nNL", fillcolor="#fff2cc", color="#eda100"];
    {rank=same; g1; g2; g3; g4;}
  }

  subgraph cluster_fix {
    label="② 确定性约束修复";
    fontname="@CJK@"; fontsize=11; color="#1baf7a"; style="rounded"; bgcolor="#f2fbf7";
    r1 [label="R1 连接路径\\n外键 + 训练集连接支持集", fillcolor="#e2efda", color="#1baf7a"];
    r2 [label="R2 取值域\\n列真实取值对齐字面量", fillcolor="#e2efda", color="#1baf7a"];
    {rank=same; r1; r2;}
  }

  subgraph cluster_sel {
    label="③ 执行一致性选择（确定性 · 无需标注）";
    fontname="@CJK@"; fontsize=11; color="#4a3aa7"; style="rounded"; bgcolor="#f6f5fc";
    s1 [label="真实库执行 → 结果签名\\n非空:（排序行集, 列数）\\n空　:（(), 结果列名）",
        fillcolor="#e4e0f5", color="#4a3aa7"];
    s2 [label="取规模最大的簇", fillcolor="#e4e0f5", color="#4a3aa7"];
    s3 [label="簇内代表\\n列名多数票 → 形式规则 → 优先序",
        fillcolor="#e4e0f5", color="#4a3aa7"];
    s1 -> s2 -> s3;
  }

  out [label="本轮答案 + 选中 SQL\\nQM-TS 71.40", fillcolor="#fce4d6", color="#eb6834"];

  inp -> g1 [lhead=cluster_gen, label="8 条独立因果链"];
  g4 -> r1 [ltail=cluster_gen, lhead=cluster_fix, label="8 候选"];
  r2 -> s1 [ltail=cluster_fix];
  s3 -> out;
  out -> inp [label="写回各链自身历史（非教师强制）", style=dashed, color="#eb6834",
              fontcolor="#eb6834", constraint=false];
}
""".replace("@CJK@", CJK)


RETR = """digraph retr {
  rankdir=TB; bgcolor="white";
  graph [fontname="@CJK@", nodesep=0.3, ranksep=0.35];
  node  [fontname="@CJK@", fontsize=12, shape=box, style="rounded,filled",
         fillcolor="#dbe5f1", color="#2a78d6", margin="0.14,0.08"];
  edge  [fontname="@CJK@", fontsize=10, color="#52514e"];

  unit [shape=plaintext, style="", label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" BGCOLOR="#fce4d6">
    <TR><TD COLSPAN="2"><B>检索单元 = 轮间转移</B></TD></TR>
    <TR><TD ALIGN="LEFT">当前轮</TD><TD ALIGN="LEFT">&#10216; q<SUB>t-1</SUB>, s<SUB>t-1</SUB>, q<SUB>t</SUB> &#10217;</TD></TR>
    <TR><TD ALIGN="LEFT">示例库</TD><TD ALIGN="LEFT">&#10216; q<SUB>i-1</SUB>, s<SUB>i-1</SUB>, q<SUB>i</SUB>, s<SUB>i</SUB> &#10217; &#215; 5995（训练集）</TD></TR>
   </TABLE>>];

  ret  [label="词面相似检索 top-k（k=4/6/8）\\n示例以「问题—查询」原样渲染，不附加结构标注"];
  gen  [label="注入提示 → think 生成候选", fillcolor="#fff2cc", color="#eda100"];

  unit -> ret -> gen;

  ev [shape=plaintext, style="", label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" BGCOLOR="#fdf3f3">
    <TR><TD COLSPAN="2"><B>机制验证：12 项“结构导向”改动全部无增益或为负（Δ QM-TS）</B></TD></TR>
    <TR><TD ALIGN="LEFT">骨架模板化（剥离表名列名，只留结构）</TD><TD ALIGN="RIGHT"><FONT COLOR="#c00000"><B>&#8722;2.66</B> 显著</FONT></TD></TR>
    <TR><TD ALIGN="LEFT">示例附加“前一轮→当前轮”推导标注</TD><TD ALIGN="RIGHT"><FONT COLOR="#c00000">&#8722;1.58</FONT></TD></TR>
    <TR><TD ALIGN="LEFT">按操作类型硬分桶</TD><TD ALIGN="RIGHT"><FONT COLOR="#c00000">&#8722;0.95</FONT></TD></TR>
    <TR><TD ALIGN="LEFT">纯语义向量检索（模糊掉精确 token）</TD><TD ALIGN="RIGHT"><FONT COLOR="#c00000">&#8722;0.58</FONT></TD></TR>
    <TR><TD ALIGN="LEFT"><B>oracle 同形状过滤检索（性能上界）</B></TD><TD ALIGN="RIGHT"><B>+0.09</B></TD></TR>
    <TR><TD COLSPAN="2" ALIGN="LEFT"><B>&#8658; 模型不消费示例的结构，结构由它自行推理；<BR ALIGN="LEFT"/>
        示例的作用是词面/领域类比接地<BR ALIGN="LEFT"/></B></TD></TR>
    <TR><TD COLSPAN="2" ALIGN="LEFT">佐证：模型自判准确率 形状 88.6% / 操作 95.7% / 投影 88.2%，<BR ALIGN="LEFT"/>
        均高于最好的外部预测器（73%）<BR ALIGN="LEFT"/></TD></TR>
   </TABLE>>];
  gen -> ev [style=dashed, color="#c00000", arrowhead=none];
}
""".replace("@CJK@", CJK)




DIALOG = STACKLESS = None
_f = open(os.path.join(HERE, "make_figs.py")).read()
_start = _f.index('FIG11 = """') + len('FIG11 = """')
_end = _f.index('""".replace("@CJK@", CJK)', _start)
_src = _f[_start:_end]
# 去掉 note 节点及其不可见连边
_i = _src.index("  note [label=<")
_j = _src.index("];", _src.index("</TABLE>>]", _i)) + 2
DIALOG = (_src[:_i] + _src[_j:]).replace("  dlg -> note [style=invis];", "")
DIALOG = DIALOG.replace("@CJK@", CJK).replace("@MONO@", MONO)


if __name__ == "__main__":
    render("fig_stack", STACK)
    render("fig_retr", RETR)
    render("fig_dialog", DIALOG)
