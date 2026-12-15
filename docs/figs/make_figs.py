# -*- coding: utf-8 -*-
"""生成开题报告第 1-1 图（多轮任务示例）。

注意：图3-1 ~ 图3-4 已改由 make_ch3_figs.py + mkdiag.py 生成（diagram-design 规范，
单色学术风格，Chrome 无头截图输出 PNG）。本脚本中的 FIG31/FIG32 等 graphviz 版本已废弃，
请勿重新运行其 render()，否则会覆盖新版 fig3_*.png。
依赖：graphviz(dot) + Pillow。字体：Noto Sans CJK SC。
图1-1 使用 SParC dev 集 concert_singer 真实对话与真实数据行。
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


# ---------------------------------------------------------------- 图 1-1
# 真实样本：SParC dev, db=concert_singer
FIG11 = """digraph fig11 {
  rankdir=TB; bgcolor="white";
  graph [fontname="@CJK@", nodesep=0.2, ranksep=0.18];
  node  [fontname="@CJK@", shape=plaintext, fontsize=11];
  edge  [fontname="@CJK@", fontsize=10, color="#555555"];

  db [label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
    <TR><TD COLSPAN="7" BGCOLOR="#dbe5f1"><B>数据库 concert_singer &#183; 表 singer</B></TD></TR>
    <TR>
      <TD BGCOLOR="#f2f2f2">Singer_ID</TD><TD BGCOLOR="#f2f2f2">Name</TD>
      <TD BGCOLOR="#f2f2f2">Country</TD><TD BGCOLOR="#f2f2f2">Song_Name</TD>
      <TD BGCOLOR="#f2f2f2">Song_release_year</TD><TD BGCOLOR="#f2f2f2">Age</TD>
      <TD BGCOLOR="#f2f2f2">Is_male</TD>
    </TR>
    <TR><TD>1</TD><TD>Joe Sharp</TD><TD>Netherlands</TD><TD>You</TD><TD>1992</TD><TD>52</TD><TD>F</TD></TR>
    <TR><TD>2</TD><TD>Timbaland</TD><TD>United States</TD><TD>Dangerous</TD><TD>2008</TD><TD>32</TD><TD>T</TD></TR>
    <TR><TD>3</TD><TD>Justin Brown</TD><TD>France</TD><TD>Hey Oh</TD><TD>2013</TD><TD>29</TD><TD>T</TD></TR>
    <TR><TD COLSPAN="7"><FONT POINT-SIZE="9">…（另有 stadium、concert、singer_in_concert 共 4 张表）</FONT></TD></TR>
   </TABLE>>];

  dlg [label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5">
    <TR><TD COLSPAN="3" BGCOLOR="#dbe5f1"><B>多轮交互过程</B></TD></TR>
    <TR><TD BGCOLOR="#f2f2f2"><B>轮次</B></TD><TD BGCOLOR="#f2f2f2"><B>用户问题</B></TD><TD BGCOLOR="#f2f2f2"><B>系统推导的可执行查询</B></TD></TR>
    <TR>
      <TD>第 1 轮</TD>
      <TD ALIGN="LEFT">Show names of all singers.<BR/><FONT POINT-SIZE="9" COLOR="#666666">列出所有歌手的姓名。</FONT></TD>
      <TD ALIGN="LEFT"><FONT FACE="@MONO@" POINT-SIZE="10">SELECT name FROM singer</FONT></TD>
    </TR>
    <TR>
      <TD>第 2 轮</TD>
      <TD ALIGN="LEFT">For each of <FONT COLOR="#c00000"><B>them</B></FONT>, also show country and age.<BR/><FONT POINT-SIZE="9" COLOR="#666666">对<FONT COLOR="#c00000">他们当中每一位</FONT>，再给出国籍与年龄。</FONT></TD>
      <TD ALIGN="LEFT"><FONT FACE="@MONO@" POINT-SIZE="10">SELECT name, country, age<BR ALIGN="LEFT"/>FROM singer</FONT><BR ALIGN="LEFT"/></TD>
    </TR>
    <TR>
      <TD>第 3 轮</TD>
      <TD ALIGN="LEFT">List <FONT COLOR="#c00000"><B>the results</B></FONT> in descending order of <FONT COLOR="#c00000"><B>their</B></FONT> age.<BR/><FONT POINT-SIZE="9" COLOR="#666666">把<FONT COLOR="#c00000">结果</FONT>按年龄降序排列。</FONT></TD>
      <TD ALIGN="LEFT"><FONT FACE="@MONO@" POINT-SIZE="10">SELECT name, country, age<BR ALIGN="LEFT"/>FROM singer<BR ALIGN="LEFT"/>ORDER BY age DESC</FONT><BR ALIGN="LEFT"/></TD>
    </TR>
   </TABLE>>];

  note [label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" BGCOLOR="#fdf3f3">
    <TR><TD ALIGN="LEFT"><B>多轮特有的三类困难</B></TD></TR>
    <TR><TD ALIGN="LEFT">① <B>指代与省略</B>：them / the results / their 只能由历史轮补全</TD></TR>
    <TR><TD ALIGN="LEFT">② <B>意图状态演化</B>：第 3 轮继承第 2 轮的投影（name, country, age）并追加排序</TD></TR>
    <TR><TD ALIGN="LEFT">③ <B>误差级联</B>：若第 2 轮把投影误解为 <FONT FACE="@MONO@" POINT-SIZE="9">SELECT *</FONT>，<BR ALIGN="LEFT"/>
        该误解将被第 3 轮继承，且整段对话内部仍自洽<BR ALIGN="LEFT"/></TD></TR>
   </TABLE>>];

  db -> dlg [style=invis];
  dlg -> note [style=invis];
}
""".replace("@CJK@", CJK).replace("@MONO@", MONO)


# ---------------------------------------------------------------- 图 3-2
FIG32 = """digraph fig32 {
  rankdir=TB; bgcolor="white"; compound=true;
  graph [fontname="@CJK@", nodesep=0.4, ranksep=0.42];
  node  [fontname="@CJK@", fontsize=11, shape=box, style="rounded,filled",
         fillcolor="#dbe5f1", color="#4472c4", penwidth=1.2, margin="0.12,0.07"];
  edge  [fontname="@CJK@", fontsize=9, color="#404040"];

  q     [label="第 t 轮用户问题", shape=box, style="rounded,filled", fillcolor="#fce4d6", color="#c55a11"];
  hist  [label="对话历史\\n（历史问题 / 历史查询 / 历史执行结果）", shape=box, style="filled", fillcolor="#f2f2f2", color="#808080"];
  dbn   [label="数据库\\n（模式 + 取值 + 外键约束）", shape=cylinder, style=filled, fillcolor="#e2efda", color="#548235"];
  demo  [label="训练集示例库\\n（轮间转移四元组）", shape=cylinder, style=filled, fillcolor="#e2efda", color="#548235"];

  m1 [label="① 表格与对话上下文的组织及表示"];
  m2 [label="② 轮间类比示例检索"];
  m3 [label="③ 多视角候选生成\\n推理模式 &#215; 检索配置 &#215; 历史口径"];
  m4 [label="④ 确定性约束修复\\nR1 连接路径 / R2 取值域"];
  m5 [label="⑤ 执行 + 结果签名聚类\\n一致性选择"];
  gate[label="⑥ 级联抑制门控\\n（前轮执行证据可疑 &#8594; 启用重推导候选）",
       style="rounded,filled", fillcolor="#fff2cc", color="#bf8f00"];
  ans [label="本轮答案 + 选中查询", shape=box, style="rounded,filled", fillcolor="#fce4d6", color="#c55a11"];

  q -> m1; hist -> m1; dbn -> m1 [label="模式与示例取值"];
  m1 -> m2 [label="结构化提示"];
  demo -> m2 [label="对话粒度留一检索"];
  m2 -> m3 [label="top-k 类比示例"];
  m3 -> m4 [label="候选集合"];
  m4 -> m5;
  dbn -> m4 [label="外键 / 取值域", style=dashed];
  dbn -> m5 [label="执行", style=dashed];
  m5 -> ans;
  gate -> m3 [label="注入级联免疫候选", color="#bf8f00", fontcolor="#bf8f00"];
  hist -> gate [label="前一轮查询与执行证据", style=dashed, color="#bf8f00", fontcolor="#bf8f00"];
  ans -> hist [label="写回历史（预测历史，非教师强制）", style=dashed, color="#c55a11", fontcolor="#c55a11"];

  {rank=same; q; hist;}
  {rank=same; m3; gate;}
}
""".replace("@CJK@", CJK)


# ---------------------------------------------------------------- 图 3-3
FIG33 = """digraph fig33 {
  rankdir=TB; bgcolor="white";
  graph [fontname="@CJK@", nodesep=0.35, ranksep=0.5];
  node  [fontname="@CJK@", fontsize=11, shape=box, style="rounded,filled",
         fillcolor="#dbe5f1", color="#4472c4", margin="0.12,0.07"];
  edge  [fontname="@CJK@", fontsize=9, color="#404040"];

  cur [shape=plaintext, style="", fillcolor="white", label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4" BGCOLOR="#fce4d6">
    <TR><TD COLSPAN="2"><B>当前轮间转移（查询单元）</B></TD></TR>
    <TR><TD ALIGN="LEFT">前一轮问题</TD><TD ALIGN="LEFT">q<SUB>t-1</SUB></TD></TR>
    <TR><TD ALIGN="LEFT">前一轮查询</TD><TD ALIGN="LEFT">s<SUB>t-1</SUB></TD></TR>
    <TR><TD ALIGN="LEFT">当前轮问题</TD><TD ALIGN="LEFT">q<SUB>t</SUB></TD></TR>
   </TABLE>>];

  pool [shape=plaintext, style="", label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4" BGCOLOR="#e2efda">
    <TR><TD COLSPAN="2"><B>示例库（训练集，对话粒度留一）</B></TD></TR>
    <TR><TD ALIGN="LEFT">四元组</TD><TD ALIGN="LEFT">&#10216; q<SUB>i-1</SUB>, s<SUB>i-1</SUB>, q<SUB>i</SUB>, s<SUB>i</SUB> &#10217;</TD></TR>
   </TABLE>>];

  ret [label="检索器对比\\n① 词面重叠\\n② BM25 词频-逆文档频率\\n③ 稠密语义向量\\n④ 词面召回 + 语义重排"];
  topk[label="top-k 类比示例\\n以“问题—查询”自然形式渲染\\n不附加结构标注"];
  prm [label="注入当前轮提示", fillcolor="#fce4d6", color="#c55a11"];

  cur -> ret [label="查询"];
  pool -> ret [label="候选示例"];
  ret -> topk -> prm;

  ev [shape=plaintext, style="", label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" BGCOLOR="#fdf3f3">
    <TR><TD ALIGN="LEFT"><B>前期对照实验给出的作用机理</B></TD></TR>
    <TR><TD ALIGN="LEFT">&#8226; 检索目标改为<B>结构相似</B>（骨架同构）&#8594; 性能<B>下降</B></TD></TR>
    <TR><TD ALIGN="LEFT">&#8226; 示例附加<B>显式结构指导</B> &#8594; 性能<B>下降</B></TD></TR>
    <TR><TD ALIGN="LEFT">&#8226; 更换打分函数改变近半数轮次的示例 &#8594; 性能<B>基本不变</B></TD></TR>
    <TR><TD ALIGN="LEFT"><B>&#8658; 示例的作用是词面/表述层面的类比，结构由模型自行推理</B></TD></TR>
   </TABLE>>];
  topk -> ev [style=dashed, color="#c00000", arrowhead=none];
}
""".replace("@CJK@", CJK)


# ---------------------------------------------------------------- 图 3-4
FIG34 = """digraph fig34 {
  rankdir=TB; bgcolor="white";
  graph [fontname="@CJK@", nodesep=0.3, ranksep=0.4];
  node  [fontname="@CJK@", fontsize=11, shape=box, style="rounded,filled",
         fillcolor="#dbe5f1", color="#4472c4", margin="0.12,0.07"];
  edge  [fontname="@CJK@", fontsize=9, color="#404040"];

  pool [label="候选集合 c&#8321; … c&#8342;\\n（不同推理模式 / 检索配置 / 历史口径）",
        fillcolor="#fce4d6", color="#c55a11"];

  subgraph cluster_fix {
    label="第一阶段：确定性约束修复（不使用模型自评）";
    fontname="@CJK@"; fontsize=10; color="#548235"; style="rounded"; bgcolor="#f4f9f0";
    r1 [label="R1 连接路径修复\\n依据外键约束与训练集连接支持集\\n补全缺失/非法的连接条件"];
    r2 [label="R2 取值域修复\\n依据列的真实取值集合\\n对齐字面量大小写、空白与近似形式"];
    r1 -> r2 [style=invis];
  }

  exec [label="在真实数据库上执行\\n按结果签名（行集合 + 列数）聚类"];
  vote [label="选择规模最大的一致性簇"];
  tie  [label="平局 &#8594; 按候选优先序打破\\n全部失败或空集 &#8594; 回退主候选",
        fillcolor="#fff2cc", color="#bf8f00"];
  out  [label="本轮答案（确定性、无需标注，可直接部署）",
        fillcolor="#fce4d6", color="#c55a11"];

  pool -> r1 [lhead=cluster_fix];
  r2 -> exec [ltail=cluster_fix];
  exec -> vote -> out;
  vote -> tie [dir=both, style=dashed, color="#bf8f00"];

  bound [shape=plaintext, style="", label=<
   <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" BGCOLOR="#fdf3f3">
    <TR><TD COLSPAN="2"><B>选择机制的能力边界（SParC dev，1203 轮，6 候选）</B></TD></TR>
    <TR><TD ALIGN="LEFT">最佳单候选</TD><TD ALIGN="RIGHT">65.09%</TD></TR>
    <TR><TD ALIGN="LEFT">执行一致性选择（实得）</TD><TD ALIGN="RIGHT">67.00%</TD></TR>
    <TR><TD ALIGN="LEFT">理想选择上界（oracle）</TD><TD ALIGN="RIGHT">80.96%</TD></TR>
    <TR><TD ALIGN="LEFT" COLSPAN="2"><B>差距 &#8776; 14 个百分点</B>：主候选出错的 420 轮中<BR ALIGN="LEFT"/>
      54.5% 全池无正确候选；其余轮次中 59.7% 的正确答案<BR ALIGN="LEFT"/>
      仅由 &#8804;2 个候选给出 &#8594; 多数一致性在结构上选不中<BR ALIGN="LEFT"/></TD></TR>
   </TABLE>>];
  out -> bound [style=dashed, color="#c00000", arrowhead=none];
}
""".replace("@CJK@", CJK)


# ---------------------------------------------------------------- 图 3-1（金字塔）
def fig31():
    """截顶金字塔：自底向上为研究内容的支撑层次（顶层为总目标）。"""
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1700, 980
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    ft = ImageFont.truetype(f_path, 38, index=2)
    fs = ImageFont.truetype(f_path, 30, index=2)

    tiers = [
        ("面向多轮交互的表格问答", "#c55a11", "#fce4d6"),
        ("不确定性感知下的对话级修正与主动澄清", "#c00000", "#fbe0e0"),
        ("级联抑制与统一评测口径", "#bf8f00", "#fff2cc"),
        ("执行接地的确定性修复与一致性选择", "#548235", "#e2efda"),
        ("轮间类比示例检索与多视角候选生成", "#4472c4", "#dbe5f1"),
        ("表格模式与对话上下文的组织及表示", "#7030a0", "#e4d8f0"),
    ]
    cx = W // 2
    top_y, base_y = 60, H - 60
    top_half, base_half = 330, 780          # 截顶：顶边保留宽度，标题不再溢出
    n = len(tiers)
    hgt = (base_y - top_y) / n

    def half_at(y):
        r = (y - top_y) / (base_y - top_y)
        return top_half + (base_half - top_half) * r

    for i, (txt, line, fill) in enumerate(tiers):
        y0 = top_y + i * hgt
        y1 = top_y + (i + 1) * hgt
        h0, h1 = half_at(y0), half_at(y1)
        poly = [(cx - h0, y0), (cx + h0, y0), (cx + h1, y1), (cx - h1, y1)]
        d.polygon(poly, fill=fill, outline=line)
        d.line(poly + [poly[0]], fill=line, width=4)
        font = ft if i == 0 else fs
        bb = d.textbbox((0, 0), txt, font=font)
        d.text((cx - (bb[2] - bb[0]) / 2, (y0 + y1) / 2 - (bb[3] - bb[1]) / 2 - 6),
               txt, fill="#1a1a1a", font=font)

    p = os.path.join(HERE, "fig3_1.png")
    im.save(p)
    print("wrote", p)


if __name__ == "__main__":
    render("fig1_1", FIG11)
    render("fig3_2", FIG32)
    render("fig3_3", FIG33)
    render("fig3_4", FIG34)
    fig31()
