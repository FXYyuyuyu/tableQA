# -*- coding: utf-8 -*-
"""对开题报告 docx 做两件事：
   (1) 用可溯源的实测数字替换若干处表述（数字来源见 SOURCES 注释）；
   (2) 在 5 处图题前插入实际插图（docs/figs/*.png）。
运行：python3 update_docx.py
"""
import os, re, shutil, zipfile
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DOCX = os.path.join(HERE, "开题报告_第1-3章_多轮表格问答.docx")
FIGS = os.path.join(HERE, "figs")

# 版面：pgSz 11906 twips - 左1701 - 右1588 = 8617 twips 正文宽
TEXT_W_EMU = 8617 * 635

# 图题 -> (png, 占正文宽比例)
FIGMAP = [
    ("图1-1", "fig1_1.png", 1.00),
    ("图3-1", "fig3_1.png", 1.00),
    ("图3-2", "fig3_2.png", 1.00),
    ("图3-3", "fig3_3.png", 0.90),
    ("图3-4", "fig3_4.png", 0.78),
]

# ------------------------------------------------------------------ 文字修订
# SOURCES:
#  - 候选池统计：docs/audit_export/candidate_overlap.jsonl（SParC dev，1203 轮，6 分支）
#    最佳单候选 65.09 / oracle 80.96 / 贪心边际 +9.48,+2.91,+2.00,+1.33,+0.17
#    一致率：仅换检索配置最高 87.6%；think vs no-think 64.8%
#    主候选错 420 轮(34.9%)，其中 54.5% 全池无解；可挽回轮 59.7% 正确答案由 <=2 个候选给出
#    共错率 72.9~84.5%，均值 79.0%
#  - 执行一致性选择实得 67.00：docs/audit_export/experiment_ledger.csv (e040_P4_stack)
#  - 级联损失 6.15pp EX（gold-H 76.97 vs pred-H 70.82）：docs/EXPERIMENT_LOG.md e036
#  - 前轮正确 +7.23pp / 前轮有查询 +0.92pp：M2 干净分解
REPLACEMENTS = [
    # --- 3.2.3 候选相关性度量 ---
    (
        "本课题前期在 SParC 上的度量结果显示：多个检索配置之间的结果一致率高达 80% 以上，"
        "属于同一条推理路径的表面扰动；而长思维链模式与直接生成模式之间的一致率仅约 68%，"
        "且在贪心序中直接生成候选贡献了最大的边际上界增量（约 8.15 个百分点），"
        "是单模型条件下最主要的正交性来源。",
        "本课题前期在 SParC 开发集（1203 轮、6 个候选配置）上的度量结果显示："
        "仅改变检索配置的两个候选之间，执行结果一致率最高达 87.6%，属于同一条推理路径上的表面扰动；"
        "而推理模式不同（长思维链与直接生成）的候选之间，一致率降至 64.8%。"
        "按贪心顺序逐个累加候选时，理想选择上界的边际增量呈现明显的衰减规律："
        "自最佳单候选的 65.09% 起，改变推理配置的第二个候选带来 +9.48 个百分点的增量，"
        "其后各候选的增量迅速衰减为 +2.91、+2.00、+1.33 与 +0.17 个百分点，最终收敛于 80.96%。"
        "这表明改变推理配置是单模型条件下最主要的正交性来源，而叠加更多同质候选的边际收益极为有限。",
    ),
    # --- 3.2.4 选择机制能力边界 ---
    (
        "本模块还将对选择机制的能力边界进行定量刻画。前期实验表明，八个候选构成的集合"
        "其理想选择上界约为 81.8%，而执行一致性选择实际达到的水平与之相差约十余个百分点；"
        "进一步分析显示，在困难轮次上候选之间的共错率高达 76% 至 88%，正确答案往往仅由少数候选给出，"
        "因而多数一致性在结构上无法选中它。",
        "本模块还将对选择机制的能力边界进行定量刻画。前期实验表明，在 SParC 开发集上，"
        "六个候选构成的集合其理想选择上界为 80.96%，最佳单候选为 65.09%，"
        "而执行一致性选择实际达到 67.00%，与上界相差约 14 个百分点。进一步分析显示："
        "主候选出错的 420 轮（占 34.9%）中，有 54.5% 的轮次整个候选池都不含正确答案，"
        "属于生成侧的能力缺口；在其余可挽回的轮次中，59.7% 的正确答案仅由不超过 2 个候选给出，"
        "而其余候选与主候选的共错率介于 72.9% 至 84.5%（均值 79.0%），"
        "因而基于多数一致性的选择在结构上无法选中它。",
    ),
    # --- 3.2.5 级联损失定量分解 ---
    (
        "二者的性能差即为级联损失；进一步地，按“前一轮是否存在查询”“前一轮是否正确”"
        "对当前轮性能进行条件分解，以区分“历史缺失”与“历史错误”两种损失来源。"
        "前期实验显示，在因果口径下前一轮正确与否所带来的当前轮性能差异可达 7 个百分点以上，"
        "表明级联是多轮场景中最主要的性能损失渠道。",
        "二者的性能差即为级联损失，本课题前期在同一免训练系统上测得该差值为 6.15 个百分点"
        "（执行准确率，标注历史 76.97% 对预测历史 70.82%）；进一步地，"
        "按“前一轮是否存在查询”“前一轮是否正确”对当前轮性能进行条件分解，"
        "以区分“历史缺失”与“历史错误”两种损失来源。前期实验显示，在因果口径下，"
        "前一轮是否正确所带来的当前轮性能差异达 7.23 个百分点，"
        "而前一轮是否存在查询仅带来 0.92 个百分点的差异，"
        "表明真正的损失渠道是历史中的错误，而非历史信息的缺失。",
    ),
    # --- 2.1 Rose-SQL 单位表述补全 ---
    (
        "国防科技大学等提出了以角色状态演化引导结构化推理的 Rose-SQL[18]",
        "国防科技大学与中国科学院自动化研究所等提出了以角色状态演化引导结构化推理的 Rose-SQL[18]",
    ),
    # --- 参考文献：已正式发表，更新出处 ---
    (
        "[11] Huo N, Xu X, Li J, et al. BIRD-INTERACT: Re-imagining Text-to-SQL Evaluation "
        "for Large Language Models via Lens of Dynamic Interactions[J]. arXiv preprint "
        "arXiv:2510.05318, 2025.",
        "[11] Huo N, Xu X, Li J, et al. BIRD-INTERACT: Re-imagining Text-to-SQL Evaluation "
        "for Large Language Models via Lens of Dynamic Interactions[C]. International "
        "Conference on Learning Representations. 2026.",
    ),
    (
        "[42] Shen J, Wan C, Qiao R, et al. Understanding, Detecting, and Repairing Real-World "
        "In-Context-Learning-Based Text-to-SQL Errors[C]. Proceedings of the ACM International "
        "Conference on the Foundations of Software Engineering. 2026.",
        "[42] Shen J, Wan C, Qiao R, et al. Understanding, Detecting, and Repairing Real-World "
        "In-Context-Learning-Based Text-to-SQL Errors[J]. Proceedings of the ACM on Software "
        "Engineering, 2026, FSE.",
    ),
    (
        "[19] Guo T, Wang H, Liu C, et al. MTSQL-R1: Towards Long-Horizon Multi-Turn Text-to-SQL "
        "via Agentic Training[C]. Proceedings of the 2026 Annual Meeting of the Association for "
        "Computational Linguistics. 2026.",
        "[19] Guo T, Wang H, Liu C, et al. MTSQL-R1: Towards Long-Horizon Multi-Turn Text-to-SQL "
        "via Agentic Training[C]. Proceedings of the 64th Annual Meeting of the Association for "
        "Computational Linguistics (Volume 1: Long Papers). 2026.",
    ),
]


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def pic_paragraph(rid, docpr_id, name, cx, cy):
    return (
        '<w:p><w:pPr><w:pStyle w:val="af0"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>'
        "<w:r><w:drawing>"
        '<wp:inline distT="0" distB="0" distL="0" distR="0">'
        '<wp:extent cx="%d" cy="%d"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        '<wp:docPr id="%d" name="%s"/>'
        "<wp:cNvGraphicFramePr>"
        '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
        "</wp:cNvGraphicFramePr>"
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:nvPicPr><pic:cNvPr id="0" name="%s"/><pic:cNvPicPr/></pic:nvPicPr>'
        '<pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
        % (cx, cy, docpr_id, name, name, rid, cx, cy)
    )


def main():
    zin = zipfile.ZipFile(DOCX)
    doc = zin.read("word/document.xml").decode("utf-8")
    rels = zin.read("word/_rels/document.xml.rels").decode("utf-8")

    # ---- (1) 文字修订 ----
    for old, new in REPLACEMENTS:
        o, n = esc(old), esc(new)
        if o not in doc:
            raise SystemExit("未匹配到待替换文本：%s ..." % old[:40])
        doc = doc.replace(o, n, 1)
        print("replaced:", old[:34].replace("\n", "") + "…")

    # ---- (2) 插图 ----
    media = {}
    next_rid = max(int(m) for m in re.findall(r'Id="rId(\d+)"', rels)) + 1
    new_rels = []
    for k, (cap, png, frac) in enumerate(FIGMAP):
        path = os.path.join(FIGS, png)
        w, h = Image.open(path).size
        cx = int(TEXT_W_EMU * frac)
        cy = int(cx * h / w)
        rid = "rId%d" % (next_rid + k)
        media["word/media/%s" % png] = open(path, "rb").read()
        new_rels.append(
            '<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument'
            '/2006/relationships/image" Target="media/%s"/>' % (rid, png)
        )
        # 定位图题段落（居中、af0、文本以图号开头），在其前插入图片段落
        pat = re.compile(
            r'<w:p><w:pPr><w:pStyle w:val="af0"/><w:ind w:firstLine="0"/>'
            r'<w:jc w:val="center"/></w:pPr><w:r><w:t>' + re.escape(cap) + r"[^<]*</w:t></w:r></w:p>"
        )
        m = pat.search(doc)
        if not m:
            raise SystemExit("未找到图题段落：%s" % cap)
        doc = doc[: m.start()] + pic_paragraph(rid, 100 + k, png, cx, cy) + doc[m.start() :]
        print("inserted %s  (%d x %d EMU) before caption %s" % (png, cx, cy, cap))

    rels = rels.replace("</Relationships>", "".join(new_rels) + "</Relationships>")

    # ---- 写出 ----
    out = DOCX + ".new"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "word/document.xml":
                zout.writestr(item, doc.encode("utf-8"))
            elif item.filename == "word/_rels/document.xml.rels":
                zout.writestr(item, rels.encode("utf-8"))
            else:
                zout.writestr(item, zin.read(item.filename))
        for name, blob in media.items():
            zout.writestr(name, blob)
    zin.close()
    shutil.move(out, DOCX)
    print("\nOK ->", DOCX)


if __name__ == "__main__":
    main()
