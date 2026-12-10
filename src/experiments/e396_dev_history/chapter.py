"""Assemble the paper's results tables from completed paired reports only."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
PAPER = OUT.parents[2]/"docs/paper"
NAMES = dict(reference7="冻结异质七链",sc7="同提示七次采样",sc8="同提示八次采样",
             no_lesson="去首轮经验",no_shape_value="去形状、取值提示及输出列修正",no_chain_extras="联合去除两组附加证据",
             independent="独立历史",shared_all="完整共享",q4b="Qwen3-4B",q8b="Qwen3-8B",q14b="Qwen3-14B")
SETS = {"sparc":"SParC","cosql":"CoSQL"}


def read(group,name):
    return json.loads((OUT/group/name).read_text())


def tables(group):
    text=(OUT/group/"RESULTS.md").read_text()
    lines=[l for l in text.splitlines() if l.startswith("|")]
    for i,line in enumerate(lines):
        for k,v in {**NAMES,**SETS}.items():
            line=line.replace(k,v)
        lines[i]=line
    second=next(i for i,z in enumerate(lines) if "比较" in z)
    return "\n".join(lines[:second])+"\n\n"+"\n".join(lines[second:])


def section_cases():
    lines=[]
    for ds in SETS:
        arms=read("history",f"paired_{ds}.json")
        meta=json.loads((OUT.parent/"e273_select_train"/f"cache_dev_e335ng_{ds[0]}.json").read_text())
        assert len(arms)==len(meta)
        # A follow-up where sharing loses a covered correct query after an identical first turn.
        cases=[(r,t) for r,t in zip(arms,meta) if r["tid"]==1 and
               r["arms"]["independent"]["support"]>0 and not r["arms"]["shared_all"]["support"]]
        if not cases:
            continue
        r,t=cases[0]
        assert r["did"]==t["did"] and r["tid"]==t["tid"]
        d=json.loads((OUT/ds/(r["did"]+".json")).read_text())
        first=d["turns"][0]["arms"]["independent"]
        correct=r["arms"]["independent"]["slots"].index(True)
        lines.append(f"**{SETS[ds]}，{r['db']} 库，对话 {r['did']}。** 首问“{first['chains'][0]['question']}”，追问“{t['q']}”。独立历史下，{r['arms']['independent']['support']}/7 条链通过 TS；共享历史后为 0/7。以首次正确的槽 P{correct+1} 为例，以下是该槽送入选择前处理之前的预测，TS 标注对应修复后的候选。")
        for m in ("independent","shared_all"):
            sql=d["turns"][1]["arms"][m]["chains"][correct]["pred_sql"] or "（空 SQL）"
            lines+=["",NAMES[m],"","\x60\x60\x60sql",sql,"\x60\x60\x60"]
        lines.append("")
    return "\n".join(lines)


def main():
    samples=read("sampling","paired_report.json")
    shared=read("history","paired_report.json")
    scale=read("scale","paired_report.json")
    def impacts(results,key):
        parts=[]
        for ds in SETS:
            p=results[ds][key]
            v=p["dialogue"]["IM-TS"]
            parts.append(f"{SETS[ds]} {v[0]:+.2f} 个百分点（95% 区间 [{v[1]:+.2f}, {v[2]:+.2f}]，段赢/输 {p['dialogue_wins']}/{p['dialogue_losses']}）")
        return "，".join(parts)
    text=["# 实验结果与分析","",
          "SParC dev 包含 422 段、1,203 轮，CoSQL dev 包含 293 段、1,007 轮。两集按官方评测规则计算精确匹配、执行准确率和测试套件准确率。CoSQL 使用与 SParC 共享的 20 个 dev 库的扩充实例计算 TS。逐轮指标按轮次计权；整段指标要求全部轮次正确。指标差值按对话配对，95% 区间采用 10,000 次百分位重采样。两集均用于过往方法开发。","",
          "## 七链与同基座重复采样","",
          "在相同冻结选择流程下，比较异质七链与 P1 以不同种子进行的七次、八次采样。七次采样取预先固定的前七个种子。各采样轨迹和异质链均保留自身历史。完整控制组亦与历史 e358 的提交作逐字复核。对链内附加证据分别移除 P1 的首轮经验、P4 的形状与取值提示及输出列修正，再联合移除两组。","",
          tables("sampling"),"","同候选数时，异质七链相对同提示七次采样的 IM-TS 差值为"+impacts(samples,"reference7−sc7")+"。","",
          "## 选择前修复","",
          "e393 固定七链轨迹和后续正式选择算法，完整选择前处理相对直接使用原始候选，在 SParC 将 QM-TS 从 72.98 提至 74.56，IM-TS 从 52.84 提至 54.74；在 CoSQL 将 QM-TS 从 69.12 提至 70.61，IM-TS 从 38.91 提至 40.27。两集整段改对/改错分别为 8/0、5/1。仅保留连接与取值修复时，两集 IM-TS 分别为 53.32、38.91。完整处理的增益还包含冻结 R4 覆盖、CAST 处理和组内取证。","",
          "## 完整对话中的历史更新","",
          "训练子集的五臂对照发现，完整共享使平均链 TS 上升、正确覆盖下降。为检验这一现象在正式选择流程上的表现，开发集对两臂重新生成整段七链轨迹，各臂只能看到自身先前预测。相同首轮共享同一次模型回复。完整共享按每轮原库执行簇的胜者形成共享前缀。","",tables("history"),"",
          "共享相对独立的 IM-TS 为"+impacts(shared,"shared_all−independent")+"。","",
          "## 基座规模","",
          "在三个基座上分别用相同七链和独立历史生成全部 dev 对话。跨基座表以本轮重新生成的 8B 独立历史为参照；4B 使用两份单卡服务，14B 使用两卡张量并行。","",tables("scale"),"",
          "14B 相对 8B 的 IM-TS 为"+impacts(scale,"q14b−q8b")+"。该对照衡量固定七链换基座的影响；共享与独立的闭环比较在 8B 进行。","",
          "## 生成成本与失败案例","",
          "e395 固定成本面板每集包含 3 段完整对话、8 轮。七链与 SC@8 分别发出 56、64 次模型调用，总 token 在 SParC 为 95,816 / 139,809，在 CoSQL 为 130,179 / 197,558。该面板统计服务端输入和输出 token，包含思考输出。","",
          section_cases()]
    (PAPER/"实验章节_e396.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    main()
