import json
from collections import Counter,defaultdict
from pathlib import Path

H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())

def main():
    md=["# e524 跨轮操作字段角色互补审计","",
        "基线为同一测试套件下的正式独立三链。全训练镜像为 420 段 SParC、600 段 CoSQL。未更新任何链历史。每个候选删除外层 SELECT 中用于 WHERE/HAVING、GROUP BY 或 ORDER BY 的一个或多个输出项，保留其余子句，按原库和 40 个扰动实例复评。删列用于归因，与部署时生成新候选不同。若跨层别名或来源无法确认则弃权，未将无法确认计作反例。",
        "",
        "跨轮证据取上轮可执行的原始候选，错误性使用修复候选的归档 TS。供体必须是另一槽，组件按库表、列、操作及角色比较。允许供体指出被删字段的角色，也允许其指出应保留的分组键而删去多余聚合值。金标仅用于标注角色和评判。全段计数要求在固定的完整轨迹中每个失分轮都能修复。另统计首次失分轮，避免把未经生成验证的后续传播计入收益。",
        "",
        "| 三链 | 数据集 | 门内首次失分 | 门内删列改对 | 门内错误供体佐证改对 | 全部错误追问 | 追问删列改对 | 任意供体佐证 | 错误供体佐证 | 其中接收槽缺少该角色 | 可救整段 / 原失败整段 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    detail={}
    for roster in ("P167","P157"):
        for ds in ("sparc","cosql"):
            x=read(H/f"results_{ds}_{roster}.json")
            a=x["groups"]["gate_first"];b=x["groups"]["follow"];c=x["dialogues"]
            gates=read(H.parent/"e523_compact_roster"/f"gates_{ds}.json")
            assert gates[roster]["targeted_first_error"]==a["rows"]
            md+=["| "+" | ".join(map(str,[roster,ds,a["rows"],a["fix_by_drop"],a["wrong_donor"],b["wrong"],b["fix_by_drop"],b["role_correct_donor_any"],b["wrong_donor"],b["wrong_donor_new"],str(c["all_errors_role_fixable"])+"/"+str(c["failed"])]))+" |"]
    md+=["","## 冻结输出池的选择端压力测试","",
         "不读取金标和供体正确性。仅当另一槽上轮提供相关角色，且当前池内已有一个 SQL 等于删除相应输出项后的 SQL（归一化语法树相同），唯一改选才生效。该测试使用所有已经生成的当轮候选，不是生成前的路由规则。","","| 三链 | 数据 | 全部触发 | 逐轮赢/输 | 整段赢/输 | 排除已知面板与病例库后触发/轮数 |","|---|---|---:|---:|---:|---:|"]
    for roster in ("P167","P157"):
        for ds in ("sparc","cosql"):
            x=read(H/f"results_{ds}_{roster}.json");a=x["groups"]["all"];b=x["groups"]["outside_known_design"];c=x["dialogues"]
            md.append(f"| {roster} | {ds} | {a['probe_triggers']} | {a['probe_win']}/{a['probe_loss']} | {c['probe_im_win']}/{c['probe_im_loss']} | {b['probe_triggers']}/{b['rows']} |")
    for ds in ("sparc","cosql"):
        rows=read(H.parent/"e523_compact_roster"/f"rows_full_{ds}.json")
        groups=defaultdict(list)
        for r in rows:groups[r['did']].append(r)
        counts=Counter();ids=[]
        for did,v in groups.items():
            bad=[r for r in v if not r['arms']['P167']['label']['ts']]
            seven=all(r['arms']['seven']['label']['ts'] for r in v)
            if bad and seven:
                counts["lost"]+=1
                covered=all(any(r['arms']['P167']['ok']) for r in bad)
                counts["all_lost_turns_covered"]+=covered
                if covered and bad[0]["tid"]>0: ids.append(did)
            counts["gained"]+=not bad and not seven
        detail[ds]={"wins_losses":dict(counts),"only_follow_errors_all_covered":ids}
    (H/"reference_gap.json").write_text(json.dumps(detail,indent=2))
    md+=["","排库范围为两集 e522 前 144 段涉及的库（含 e523 原生面板），并排除已知组件设计病例库。剩余数据此前参与过全镜像汇总，不是新的盲测数据。"]
    (H/"RESULTS.md").write_text("\n".join(md)+"\n")
if __name__=="__main__":main()
