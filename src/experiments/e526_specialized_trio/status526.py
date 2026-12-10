"""Report progress, or render the full evaluation after both score jobs finish."""
import json
from collections import Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
TOTAL={"sparc":(420,1233),"cosql":(600,2058)}


def read(p):
    return json.loads(p.read_text())


def status():
    for ds,(expected_d,expected_t) in TOTAL.items():
        paths=list((HERE/"rollouts"/ds).glob("*.json"))
        requests=list((HERE/"requests"/ds).glob("*.json"))
        turns=0
        edges=Counter()
        for f in paths:
            data=read(f)
            turns+=len(data)
            edges.update(
                f"{x['source']}->{x['slot']}" for r in data for x in r["peer"] if x["borrowed"]
            )
        print(ds,f"{len(paths)}/{expected_d} dialogues",f"{turns}/{expected_t} turns",
              f"{len(requests)} unique request records", f"edges={dict(edges)}",
              f"full_score={(HERE / f'report_{ds}.json').exists()}")
        for name in ("generation","scoring"):
            p=HERE/f"{name}_{ds}.log"
            if p.exists():
                with p.open("rb") as f:
                    f.seek(max(0,p.stat().st_size-8192))
                    print(name,f.read().decode(errors="replace").splitlines()[-1][:250])


def render():
    text=["# e526 全训练镜像最终验收","",
          "| 数据集 | 方案 | QM-EM | QM-EX | QM-TS | IM-EM | IM-EX | IM-TS | 候选覆盖 | 同错同簇对 | 调用 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    display={"roles":"① 专长三链","own":"② 本链条件保留","peer":"③ 同伴条件共享",
             "native_three":"原独立三链参照","reference_seven":"七链参照"}
    results={ds:read(HERE/f"report_{ds}.json") for ds in TOTAL}
    for ds,r in results.items():
        dialogues,turns=TOTAL[ds]
        assert r["full_mirror"] and (r["dialogues"],r["turns"])==(dialogues,turns)
        for a,name in display.items():
            m=r["scores"][a]
            scores=[f"{100*m[u+'_'+v]/den:.2f}" for u,den in (("qm",turns),("im",dialogues)) for v in ("em","ex","ts")]
            calls=m.get("model_calls",turns*(7 if a=="reference_seven" else 3))
            text.append("| "+" | ".join([ds,name,*scores,f"{100*m['coverage']/turns:.2f}",str(m.get("wrong_pairs","—")),str(calls)])+" |")
    text+=["","| 数据集 | 配对 | QM-TS 赢 / 输 | IM-TS 赢 / 输 | 候选覆盖增 / 损 | IM-TS 差 95% 区间，百分点 |",
           "|---|---|---:|---:|---:|---:|"]
    for ds,r in results.items():
        for comp in ("roles-native_three","own-roles","peer-own","peer-reference_seven"):
            a,b=comp.split("-")
            c=r["comparisons"][comp]
            v=c["counts"]
            changes=[" / ".join(str(v.get(k,0)) for k in f) for f in (
                ("qm_win","qm_loss"),("im_win","im_loss"),("coverage_gain","coverage_loss"))]
            ci="["+ ", ".join(f"{x:+.2f}" for x in c["im_ci_pp"])+"]"
            text.append("| "+" | ".join([ds,display[a]+" 相对 "+display[b],*changes,ci])+" |")
    text+=["","## 共享消息与推理预算",""]
    for ds,r in results.items():
        m=r["scores"]["peer"]
        dirs="、".join(f"P{k.replace('->','→P')} {v} 次" for k,v in m.items() if "->" in k)
        v=r["comparisons"]["peer-own"]["counts"]
        text.append(f"- {ds} 共 {m.get('message_turns',0)} 个发消息轮。{dirs or '无消息'}。后续无消息轮提交赢 / 输为 {v.get('later_no_message_win',0)} / {v.get('later_no_message_loss',0)}。")
        text.append(f"- {ds} 三臂合计实际不同请求 {r['unique_requests']} 个。按各臂逻辑调用计的输入 / 输出 token 为 "
                    + "、".join(f"{display[a]} {r['scores'][a]['prompt_tokens']} / {r['scores'][a]['completion_tokens']}" for a in ("roles","own","peer"))+"。")
    (HERE/"RESULTS.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    render() if "--render" in sys.argv else status()
