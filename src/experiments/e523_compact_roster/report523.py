"""Report six like-for-like metrics and paired changes for each experiment."""
from run523 import H, base

def pct(m,kind,total):
    return f"{100*m[kind]/total:.2f}"

def main():
    text=["# e523 紧凑池与跨轮共享实测","",
          "正式归档采用 e392 独立轨迹，七槽重放逐条复现 e422 的提交 SQL。全部提交统一按相同 40 实例套件评分。P6 配置是在查看面板独立回放后加入，属探索性对照。"]
    for mode,title in (("full","全训练镜像的独立候选回放"),("archive","原 24 段的独立候选回放"),("online","原 24 段上的真实多轮生成")):
        text+=["","## "+title,"","| 数据 | 候选池和实验臂 | QM-EM | QM-EX | QM-TS | IM-EM | IM-EX | IM-TS | TS 轮/段 | 覆盖率 |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for ds in ("sparc","cosql"):
            roots=(("",H),) if mode!="online" else (("P157 ",H),("P167 ",H/"p6"))
            for prefix,root in roots:
                d=base.read(root/f"{mode}_{ds}.json");nt,nd=d["turns"],d["dialogues"]
                for name,m in d["metrics"].items():
                    if name=="seven" and prefix.startswith("P167"):continue
                    label="正式七链" if name=="seven" else prefix+name
                    values=[pct(m,f"{unit}_{metric}",n) for unit,n in (("qm",nt),("im",nd)) for metric in ("em","ex","ts")]
                    text.append("| "+" | ".join([ds,label,*values,f"{m['qm_ts']}/{m['im_ts']}",pct(m,"covered",nt)])+" |")
    text+=["","## 同预算共享相对自有观察","","| 数据 | 组合 | 共享臂 | 触发轮 | QM 赢/输 | IM 赢/输 | 覆盖增/损 | 同错同簇对（自有→共享） |","|---|---|---|---:|---:|---:|---:|---:|"]
    for ds in ("sparc","cosql"):
        diag=base.read(H/f"diagnosis_{ds}.json")
        for roster,root in (("P157",H),("P167",H/"p6")):
            d=base.read(root/f"online_{ds}.json")
            for arm in ("strict","targeted"):
                c=diag["paired"][roster][arm+"-own"]
                row=[ds,roster,arm,str(d["trigger_turns"][arm])]+["/".join(map(str,c[k])) for k in ("qm","im","coverage")]+[f"{d['metrics']['own']['wrong_pairs']} → {d['metrics'][arm]['wrong_pairs']}"]
                text.append("| "+" | ".join(row)+" |")
    (H/"RESULTS.md").write_text("\n".join(text)+"\n")

if __name__=="__main__":main()
