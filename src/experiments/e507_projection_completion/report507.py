import json
from collections import Counter
from experiment507 import HERE,BASE,SLOTS,read,sig,sources,summarize,winner

def pairs(x):
    return ' · '.join(f'{w}/{l}' for w,l in x)
def delta(p):
    return p[0]-p[1]

def main():
    scores={}; table=[]; reductions=[]; effects=[]; baseline=[]; donor=[]
    for split in ('train','dev'):
        for ds in ('sparc','cosql'):
            _,_,pool,_=sources(ds,split)
            fs=read(BASE/f'features_{split}_{ds}.json'); config={}
            for history,suffix in [('sql',''),('questions','_questions')]:
                data=read(HERE/f'result_{split}_{ds}{suffix}.json')
                for arm in ('direct','draft','hole'):
                    det={r['i']:r for r in data['details'] if r['arm']==arm}
                    assert len(det)==32
                    config[history,arm]=det
                    k=(history,arm)
                    final=data['against']['seven'][arm]
                    direct_submit=summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['base'],pick=bool(det[i]['y']) if i in det else r['base']) for i,r in enumerate(data['rows'])])['pick']
                    scores[split,ds,k]=final
                    table.append(f"| {split} {ds} | {history} | {arm} | {sum(r['y'] for r in det.values())}/32 | {sum(r['y'] and r['blind'] for r in det.values())}/{sum(r['blind'] for r in det.values())} | {pairs(final)} | {pairs(data['against']['base'][arm])} | {pairs(direct_submit)} |")
            assert all(set(x)==set(det) for x in config.values())
            baseline.append(f"| {split} {ds} | {sum(bool(fs[i]['flags'][3]) for i in det)} | {sum(data['rows'][i]['seven'] for i in det)} | {sum(data['rows'][i]['base'] for i in det)} |")
            for h in ('sql','questions'):
                for a,b in [('direct','hole'),('draft','hole')]:
                    x,y=config[h,a],config[h,b];assert x.keys()==y.keys()
                    effects.append(f"| {split} {ds} | {h} | {b} 对 {a} | {sum(y[i]['y'] and not x[i]['y'] for i in x)}/{sum(x[i]['y'] and not y[i]['y'] for i in x)} |")
            states=[]; donor_y={}
            for i,r in enumerate(data['rows']):
                y=r['seven']
                if i in det:
                    j=winner([sig(ds,r['db'],pool[i]['sqls'][k]) for k in SLOTS])
                    y=bool(j is not None and fs[i]['flags'][SLOTS[j]])
                    donor_y[i]=y
                states.append(dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['seven'],six=y))
            for (h,a),observations in config.items():
                donor.append(f"| {split} {ds} | {h} | {a} | {sum(v['y'] and not donor_y[i] for i,v in observations.items())}/{sum(donor_y[i] and not v['y'] for i,v in observations.items())} |")
            reductions.append(f"| {split} {ds} | {pairs(summarize(states)['six'])} |")
    eligible=[]
    for k in config:
        s,c=[scores['train',ds,k] for ds in ('sparc','cosql')]
        qm=[delta(s[0]),delta(c[0])]
        if min(qm)>=0 and sum(qm)>0:
            eligible.append((-sum(qm),-delta(s[1])-delta(c[1]),k))
    selected=min(eligible)[2] if eligible else '保留原七槽'
    lines=['# e507 同族 Qwen 生成流程配对实验','',f'按训练镜像选择的配置为 {selected}。每个面板 32 个独立对话前缀，每段一轮。逐轮和整段均为赢/输。详见 PROTOCOL.md。','',
           '| 面板 | 上轮 SQL | 当轮草稿 | 单槽正确 | 新覆盖/原池全错 | 对七槽多数票 QM · IM | 对 e498 QM · IM | 直接提交接收槽对 e498（探索）|','|---|---|---|---:|---:|---|---|---|',*table,'','## 原配置在 32 个触发轮内的正确数','','| 面板 | P4 | 七槽多数票 | e498 |','|---|---:|---:|---:|',*baseline,'','## 六槽多数票相对七槽多数票','','| 面板 | QM · IM |','|---|---|',*reductions,'','## 投影补全的单槽配对效应','','| 面板 | 历史 | 对照 | 赢/输 |','|---|---|---|---|',*effects,'','## 接收槽相对六槽供体本身的单槽 TS 赢/输','','| 面板 | 历史 | 配置 | 赢/输 |','|---|---|---|---|',*donor]
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
