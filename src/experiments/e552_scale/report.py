"""Check inference provenance and summarize guarded submissions by dialogue."""
from pathlib import Path
import json
from collections import defaultdict,Counter
import numpy as np

H=Path(__file__).resolve().parent
E=H.parent
OLD=E/'e548b_public_context'
SCALE=E/'e473_e422_scale'
def read(path):
    return json.loads(path.read_text())

def audit8(ds):
    rows=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    runs=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]['runs']
    for slot,run in enumerate(runs[:6]):
        src=E.parent/'runs'/run['run']
        if slot==1:
            import yaml
            assert yaml.safe_load((src/'config.yaml').read_text())['plan_single_call']
        traces=[json.loads(line) for line in (src/'traces.jsonl').read_text().splitlines()]
        assert len(traces)==len(rows)
        for r,t in zip(rows,traces):
            assert (r['did'],r['tid'],r['db'],r['q'])==(str(t['dialog_id']),t['turn_id'],t['db_id'],t['question'])
            assert (t['pred_sql'] or '')==(r['cands'][slot]['raw'] or '')
    return [r['run'] for r in runs[:6]]

def paired(deltas,sizes):
    x=np.array(deltas)
    w,l=int((x>0).sum()),int((x<0).sum())
    n=len(sizes)
    d=np.add.reduceat(x,np.r_[0,np.cumsum(sizes)[:-1]])
    idx=np.random.default_rng(552).integers(0,n,(10000,n))
    ci=np.percentile(100*d[idx].sum(1)/np.array(sizes)[idx].sum(1),[2.5,97.5])
    return dict(w=w,l=l,net=w-l,pp=100*(w-l)/len(x),ci95=ci.tolist())

def evaluate(ds,m):
    step=0 if m=='8' else int((H/f'final_{m}.txt').read_text())
    folder=H/('qall_0' if not step else f'q{m}_{step}')
    assert read(folder/'verified.json')==[]
    rows=read(folder/f'paired_dev_{ds}.json')
    seven=read(SCALE/f'paired_{ds}.json')
    calls=read(H/f'calls_{m}_{step}_{ds}.json')
    assert read(H/f'sites_{m}_{ds}.json').keys()==calls.keys()
    root=OLD/'requests' if m=='8' else H/'requests'/f'Qwen3-{m}B'
    usage=Counter()
    groups=defaultdict(list)
    assert len(rows)==len(seven)==dict(sparc=1203,cosql=1007)[ds]
    for i,(r,v) in enumerate(zip(rows,seven)):
        assert all(r[k]==v[k] for k in ('did','tid','db'))
        d,t=r['did'],r['tid']
        key=f'{d}.{t}'
        six,pub='six'+m,'pub'+m
        assert len(r['coverage'][six])==6
        assert r['coverage'][pub][:6]==r['coverage'][six]==v['arms'][f'q{m}b']['slots'][:6]
        assert len(r['coverage'][pub])==6+int(key in calls)
        if key in calls:
            item=calls[key]['witness']
            assert t>0 and rows[i-1]['did']==d and rows[i-1]['tid']==t-1
            assert item['previous']==rows[i-1]['sql'][pub] and item['model']==f'Qwen3-{m}B'
            rec=read(root/ds/(item['request']+'.json'))
            assert rec['text'] and rec['usage']['prompt_tokens'] > 0
            if step: assert rec['model']==item['model'] and rec['request']==item['request']
            for k in ('prompt_tokens','completion_tokens'):usage[k]+=rec['usage'][k]
            usage[rec['finish']]+=1
        groups[d].append(i)
        r['labels']['seven']=v['arms'][f'q{m}b']['final']
        r['coverage']['seven']=v['arms'][f'q{m}b']['slots']
    sizes=list(map(len,groups.values()))
    assert len(sizes)==dict(sparc=422,cosql=293)[ds]
    results=dict(turns=len(rows),dialogues=len(sizes),sites=len(calls),avg=6+len(calls)/len(rows),p7=dict(usage),pass_number=step)
    arr={}
    for arm in (six,'seven',pub):
        a=np.array([[int(r['labels'][arm][metric]) for metric in ('em','ex','ts')] for r in rows])
        b=np.array([a[idx].min(0) for idx in groups.values()])
        arr[arm]=(a[:,-1],b[:,-1])
        results[arm]=dict(qm=(100*a.mean(0)).tolist(),im=(100*b.mean(0)).tolist(),coverage=100*sum(any(r['coverage'][arm]) for r in rows)/len(rows),qm_n=int(a[:,2].sum()),im_n=int(b[:,2].sum()))
    for arm in (six,'seven'):
        q=arr[pub][0]-arr[arm][0]
        d=arr[pub][1]-arr[arm][1]
        results['vs_'+arm]=dict(qm=paired(q,sizes),im=paired(d,[1]*len(sizes)),changed_dialogues={k:int(x) for k,x in zip(groups,d) if x})
    return results,arr[pub],sizes

def render():
    report={}
    lines=['# e552 · e548b 跨规模开发集复核','',
    '六条私有链按各自预测历史运行。仅在追问的前两个非空执行簇各获至少两票且票差不超过一时，调用同规模的公共 P7。沿用 e548b 的条件与执行摘要、公共提交、3＋1 示例、修复、选择和最终提交保护。P7 参与选择，下一轮只读保护后实际提交的 SQL。','',
    'SParC 含 422 段、1,203 轮，CoSQL 含 293 段、1,007 轮。下表按最终提交计分，覆盖率为候选池至少一条通过 TS 的轮次占比。','',
    '| 数据集 | 模型 | QM-EM | QM-EX | QM-TS | IM-EM | IM-EX | IM-TS | 覆盖率 | P7 次数 | 平均调用 |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    controls=['| 数据集 | 模型 | 对照 | 对照 QM / IM | 轮赢 / 输 | ΔQM [95% CI] | 段赢 / 输 | ΔIM [95% CI] |','|---|---|---|---:|---:|---:|---:|---:|']
    costs=['| 数据集 | 模型 | 有效 P7 请求 | 输入 token | 输出 token | 达到长度上限 | 实际补跑请求 |','|---|---|---:|---:|---:|---:|---:|']
    def effect(z):
        return f"{z['pp']:+.2f} [{z['ci95'][0]:.2f}, {z['ci95'][1]:.2f}]"
    for ds,name in [('sparc','SParC'),('cosql','CoSQL')]:
        report[ds]={'private_runs_8b':audit8(ds)}
        data={m:evaluate(ds,m) for m in ('4','8','14')}
        for m,(r,arr,sizes) in data.items():
            report[ds][m]=r
            v=r['pub'+m]
            u=r['p7']
            n=len(list((H/'requests'/f'Qwen3-{m}B'/ds).glob('*.json')))
            r['new_cache_files']=n
            costs.append(f"| {name} | {m}B | {r['sites']} | {u['prompt_tokens']} | {u['completion_tokens']} | {u.get('length',0)} | {n} |")
            scores=' | '.join(f'{x:.2f}' for x in [*v['qm'],*v['im'],v['coverage']])
            lines.append(f"| {name} | Qwen3-{m}B | {scores} | {r['sites']} | {r['avg']:.3f} |")
            for arm,label in [('six'+m,'六独立'),('seven','七独立'),('pub8','8B 按需')]:
                if arm=='pub8':
                    if m=='8':continue
                    base,b,bs=data['8']
                    assert sizes==bs
                    r['vs_pub8']=dict(qm=paired(arr[0]-b[0],sizes),im=paired(arr[1]-b[1],[1]*len(sizes)))
                else:base=r
                x=r['vs_'+arm]
                q,i=x['qm'],x['im']
                controls.append(f"| {name} | {m}B | {label} | {base[arm]['qm'][2]:.2f} / {base[arm]['im'][2]:.2f} | {q['w']} / {q['l']} | {effect(q)} | {i['w']} / {i['l']} | {effect(i)} |")
    lines+=['','## 配对 TS 变化','', '差值按未舍入成绩计算，单位为百分点。按对话有放回配对重采样 10,000 次，区间取 2.5% 与 97.5% 分位数。六独立对照测量按需共享仲裁整体的增量，七独立对照比较常驻与按需部署。开发集曾参与方案迭代，区间仅作描述。','',*controls,'','## 请求审计','',*costs,'',
    '平均调用按 6＋有效 P7 次数 / 轮数计算。P2 使用单请求规划。token 只统计最终轨迹中的 P7，保留长度截断和失败候选。补跑请求按新模型缓存文件统计，包含公共历史变化后作废的请求。8B 直接核对旧缓存。不能用逻辑调用节省比例推断总 token 或端到端时延。','',
    '8B 的 P1–P6 逐条核对原生轨迹，P7 从原请求重建指纹、解析响应并与 e548b 对齐。4B、14B 的 P1–P6 复用 e473 同规模私有预测，每个规模重建触发位置和候选证据，并用本规模模型在线生成 P7。分批执行时，若上一轮最终提交变化，仅重算受影响的请求，直到每条公共输入与最终轨迹一致。七独立分数读取 e473 提交保护后的逐轮记录。','',
    '复现时从仓库根目录执行下列命令。队列要求本机两路空闲的指定 8B 服务，完成后恢复。已有验证标记时跳过已完成的生成。','',
    '```sh','. src/experiments/e552_scale/env.sh','python "$p/score.py" all 0','python "$p/public.py" 8 sparc 0','python "$p/public.py" 8 cosql 0','python "$p/queue552.py"','python "$p/report.py"','python "$p/verify.py"','```']
    (H/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (H/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':render()
