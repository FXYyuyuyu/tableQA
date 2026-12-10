"""Summarize redesigned paths and both marginal sharing effects."""
from collections import Counter
from pathlib import Path
import json
import os

HERE=Path(__file__).resolve().parent
if os.getenv('FALLBACK_EDIT')=='1':
    HERE=HERE/'dispatch'
elif os.getenv('AXIS_WITNESS')=='1':
    HERE=HERE/'axes'
read=lambda p:json.loads(p.read_text())

lines=['# e531 重构三链配对实验','',
       '两套训练镜像各抽 24 段至少三轮的对话。原生参照与新方法使用相同的对话、冻结选择器和标签。每组每轮有三次逻辑调用。模型完全相同的请求复用响应。','']
names={'native_three':'原生三链独立','reference_seven':'正式独立参考','roles':'重构三链独立','own':'重构三链与当轮消息','peer':'重构三链与当轮及跨轮消息'}
pairs={'roles-native_three':'重构私有减原生三链','own-roles':'同轮消息减重构私有','peer-own':'跨轮消息减同轮消息'}
for ds in ('sparc','cosql'):
    r=read(HERE/f'report_{ds}_partial24.json')
    rows=read(HERE/f'rows_{ds}_partial24.json')
    assert r['dialogues']==24 and len(rows)==r['turns']
    traces={p.stem:read(p) for p in (HERE/'rollouts'/ds).glob('*.json')}
    if set(traces)!=set(read(HERE/f'plan_{ds}.json')):
        raise RuntimeError('Generation and score panels differ')
    stages=Counter()
    for row in rows:
        recorded=traces[row['did']][row['tid']]
        assert all(recorded[a][:2]==recorded['roles'][:2] for a in ('own','peer'))
        sources=[msg['source'] for msg in recorded['peer'][2]['borrowed']]
        stages['cross_from_planner']+=0 in sources
        stages['cross_from_editor']+=1 in sources
        active=bool(recorded['own'][2]['own'])
        stages['same_turn']+=active
        if active:
            baseline=row['arms']['roles']
            stages['both_donors_wrong']+=not any(baseline['ok'][:2])
            stages['baseline_right']+=baseline['label']['ts']
            stages['baseline_wrong_with_solution']+=not baseline['label']['ts'] and any(baseline['ok'])
        for candidate,control,prefix,trigger in [('own','roles','current',active),('peer','own','previous',bool(sources))]:
            a=row['arms'][candidate]['label']['ts']
            b=row['arms'][control]['label']['ts']
            if a!=b:
                stages[(prefix,'direct' if trigger else 'without_message','win' if a else 'loss')]+=1
        stages['cross_turn']+=bool(sources)
        stages['followup']+=row['tid']>0
    lines += [f'## {ds}','',f"{r['dialogues']} 段、{r['turns']} 轮。同轮消息 {stages['same_turn']}/{stages['followup']} 个追问，额外跨轮消息 {stages['cross_turn']}/{stages['followup']}。跨轮消息中规划链参与 {stages['cross_from_planner']} 轮，编辑链参与 {stages['cross_from_editor']} 轮。实际缓存 {r['unique_requests']} 个不同请求。",'',
              '| 方法 | QM-TS | IM-TS | 池内覆盖 | 同错同簇链对 |','|---|---:|---:|---:|---:|']
    for arm,name in names.items():
        s=r['scores'][arm]
        totals=[f"{s[k]}/{n} ({100*s[k]/n:.2f}%)" for k,n in [('qm_ts',r['turns']),('im_ts',r['dialogues']),('coverage',r['turns'])]]
        lines.append('| '+' | '.join([name,*totals,str(s.get('wrong_pairs','—'))])+' |')
    lines += ['', '| 对照 | 逐轮赢/输 | 整段赢/输 | 覆盖增/损 | IM 95% CI (pp) |','|---|---:|---:|---:|---:|']
    for pair,name in pairs.items():
        result=r['comparisons'][pair]; c=result['counts']
        q=f"{c.get('qm_win',0)}/{c.get('qm_loss',0)}"
        im=f"{c['im_win']}/{c['im_loss']}"
        cover=f"{c['coverage_gain']}/{c['coverage_loss']}"
        lo,hi=result['im_ci_pp']
        lines.append(f"| {name} | {q} | {im} | {cover} | {lo:.2f} 至 {hi:.2f} |")
    lines+=['',f"发当轮消息时，两个供体均未通过 TS 为 {stages['both_donors_wrong']} 轮，重构独立臂已答对 {stages['baseline_right']} 轮，有解未选 {stages['baseline_wrong_with_solution']} 轮。"]
    for prefix,desc in [('current','当轮消息'),('previous','跨轮消息')]:
        direct='/'.join(str(stages[(prefix,'direct',outcome)]) for outcome in ('win','loss'))
        later='/'.join(str(stages[(prefix,'without_message',outcome)]) for outcome in ('win','loss'))
        lines+=['',f'{desc}的发送轮逐轮赢/输 {direct}，未发送轮赢/输 {later}。']
    for arm in ('roles','own','peer'):
        s=r['scores'][arm]
        n=r['turns']
        lines+=['',f"{names[arm]}的关系规划、编辑、自足改写各自正确 {s['P1_ts']}/{n}、{s['P6_ts']}/{n}、{s['P7_ts']}/{n}，独有正确覆盖 {s['P1_unique_ts']}、{s['P6_unique_ts']}、{s['P7_unique_ts']}。模型输入/输出 token 为 {s['prompt_tokens']:,}/{s['completion_tokens']:,}。"]
    lines+=['']
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
