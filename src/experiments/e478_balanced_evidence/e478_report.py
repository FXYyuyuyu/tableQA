"""Render completed matched evidence comparisons and voting cases."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
DATASETS=('sparc','cosql')
KEYS=('balanced-control','current-control','balanced-current','niches-control','control-archive','balanced-archive','reference_only-control')
ARMS=('archive','control','current','balanced','niches','reference_only')


def read(path):
    return json.loads(path.read_text())


def render():
    results={ds:read(HERE/f'report_{ds}.json') for ds in DATASETS}
    lines=['# e478 两波条件证据的实际提交','',
           '训练镜像的完整自然两轮对话。首轮及第一波共同，弱票差追问的 P2/P4 同端口、同模板、每槽一次生成。'
           '主结果由冻结七链选择直接产生。TS 使用训练镜像固定套件。','',
           '| 数据集 | 方法 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX | 正确覆盖 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    order=('QM-em','QM-ts','QM-ex','IM-em','IM-ts','IM-ex')
    for ds,r in results.items():
        for a in ARMS:
            d=r['arms'][a]
            vals=[f"{d['final'][k]:.2f}" for k in order]
            lines.append('| '+' | '.join([ds,a,*vals,f"{d['covered']}/{r['turns']}"])+' |')
    lines+=['','| 数据集 | 对照 | 追问改对/改错 | 整段改对/改错 | 整段差值 95% 区间（百分点） | 覆盖增/损 | 从错误票领先改对 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for ds,r in results.items():
        pair=lambda v:'/'.join(map(str,v))
        for a in KEYS:
            x=r['contrasts'][a]
            c=x['ci'][5]
            lines.append('| '+' | '.join([ds,a,pair(x['followup_ts']),pair(x['metrics']['IM-ts']),
                f'[{c[0]:.2f}, {c[1]:.2f}]',pair(x['coverage']),str(x['gains_after_wrong_plurality'])])+' |')
    lines+=['','区间以数据库为单位配对重采样。若少量对话发生变化，区间可退化。'
             '最后一列要求对照已有正确候选，且一个完全错误的执行簇票数高于最强的含正确候选执行簇。','']
    for ds,r in results.items():
        calls=r['calls']['balanced']
        lines.append(f"- {ds} 共 {r['dialogues']} 段、{r['turns']} 轮，触发 {r['triggers']} 个追问。"
                     f"主臂重新生成 {calls['new_calls']} 个槽输出。按逻辑配置为 {calls['theoretical_slots']} 个槽。"
                     f"共同旧轨迹额外回退 {r['historical_retry_calls']['common']} 次。")
        rows=read(HERE/f'paired_{ds}.json')
        for right in ('balanced','niches'):
            left='control'
            for row in rows:
                if row['labels'][left]['ts']==row['labels'][right]['ts']:
                    continue
                old,new=(row['support'][arm] for arm in (left,right))
                tag='改对' if row['labels'][right]['ts'] else '改错'
                lines.append(f"  - {right} 对话 {row['did']} 第 {row['tid']+1} 轮 ({row['db']}) {tag}。"
                             f"含正确候选的最高票从 {old['correct_peak']} 到 {new['correct_peak']}，"
                             f"全错簇的最高票从 {old['wrong_peak']} 到 {new['wrong_peak']}。")
    lines+=['','current 与 balanced 相比只缺前一轮公共执行证据。niches 给两个槽不同的单份当前解释。'
             '结果使用 [SParC 逐例与指标](report_sparc.json) 及 [CoSQL 逐例与指标](report_cosql.json) 复算。']
    paths={ds:HERE/f'reference_report_{ds}.json' for ds in DATASETS}
    if all(p.is_file() for p in paths.values()):
        lines+=['','## 完整训练镜像的首次显式回指','',
                '每段最多注入一次。命中后，两个接收槽从该轮一直重新生成到末轮，各自提交自己的预测历史。'
                '其他五槽与未命中对话共用已有轨迹。使用相同选择器。','',
                '| 数据集 | 完整分母 | 注入对话 | 每臂重生成槽次 | 对照 | 追问改对/改错 | 整段改对/改错 | 覆盖增/损 |',
                '|---|---:|---:|---:|---|---:|---:|---:|']
        for ds,f in paths.items():
            d=read(f)
            for contrast in ('current-control','balanced-current','balanced-control'):
                x=d['comparisons'][contrast]
                lines.append('| '+' | '.join([ds,f"{d['dialogues']} 段 / {d['turns']} 轮",str(d['exposed']),
                    str(d['decoded_per_arm']),contrast,pair(x['followup_ts']),pair(x['metrics']['IM-ts']),
                    pair(x['coverage'])])+' |')
        lines+=['','完整镜像的绝对分数和逐次翻票见 [SParC](reference_report_sparc.json) 与 [CoSQL](reference_report_cosql.json)。']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    render()
