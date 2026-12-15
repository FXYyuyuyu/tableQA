"""Report paired IM, causal trigger timing, costs, and same-panel archived baselines."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def ratio(values):
    return '/'.join(map(str,values))

def archive_scores(ds,ids):
    rows=read(HERE.parent/f'e523_compact_roster/rows_full_{ds}.json')
    rows=[r for r in rows if r['did'] in ids]
    vals={}
    for arm in ('P167','seven'):
        failed={r['did'] for r in rows if not r['arms'][arm]['label']['ts']}
        vals[arm]=(sum(r['arms'][arm]['label']['ts'] for r in rows),len(ids)-len(failed))
    return vals

def run():
    lines=['# 四链关系与运算状态的在线配对实验','',
           '| 面板 | 数据 | 段／轮 | 独立 QM／IM | 单事实 QM／IM | 带依赖 QM／IM | 带依赖对独立 QM 赢／输 | 带依赖对独立 IM 赢／输 | 带依赖对单事实 IM 赢／输 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    detail=[]
    for name,folder in [('新库',HERE),('富集',HERE/'enriched'),('新库加严',HERE/'grounded'),('富集加严',HERE/'enriched/grounded')]:
        for ds in ('sparc','cosql'):
            path=folder/f'complete_{ds}.json'
            if not path.exists():
                continue
            result=read(path)
            info=result['scores']
            totals=[ratio((info[arm]['QM'],info[arm]['IM'])) for arm in ('independent','fact','structured')]
            vs_control=result['comparisons']['structured-independent']
            vs_fact=result['comparisons']['structured-fact']
            lines.append('| '+' | '.join([name,ds,ratio((result['dialogues'],result['turns'])),*totals,
                         ratio(vs_control['QM']),ratio(vs_control['IM']),ratio(vs_fact['IM'])])+' |')
            d=result['diagnostic']
            receivers={k:v.get('message_turns',0) for k,v in result['receivers'].items()}
            costs=ratio(info[arm]['prompt_tokens']+info[arm]['completion_tokens']
                        for arm in ('independent','fact','structured'))
            detail.append(f"| {name} | {ds} | {d.get('first_wrong_is_turn0',0)}/{d.get('failed_dialogues',0)} | "
                f"{d.get('first_edge_no_later_than_first_error',0)} | {d.get('possible_message_turns',0)} | "
                f"{receivers.get('fact',0)}/{receivers.get('structured',0)} | "
                f"{d.get('all_correct_with_rejected_conflict',0)} | {costs} |")
    lines.extend(['','| 面板 | 数据 | 首轮即错／独立失败段 | 首错前或当轮可共享的失败段 | 独立轨迹可触发轮 | 单事实／带依赖实际消息轮 | 原本全对且存在被拦下冲突的段 | 三臂总 token |',
                         '|---|---|---:|---:|---:|---:|---:|---:|',*detail])
    lines.extend(['','同样对话上的历史归档，以下为 QM／IM 正确数。不同提示与链设计共享同一数据集和评分口径。','',
                  '| 面板 | 数据 | 历史三链 | 历史七链 |','|---|---|---:|---:|'])
    for name,panel in [('新库',HERE),('富集',HERE/'enriched')]:
        for ds in ('sparc','cosql'):
            ref=archive_scores(ds,set(read(panel/f'plan_{ds}.json')))
            lines.append(f'| {name} | {ds} | {ratio(ref["P167"])} | {ratio(ref["seven"])} |')
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    run()
