"""Create the paired report and expose attribution and compute cost separately."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def pair(seq):
    return '/'.join(map(str,seq))
def wl(row):
    return pair([row.get('win',0),row.get('loss',0)])
def metric(totals,arm):
    return pair(totals[arm][f] for f in ('QM','IM','coverage'))

def main():
    lines=['# 同前缀跨链历史分支实验','',
           '| 面板 | 数据 | 段／轮 | 触发段 | A QM／IM／覆盖 | B QM／IM／覆盖 | C QM／IM／覆盖 | D QM／IM／覆盖 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    pairs=['','| 面板 | 数据 | 对照 | QM 赢／输 | 覆盖新增／丢失 | IM 赢／输 | ΔIM 95% 区间（pp） |',
           '|---|---|---|---:|---:|---:|---:|']
    follow=['','| 面板 | 数据 | 对照 | 接收槽首次赢／输 | 改对时 A 已对 | 首次提交赢／输 | 整段赢／输 |',
            '|---|---|---|---:|---:|---:|---:|']
    cost=['','| 面板 | 数据 | 方案 | 逻辑调用量 | 原三链输入（日志） | 原三链输出（重分词） | 分支输入（usage） | 分支输出（usage） |',
          '|---|---|---|---:|---:|---:|---:|---:|']
    diag=['','| 面板 | 数据 | A 失败段 | 首轮已有错 | 首错之前或当轮触发的失败段 | 触发太晚的段 |',
          '|---|---|---:|---:|---:|---:|']
    for panel,label in [('pilot','指定供体'),('confirm','自然确认')]:
        for ds in ('sparc','cosql'):
            file=HERE/f'{panel}_scores'/f'{ds}.json'
            if not file.exists():continue
            r=read(file)
            reach=r['reach']
            lines.append('| '+' | '.join([label,ds,pair([r['dialogues'],r['turns']]),str(reach.get('exposed',0)),
                                         *[metric(r['totals'],a) for a in 'ABCD']])+' |')
            for tag,q in r['comparisons'].items():
                if tag not in ('C-B','C-A','C-D','D-B','B-A','C_check-B_check','C_check-A','C_check-D_check'):
                    continue
                pairs.append('| '+' | '.join([label,ds,tag,wl(q['QM']),
                    pair(q['QM'].get(k,0) for k in ('cover_gain','cover_loss')),wl(q['IM']),
                    '['+', '.join(f'{v:+.2f}' for v in q['interval_pp']['IM'])+']'])+' |')
            for kind,q in r['first'].items():
                follow.append('| '+' | '.join([label,ds,kind,
                    pair(q.get(k,0) for k in ('receiver_win','receiver_loss')),str(q['receiver_win_A_already_correct']),
                    pair(q.get(k,0) for k in ('submission_win','submission_loss')),
                    pair(q.get(k,0) for k in ('dialogue_win','dialogue_loss'))])+' |')
            diag.append('| '+' | '.join([label,ds,*map(str,[reach.get(k,0) for k in ('baseline_failed','failed_first_on_initial_turn',
                         'possible_before_or_at_first_failure','exposed_after_first_failure')])])+' |')
            core=r['budget']['core']
            for a in 'ABCD':
                extra=r['budget']['extra'].get(a,{})
                cost.append('| '+' | '.join([label,ds,a,*map(str,[core['calls']+extra.get('extra_calls',0),
                    core['prompt_logged'],core['completion_retokenized'],extra.get('extra_prompt_tokens',0),
                    extra.get('extra_completion_tokens',0)])])+' |')
    audit=['','| 数据 | e395 sql_prev IM 赢／输 | 首次正翻轮原池已有正确解 | 首次负翻仍保有正确解 | 正翻正确结果簇票数上升 | 可见供体结构转移 正／负 |',
           '|---|---:|---:|---:|---:|---:|']
    for ds in ('sparc','cosql'):
        d=read(HERE/f'audit_{ds}.json')
        wins=sum(f['win'] for f in d['flips'])
        win,loss=(d['counts'][k] for k in ('win','loss'))
        audit.append('| '+' | '.join([ds,pair([wins,len(d['flips'])-wins]),str(win['pool_had_answer_both']),
                     str(loss['pool_had_answer_both']),str(win['correct_result_votes_increased']),
                     pair(q['changed_literal_scope_or_binding_observed'] for q in (win,loss))])+' |')
    lines.extend(diag+pairs+follow+cost+audit)
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
