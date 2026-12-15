"""Build the research report from paired three-call and six-call output."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def pair(values):
    return '/'.join(map(str,values))
def wins(value):
    return pair([value.get('win',0),value.get('loss',0)])
def counts(data,keys):
    return pair(data.get(k,0) for k in keys)

def run():
    result=['# 三空间生产与消费的配对实验','',
            '| 数据 | 段／轮 | 原三链 QM／IM | 新独立 QM／IM | 跨轮 QM／IM | 同轮 QM／IM | 同轮+跨轮 QM／IM |',
            '|---|---:|---:|---:|---:|---:|---:|']
    metrics=['','| 数据 | 对照 | 接收槽赢／输 | 原池全错新增／覆盖丢失 | 最终 QM 赢／输 | 最终 IM 赢／输 | IM 95% 区间（pp） |',
             '|---|---|---:|---:|---:|---:|---:|']
    costs=['','| 数据 | 三调用臂 | 发消息轮 | 逻辑调用 | 输入／输出 token | 申报采纳数 | 可确认新增 E 字面绑定 |',
           '|---|---|---:|---:|---:|---:|---:|']
    roles=['','| 数据 | I 正确／独有 | E 正确／独有 | L 正确／独有 | 生产 I／E／L 单元 | 公共反例 |',
           '|---|---:|---:|---:|---:|---:|']
    for ds in ('sparc','cosql'):
        path=HERE/f'results_{ds}.json'
        if not path.exists():continue
        r=read(path)
        data=r['totals']
        result.append('| '+' | '.join([ds,pair([r['dialogues'],r['turns']]),
                *[counts(data[k],('QM','IM')) for k in ('native','private','history','current','hybrid')]])+' |')
        roles.append('| '+' | '.join([ds,*[counts(r['roles'],(x+'_correct',x+'_unique_correct')) for x in 'IEL'],
                     counts(r['roles'],('intent_units','instance_units','logic_units')),str(r['roles'].get('probes',0))])+' |')
        for name in ('private','history','current','hybrid'):
            t=r['trackers'].get(name,{})
            costs.append('| '+' | '.join([ds,name,str(t.get('trigger_turns',0)),str(data[name]['calls']),
                    counts(data[name],('prompt_tokens','completion_tokens')),str(t.get('accepted_ids',0)),
                    str(t.get('newly_realized_exact_instance_binding',0))])+' |')
            if name=='private':continue
            c=r['comparisons'][f'{name}-private']
            metrics.append('| '+' | '.join([ds,name+'−private',counts(t,('receiver_gain','receiver_loss')),
                       counts(c['QM'],('coverage_gain','coverage_loss')),wins(c['QM']),wins(c['IM']),
                       '['+', '.join(f'{v:+.2f}' for v in c['ci'][1])+']'])+' |')
    six=['','## 六调用同预算诊断','',
         '| 数据 | 段／轮 | 初始三调用 QM／IM | 私有修订 QM／IM | 同伴修订 QM／IM | 同伴对私有 QM 赢／输 | 同伴对私有 IM 赢／输 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for ds in ('sparc','cosql'):
        path=HERE/'six'/f'results_{ds}.json'
        if not path.exists():continue
        r=read(path)
        c=r['comparisons']['peer-own']
        six.append('| '+' | '.join([ds,pair([r['dialogues'],r['turns']]),
                  *[counts(r['totals'][k],('QM','IM')) for k in ('initial','own','peer')],wins(c['QM']),wins(c['IM'])])+' |')
    verified=['','## 仅发送可验证值绑定的事后复放','',
              '| 数据 | 实际发信轮 | 接收槽赢／输 | QM 赢／输 | IM 赢／输 | 独立／共享覆盖 |',
              '|---|---:|---:|---:|---:|---:|']
    for ds in ('sparc','cosql'):
        path=HERE/'verified'/f'results_{ds}.json'
        if not path.exists():
            continue
        r=read(path)
        t=r['trackers']['verified']
        c=r['comparisons']['verified-private']
        verified.append('| '+' | '.join([ds,str(t['trigger_turns']),counts(t,('receiver_gain','receiver_loss')),
                    wins(c['QM']),wins(c['IM']),pair(r['totals'][k]['coverage'] for k in ('private','verified'))])+' |')
    (HERE/'RESULTS.md').write_text('\n'.join(result+metrics+roles+costs+six+verified)+'\n')

if __name__=='__main__':
    run()
