"""Summarize the matched pilot and the exact marginal effect on the stopped sample."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'e526_specialized_trio'
read = lambda path: json.loads(path.read_text())

def report(ds):
    n = len({h['did'] for h in read(BASE/f'disagreement_{ds}.json')['hits']})
    r = read(HERE/f'report_{ds}_partial{n}.json')
    rows = read(HERE/f'rows_{ds}_partial{n}.json')
    scored = {(v['did'],v['tid']):v for v in rows}
    total = len(list((BASE/'rollouts'/ds).glob('*.json')))
    full = read(BASE/f'rows_{ds}_partial{total}.json')
    shadow = {(v['did'],v['tid']):v['arms']['own'] for v in full}
    assert all(shadow[key]['chosen']==v['arms']['roles']['chosen'] for key,v in scored.items())
    lines = [f'## {ds}', '', f'实际干预 {n} 段。其余 {total-n} 段的首个触发机会为空，三臂提交一致。','',
             '| 对照 | QM-TS 赢/输 | IM-TS 赢/输 | 池覆盖新增/丢失 |','|---|---:|---:|---:|']
    for key, name in [('own-roles','仅分歧提醒 − 旧 own'),('peer-own','同伴字段消息 − 仅分歧提醒')]:
        c = r['comparisons'][key]['counts']
        lines.append(f"| {name} | {c.get('qm_win',0)}/{c.get('qm_loss',0)} | {c['im_win']}/{c['im_loss']} | {c['coverage_gain']}/{c['coverage_loss']} |")
    by = {}
    for v in full:
        key = (v['did'],v['tid'])
        old = v['arms']['own']['label']['ts']
        new = scored[key]['arms']['peer']['label']['ts'] if key in scored else old
        by.setdefault(v['did'],[]).append((old,new))
    def pairs(seq):
        seq=list(seq)
        return f'{sum(b and not a for a,b in seq)}/{sum(a and not b for a,b in seq)}'
    turn=pairs(x for seq in by.values() for x in seq)
    dialog=pairs((all(a for a,b in seq),all(b for a,b in seq)) for seq in by.values())
    lines += ['',f'相对 e526 own，在整个停机样本的总政策效果为逐轮 {turn}、整段 {dialog}。','']
    return lines

if __name__=='__main__':
    lines=['# e527 当前执行分歧触发的上轮同伴字段消息','',
           '问句决定第三槽，另外两槽先生成。只在首个同时满足原库执行分歧、当轮物理字段角色差异、上轮存在接收方缺少的同伴字段角色的追问发送消息。'
           '两条供体轨迹使用同一批独立输出，接收链从首次分叉真实生成至段末。每臂每轮三次逻辑调用，未触发对话复用原始 own。'
           '同一门内比较两臂，均提醒当轮有分歧，处理臂另给一项同伴上轮使用的表、列和 SQL 子句。字段来源可核验，语义适用性仍由生成器判断。'
           '底层评分文件中 roles、own、peer 分别对应 e526 own、仅分歧提醒、分歧提醒加同伴字段。','']
    for ds in ('sparc','cosql'):
        lines.extend(report(ds))
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
