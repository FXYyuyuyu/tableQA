"""Paired results and exposure to a causal three-call disagreement gate."""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())


def report(ds):
    count = len(list((HERE/'rollouts'/ds).glob('*.json')))
    result = read(HERE/f'report_{ds}_partial{count}.json')
    rows = read(HERE/f'rows_{ds}_partial{count}.json')
    audit = read(HERE/f'disagreement_{ds}.json')
    assert not result['full_mirror'] and result['dialogues'] == count
    indexed = {(r['did'],r['tid']):r for r in rows}
    hits = {(r['did'],r['tid']) for r in audit['hits']}
    dlg = defaultdict(list)
    for r in rows:
        dlg[r['did']].append(r)
    at_risk = possible = static_im = missed = 0
    for key in hits:
        a = indexed[key]['arms']['own']
        at_risk += a['label']['ts']
        possible += not a['label']['ts'] and any(a['ok'])
        missed += not any(a['ok'])
    for turns in dlg.values():
        wrong = {(r['did'],r['tid']) for r in turns if not r['arms']['own']['label']['ts']}
        static_im += bool(wrong) and wrong <= hits
    print(ds,count,len(rows),'gate',at_risk,possible,missed,'IM static max',static_im)
    out = [f'## {ds}', '',f'{count} 段，{len(rows)} 轮。','',
           '| 臂 | QM-EM | IM-EM | QM-EX | IM-EX | QM-TS | IM-TS | TS 覆盖 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ['native_three','reference_seven','roles','own','peer']:
        s = result['scores'][arm]
        metrics = [f'{100*s[k]/(count if k.startswith("im") else len(rows)):.2f}' for k in
                   ['qm_em','im_em','qm_ex','im_ex','qm_ts','im_ts','coverage']]
        out.append('| '+' | '.join([arm,*metrics])+' |')
    out += ['', '| 对照 | 逐轮赢/输 | 整段赢/输 | QM 95% 区间 (pp) | IM 95% 区间 (pp) |',
            '|---|---:|---:|---:|---:|']
    for k,v in result['comparisons'].items():
        c = v['counts']
        pair = lambda p: f'{c.get(p+"_win",0)}/{c.get(p+"_loss",0)}'
        ci = lambda p: ' 至 '.join(f'{x:.2f}' for x in v[p+'_ci_pp'])
        out.append('| '+' | '.join([k,pair('qm'),pair('im'),ci('qm'),ci('im')])+' |')
    a = audit['stats']
    out += ['',f"两供体在 {a['followups']} 个追问中有 {a['visible_split']} 次原库分歧，"
            f"其中 {a['with_field_role_difference']} 次出现物理字段角色差异，{len(hits)} 次有同伴上轮独有的相关字段角色。"
            f"这 {len(hits)} 次中，own 原已答对 {at_risk} 轮，池有解未提交 {possible} 轮，池缺解 {missed} 轮。"
            f"固定其余提交时，把门内所有错误改对至多救回 {static_im} 段。", '']
    return out


if __name__ == '__main__':
    lines = ['# e526 停机时配对验收','',
             '所有分数使用停机前落盘的完整对话及同一冻结选择器。对话按运行完成状态进入，区间按对话重采样。'
             '旧 peer 一栏只用已缓存候选。分歧计数取生成端原始 SQL，评分取修复后的提交。','']
    for dataset in ('sparc','cosql'):
        lines.extend(report(dataset))
    (HERE/'HALF_RESULTS.md').write_text('\n'.join(lines)+'\n')
