"""Rebuild the results table and database-paired uncertainty from saved decisions."""
from collections import defaultdict
import json
import random
from score518 import H, load


def paired_interval(rows, flips, ds):
    db = defaultdict(list)
    for i,r in enumerate(rows):
        if r['split']=='dev' and r['ds']==ds:
            delta = int(r['alt'])-int(r['base']) if i in flips else 0
            db[r['db']].append(delta)
    stats = [(sum(vals),len(vals)) for vals in db.values()]
    rng = random.Random(518)
    samples = []
    for _ in range(10000):
        drawn = rng.choices(stats,k=len(stats))
        samples.append(100*sum(v for v,n in drawn)/sum(n for v,n in drawn))
    samples.sort()
    return samples[249],samples[9749]


def main():
    rows = load()
    lora = json.loads((H/'lora_results.json').read_text())
    nl = json.loads((H/'natural_results.json').read_text())
    table = [
        '| 选择器 | SParC 逐轮 修/误 | SParC 整段 修/误 | CoSQL 逐轮 修/误 | CoSQL 整段 修/误 |',
        '|---|---:|---:|---:|---:|'
    ]
    variants = [('4B 冻结，零阈值',lora['frozen']['uncalibrated']),('4B 冻结，校准',lora['frozen']['dev']),
                ('4B LoRA，零阈值',lora['lora']['uncalibrated']),('4B LoRA，校准',lora['lora']['dev']),
                ('4B LoRA，等代价校准敏感性分析',lora['lora']['equal_cost']['dev']),
                ('8B 回译，收紧实体门之前',nl['nl']['before_entity_screen']),
                ('8B 回译，收紧实体门',nl['nl']['metrics']),('8B 直接 SQL，相同门',nl['sql']['metrics']),
                ('8B 回译，收紧实体门且票差≤1',nl['nl']['margin_one'])]
    for label,v in variants:
        values = [label]
        for ds in ('sparc','cosql'):
            m = v[ds]
            values.extend([f"{m['fix']}/{m['harm']}",f"{m['im_fix']}/{m['im_harm']}"])
        table.append('| '+' | '.join(values)+' |')
    lines = ['## 全开发集配对 TS','',*table,'']
    for name in ('frozen','lora'):
        m = lora[name]
        lines.append(f"{name} 的训练库校准阈值为 {m['threshold']}，校准集修复 {m['cal']['fix']} 轮、误翻 {m['cal']['harm']} 轮。固定历史下，修复对相对误翻对的区分 AUC 在拟合、校准、开发集分别为 "
                     + ' / '.join(f"{m['auc'][p]:.3f}" for p in ('fit','cal','dev'))+'。')
        lines.append('')
    unit = lora['lora']['equal_cost']
    lines.extend([f"事后将校准目标改为修复与误翻等代价。所选阈值为 {unit['threshold']}，在校准库修复 {unit['cal']['fix']} 轮、误翻 {unit['cal']['harm']} 轮。", ''])
    for ds in ('sparc','cosql'):
        m = lora['lora']['dev'][ds]
        d = 100*(m['fix']-m['harm'])/m['turns']
        if not m['changes']:
            lines.extend([f'{ds} 校准 LoRA 全部保留原提交，逐轮及整段 TS 与正式提交一致。',''])
            continue
        lo,hi = paired_interval(rows,set(lora['lora']['flips']),ds)
        lines.append(f'{ds} 校准 LoRA 相对正式提交的 QM-TS 变化为 {d:+.2f} 个百分点，按数据库配对重采样 10,000 次的描述性 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。')
        lines.append('')
    doc = H/'RESULTS.md'
    methods = doc.read_text().split('\n## 全开发集配对 TS')[0].rstrip()
    doc.write_text(methods+'\n\n'+'\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
