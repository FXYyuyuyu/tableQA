"""Describe where seven candidates gain or lose over the same backbone's P1."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    lines = ['# 跨基座的首轮与追问对照', '',
             '七链与同基座 P1 在完全相同的问题上配对。改对与改错均按 TS 计数。池内漏选指至少一条修复后候选通过 TS、最终提交未通过。覆盖率与提交准确率分别在选择前、提交后计算。', '',
             '| 基座 | 数据集 | 轮次 | 问题数 | 七链改对 / 改错 | P1 QM-TS | 七链 QM-TS | 覆盖率 | 池内漏选 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    costs = []
    for report in sorted(HERE.glob('report_*.json')):
        model = report.stem.removeprefix('report_')
        if model == 'llama_sc7':
            continue
        for dataset, result in json.loads(report.read_text()).items():
            records = json.loads((HERE / f'paired_{model}_{dataset}.json').read_text())
            assert len(records) == result['turn_count']
            for first in [True, False]:
                sample = [r['arms'] for r in records if (r['tid'] == 0) == first]
                full = [a[model]['final']['ts'] for a in sample]
                p1 = [a[model+'_p1']['final']['ts'] for a in sample]
                covered = [bool(a[model]['support']) for a in sample]
                wins = sum(x and not y for x,y in zip(full,p1))
                losses = sum(y and not x for x,y in zip(full,p1))
                miss = sum(x and not y for x,y in zip(covered,full))
                n = len(sample)
                stage = '首轮' if first else '追问'
                lines.append(f'| {model} | {dataset} | {stage} | {n} | {wins} / {losses} | {100*sum(p1)/n:.2f} | {100*sum(full)/n:.2f} | {100*sum(covered)/n:.2f} | {miss} |')
            g = result['generation']
            costs.append(f"| {model} | {dataset} | {g['requests']} | {g['completion_tokens']/len(records):.1f} | {g.get('length_finish',0)} |")
    lines.extend(['', '每问题生成开销包括七链的全部请求，同一问题可能触发多次请求。达到生成上限按服务返回的 finish reason 统计。', '',
                  '| 基座 | 数据集 | 总请求数 | 平均输出 token / 问题 | 达到生成上限的请求数 |', '|---|---|---:|---:|---:|', *costs])
    (HERE / 'TURN_ANALYSIS.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    build()
