"""Apply the e422 submission guard, verify all six metrics, and publish the scale table."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import sys

SINGLE = "--q4b" in sys.argv

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS / 'e429_final_system'))
from replay import ROOT, predictions, rows, scoring, stats, submit
from verify import evaluate
from mtsql.common import db_path

DATASETS = {'sparc': 'SParC', 'cosql': 'CoSQL'}
MODELS = {'q4b': 'Qwen3-4B', 'q8b': 'Qwen3-8B', 'q14b': 'Qwen3-14B'}
METRICS = ('em', 'ex', 'ts')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def summarize(records, arm):
    groups = defaultdict(list)
    for r in records:
        groups[r['did']].append(r['arms'][arm]['final'])
    return dict(
        qm={k.upper():sum(r['arms'][arm]['final'][k] for r in records)*100/len(records) for k in METRICS},
        im={k.upper():sum(all(v[k] for v in turns) for turns in groups.values())*100/len(groups) for k in METRICS},
        correct_turns=sum(r['arms'][arm]['final']['ts'] for r in records),
        correct_dialogues=sum(all(v['ts'] for v in turns) for turns in groups.values()),
        coverage=100*sum(r['arms'][arm]['support'] > 0 for r in records)/len(records),
        slot_mean=100*sum(r['arms'][arm]['support'] for r in records)/(7*len(records)),
    )


def render(rows):
    table = [
        '| 数据集 | 基座 | QM-EM | QM-EX | QM-TS | IM-EM | IM-EX | IM-TS | 候选覆盖率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for ds, label in DATASETS.items():
        for arm, model in MODELS.items():
            v = rows[ds]['arms'][arm]
            numbers = [*v['qm'].values(), *v['im'].values(), v['coverage']]
            table.append('| ' + ' | '.join([label, model, *(f'{x:.2f}' for x in numbers)]) + ' |')
    return table


def build(ds, targets=('q4b', 'q14b')):
    control = EXPS / 'e429_final_system'
    inputs = list(rows('dev', ds))
    ref = read(control / f'paired_{ds}.json')
    path = HERE / ('evaluation' if len(targets) == 2 else 'evaluation_' + targets[0])
    eval_rows = read(path / f'paired_{ds}.json')
    assert len(inputs) == len(ref) == len(eval_rows)
    exports = {arm:predictions(path / f'pred_{ds}_{arm}.sql', inputs) for arm in (*targets, 'typed_select')}
    reference = read(EXPS / 'e422_observed_exclusion' / f'paired_dev_{ds}.json')
    ledger = {arm:None for arm in exports}
    guarded = Counter()
    final = []
    jobs = set()
    for i, (t, old, raw) in enumerate(zip(inputs, ref, eval_rows)):
        identity = tuple(t[k] for k in ('did','tid','db'))
        assert all(tuple(v[k] for k in ('did','tid','db')) == identity for v in (old, raw))
        assert exports['typed_select'][i] == t['sql']
        r = dict(did=t['did'], tid=t['tid'], db=t['db'], arms={})
        original = old['arms']['full']
        for arm, preds in exports.items():
            if not t['tid']:
                ledger[arm] = None
            original_path = Path(db_path(ds, t['db']))
            sql, ledger[arm], why = submit(t['q'], preds[i], original_path, ledger[arm])
            if arm == 'typed_select':
                assert sql == original['sql'] == reference[i]['sql']
                assert raw['arms'][arm]['slots'] == original['slots']
                dest = 'q8b'
            else:
                dest = arm
            flags = raw['arms'][arm]['slots']
            r['arms'][dest] = dict(sql=sql, guard=why, slots=flags, support=sum(flags),
                                   before_guard=preds[i], pre_guard_label=raw['arms'][arm]['final'])
            guarded[dest] += sql != preds[i]
            jobs.add((ds, sql, t['gold'], t['db']))
        final.append(r)
    with ProcessPoolExecutor(8) as pool:
        labels = dict(pool.map(evaluate, sorted(jobs), chunksize=2))
    for t, record, old in zip(inputs, final, ref):
        for arm, value in record['arms'].items():
            value['final'] = labels[ds, value['sql'], t['gold'], t['db']]
            if value['sql'] == value['before_guard']:
                assert value['final'] == value['pre_guard_label'], (ds,t['did'],t['tid'],arm)
        assert record['arms']['q8b']['final'] == old['arms']['full']['final']

    dataset = dict(turns=len(final), dialogues=len({r['did'] for r in final}),
                   rescored_unique=len(jobs), arms={}, comparisons={})
    base, identities = stats.counts(final, 'q8b')
    for arm in MODELS:
        if arm != 'q8b' and arm not in targets:
            continue
        packet = summarize(final, arm)
        packet['submission_rewrites'] = guarded[arm]
        output = HERE / f'pred_{ds}_{arm}.sql'
        lines = []
        for r in final:
            if lines and r['tid'] == 0:
                lines.append('')
            lines.append(r['arms'][arm]['sql'])
        output.write_text('\n'.join(lines) + '\n')
        assert predictions(output, inputs) == [r['arms'][arm]['sql'] for r in final]
        packet['sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
        if arm == 'q8b':
            assert output.read_bytes() == (control / f'pred_{ds}.sql').read_bytes()
        else:
            traces = HERE / arm / ds
            request_counts = Counter()
            for file in traces.glob('*.json'):
                for tr in read(file):
                    record, = tr['requests']
                    request_counts['matched_archive' if record.get('reused_archive') else 'fresh'] += 1
            assert sum(request_counts.values()) == len(final) * 7
            packet['generation'] = request_counts
            a, ids = stats.counts(final, arm)
            assert ids == identities
            turns = Counter(int(r['arms'][arm]['final']['ts'])-int(r['arms']['q8b']['final']['ts']) for r in final)
            interact = Counter(a[:,3] - base[:,3])
            dataset['comparisons'][arm] = dict(turn_wins=turns[1], turn_losses=turns[-1],
                dialogue_wins=interact[1], dialogue_losses=interact[-1],
                dialogue_bootstrap=stats.difference(a,base,[did for did,_ in ids]),
                database_bootstrap=stats.difference(a,base,[db for _,db in ids]))
        dataset['arms'][arm] = packet
    prefix = '' if len(targets) == 2 else targets[0] + '_'
    (HERE / f'{prefix}paired_{ds}.json').write_text(json.dumps(final, ensure_ascii=False))
    print(ds, dataset['arms'], flush=True)
    return dataset


def main():
    out = {ds:build(ds) for ds in DATASETS}
    write(HERE / 'report.json', out)
    intro = ('两集均覆盖全部开发集。三个模型均使用 e422 的七条链与独立历史，'
             '采用归档旧解析器及冻结配置的取值策略，并以相同的选择、提交前排除检查和测试套件计分。'
             '8B 使用冻结主表的逐轮提交。4B 和 14B 从首轮重放各自轨迹，'
             '请求指纹相同且能复核归档回复时沿用该回复，其余请求重新生成。')
    text = ['# e422 跨规模结果', '', intro, '', *render(out), '',
            '以下为相对冻结 8B 的配对 TS 变化。区间为按对话配对重采样 10,000 次的 95% 百分位区间。', '',
            '| 数据集 | 基座 | QM-TS 差值 | IM-TS 差值 | 轮赢 / 输 | 段赢 / 输 |',
            '|---|---|---:|---:|---:|---:|']
    for ds, label in DATASETS.items():
        for arm, row in out[ds]['comparisons'].items():
            def estimate(metric):
                delta, lo, hi = row['dialogue_bootstrap'][metric]
                return f'{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]'
            text.append(f"| {label} | {MODELS[arm]} | {estimate('QM-TS')} | {estimate('IM-TS')} | "
                        f"{row['turn_wins']} / {row['turn_losses']} | {row['dialogue_wins']} / {row['dialogue_losses']} |")
    (HERE / 'RESULTS.md').write_text('\n'.join(text) + '\n')


if __name__ == '__main__':
    if SINGLE:
        write(HERE / 'q4b_verified.json', {ds:build(ds, ('q4b',)) for ds in DATASETS})
    else:
        with (HERE / 'report.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (HERE / 'RESULTS.md').exists():
                main()
