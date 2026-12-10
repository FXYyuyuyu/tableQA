"""Replace the training-selected slot with one frozen Qwen3-8B sampling trajectory."""
import json
import os
from pathlib import Path
import shutil
import sys

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS / 'e396_dev_history'))
sys.argv = [sys.argv[0], 'sampling']
import evaluate as dev

original_inputs = dev.frozen_inputs
original_build = dev.build_tables
original_record = dev.record_results
MODES = ['sample_p1', 'copy_p1']


def inputs(ds, rows):
    saved = original_inputs(ds, rows)
    result = {mode: [] for mode in MODES}
    for row, original, samples in zip(rows, saved['reference7'], saved['sc7']):
        assert [c['raw'] for c in row['cands']] == list(original)
        for mode, replacement in zip(MODES, [samples[0], original[0]]):
            result[mode].append([original[0], replacement, *original[2:]])
    return result


def build(rows, formal, ds, selector, repair):
    result = original_build(rows, formal, ds, selector, repair)
    for mode in MODES:
        for target, source in zip(result[mode], (rows, formal)):
            for changed, original in zip(target, source):
                slots = original['cands'].copy()
                slots[1] = (dict(slots[0], slot=1) if mode == 'copy_p1'
                            else changed['cands'][1])
                changed['cands'] = slots
    return result


def record(report, data, work):
    original_record(report, data, work)
    report['protocol'] = 'e426_generation_budget'
    for ds, packet in data.items():
        path = dev.OUTPUT / f'paired_{ds}.json'
        paired = json.loads(path.read_text())
        for i, row in enumerate(paired):
            for mode, arm in row['arms'].items():
                arm['sql'] = packet['final'][mode][i]
        path.write_text(json.dumps(paired))


if __name__ == '__main__':
    dev.OUTPUT = OUT / 'evaluation'
    dev.OUTPUT.mkdir(exist_ok=True)
    dev.ARMS = MODES
    dev.frozen_inputs = inputs
    dev.build_tables = build
    dev.record_results = record
    os.environ.update(EXPERIMENT_OUT=str(dev.OUTPUT),
                      EXPERIMENT_MODES=','.join(['baseline', 'typed_select', *MODES]))
    cache = dev.OUTPUT / 'work_cache.pkl'
    if not cache.exists():
        shutil.copy2(EXPS / 'e396_dev_history/sampling/work_cache.pkl', cache)
    dev.run()
