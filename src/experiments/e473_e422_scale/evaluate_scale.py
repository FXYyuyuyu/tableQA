"""Score both new seven-chain pools through the unchanged e422 development stack."""
import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
SIZES = ('q4b', 'q14b')
if 'e396_dev_history' not in sys.path[0]:
    sys.path.insert(0, str(EXPS / 'e396_dev_history'))
REQUESTED = tuple(sys.argv[1:]) or SIZES
sys.argv = [sys.argv[0], 'scale']
import evaluate as frozen


def frozen_inputs(ds, rows):
    pools = {}
    for size in frozen.ARMS:
        expected_model = {'q4b': 'Qwen3-4B', 'q14b': 'Qwen3-14B'}[size]
        directory = HERE / size / ds
        manifest = frozen.read_manifest(directory.parent / f'manifest_{ds}.json')
        assert manifest['model'] == expected_model and manifest['parser'] == 'e363 legacy'
        candidates = []
        did = None
        for row in rows:
            if did != row['did']:
                did = row['did']
                traces = [frozen.read_manifest(directory / f'{did}-{slot}.json') for slot in range(7)]
                assert len({len(chain) for chain in traces}) == 1
            turn = [chain[row['tid']] for chain in traces]
            for slot, tr in enumerate(turn):
                assert (tr['dialog_id'], tr['turn_id'], tr['db_id'], tr['question'], tr['source_slot'], tr['model']) == (
                    did, row['tid'], row['db'], row['q'], slot, expected_model)
                assert 'gold' not in tr
            candidates.append([tr['pred_sql'] for tr in turn])
        pools[size] = candidates
    return pools


def main(sizes):
    assert sizes and all(s in SIZES for s in sizes)
    output = HERE / ('evaluation' + ('_' + sizes[0] if len(sizes) == 1 else ''))
    output.mkdir(exist_ok=True)
    with (output / 'evaluation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = output / 'status.json'
        if status.exists() and json.loads(status.read_text())['state'] == 'complete':
            return
        evaluate(sizes, output)


def evaluate(sizes, output):
    import os
    import shutil

    frozen.ARMS = list(sizes)
    frozen.OUTPUT = output
    frozen.read_manifest = lambda path: json.loads(path.read_text())
    frozen.frozen_inputs = frozen_inputs
    # The historical evaluator's callback looks up its export reader here.
    os.environ.update(EXPERIMENT_OUT=str(output), EXPERIMENT_MODES=','.join(['baseline', 'typed_select', *sizes]))
    cache = output / 'work_cache.pkl'
    if not cache.exists():
        previous = HERE / 'evaluation_q4b'
        done = previous / 'status.json'
        seed = previous / 'work_cache.pkl'
        if not done.exists() or json.loads(done.read_text())['state'] != 'complete':
            seed = frozen.HERE / 'scale' / 'work_cache.pkl'
        shutil.copy2(seed, cache)
    frozen.run()


if __name__ == '__main__':
    main(REQUESTED)
