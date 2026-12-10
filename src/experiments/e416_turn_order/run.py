import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'e415_paired_scope'
sys.path.insert(0, str(SOURCE))
import trial
sys.path.insert(0, str(SOURCE))
import score


def run():
    (OUT/'answers').mkdir(exist_ok=True)
    trial.OUT = OUT
    score.OUT = OUT
    tasks = []
    for ds in trial.SETS:
        p = SOURCE/f'pairs_{ds}.json'
        trial.write(OUT/p.name, trial.read(p))
        pairs = trial.read(p)
        for i,j in sorted({tuple(e) for r in pairs for e in r['ends']}):
            for arm in ('direct','scope'):
                name = f'{ds}-{i}-{j}-{arm}'
                prev = trial.read(SOURCE/'answers'/(name+'.json'))
                prompt,user = prev['input']
                turns,sql = user.rsplit('\nPredicted SQL for preceding question:\n',1)
                prefix,current = turns.rsplit(f'\nUser {j+1}: ',1)
                tasks.append((name,prompt,prefix+'\nPredicted SQL for preceding question:\n'+sql+f'\nUser {j+1}: '+current))
    for src in (SOURCE/'answers').glob('*-masked-*.json'):
        dest = OUT/'answers'/src.name
        if not dest.exists():
            dest.symlink_to(src)
    with ThreadPoolExecutor(28) as pool:
        list(pool.map(trial.generate,tasks))
    score.main()
    report = trial.read(OUT/'report.json')
    for ds in trial.SETS:
        older = trial.read(SOURCE/f'scored_pairs_{ds}.json')
        newer = trial.read(OUT/f'scored_pairs_{ds}.json')
        for a,b in zip(older,newer):
            assert a['ends']==b['ends'] and a['db']==b['db']
        for kind in ('different','same'):
            for arm in ('direct','scope'):
                changes = [int(b['both_correct'][arm])-int(a['both_correct'][arm])
                           for a,b in zip(older,newer) if b['kind']==kind]
                report[ds][kind].setdefault('order_vs_e415',{})[arm] = dict(wins=changes.count(1),losses=changes.count(-1))
    report['usage']['new_calls'] = len(tasks)
    report['usage']['reused_masked_calls'] = report['usage']['calls']-len(tasks)
    trial.write(OUT/'report.json',report)


if __name__=='__main__':
    run()
