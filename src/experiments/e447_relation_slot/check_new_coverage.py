"""Recheck all newly covered cases against intact SQL, using the same training databases."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e434_field_roles'))
from score_experiments import trial
from bounded_match import compare_pair
from eval.exec_eval import postprocess

trial.SETDIRS.extend(HERE.parent/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))


def check(dbfiles, sql, gold):
    counts = {'equal': 0, 'different': 0, 'unknown': 0}
    for dbfile in dbfiles:
        result = compare_pair(dbfile,postprocess(sql),postprocess(gold),'order by' in gold.lower()) if sql else False
        counts['unknown' if result is None else 'equal' if result else 'different'] += 1
    return counts


if __name__ == '__main__':
    results = []
    for ds in ('sparc','cosql'):
        for row in trial.di.read(HERE/f'paired_{ds}.json'):
            a = 'relation_compact'
            if any(row['flags']['archive']) or not any(row['flags'][a]):
                continue
            db = row['db']
            paths = [HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),*trial.fixtures(db)]
            assert len(paths) == 41
            sqls = row['arms']['archive']['candidates']
            selected = row['arms']['archive']['sql']
            variant = row['arms'][a]['candidates'][1]
            outcomes = {s:check(paths,s,row['gold']) for s in set([*sqls,selected,variant])}
            results.append(dict(dataset=ds,did=row['did'],tid=row['tid'],db=db,q=row['q'],gold=row['gold'],
                                baseline=[outcomes[s] for s in sqls],selected=outcomes[selected],
                                replacement=outcomes[variant]))
    trial.di.write(HERE/'distinct_preserved.json',results)
