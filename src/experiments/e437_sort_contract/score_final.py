from collections import Counter
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e436_display_history'))
from score_display import di,prepare,comparison,transfer,trial


def main():
    trial.SETDIRS.extend([EXPS/'e436_display_history/suite_extra',HERE/'suite_extra'])
    missing={p['db'] for ds in ('sparc','cosql') for p in di.read(HERE/f'panel_{ds}.json') if not trial.fixtures(p['db'])}
    if missing:
        subprocess.run([sys.executable,str(EXPS/'e278_train_testsuite/gen.py'),'train','40',str(HERE/'suite_extra'),','.join(sorted(missing))],check=True)
        trial.fixtures.cache_clear()
    results={}
    for ds in ('sparc','cosql'):
        pool=prepare(ds,HERE,'pool')
        final=prepare(ds,HERE,'mirror')
        candidates=di.read(HERE/f'candidates_{ds}.json')
        detailed=[]
        for r in pool:
            cands=r['info'].get('candidate_sql')
            if cands:
                flags={}
                for arm,sqls in cands.items():
                    flags[arm]=[trial.labels(('train',ds,r['db'],s,r['gold']))[1]['ts'] for s in sqls]
                detailed.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],
                                     candidates=cands,flags=flags,selected=r['choices'],labels=r['labels']))
        def packet(rows,arm):
            return dict(changed_submissions=sum(r['choices'][arm]!=r['choices']['base'] for r in rows),
                        **comparison(rows,arm,'base'))
        panel=di.read(HERE/f'panel_{ds}.json')
        fresh=transfer(ds,HERE) if panel else dict(dialogues=0,turns=0,databases=0,unique_requests=0,
                                                  estimate=None,reason='no eligible dialogue in the held-out databases')
        results[ds]=dict(total_slots=sum(candidates['reasons'].values()),slot_counts=candidates['reasons'],
                         slot_changes=candidates['changes'],detail=detailed,
                         gain_coverage=sum(any(r['flags']['pool']) and not any(r['flags']['base']) for r in detailed),
                         lose_coverage=sum(any(r['flags']['base']) and not any(r['flags']['pool']) for r in detailed),
                         seven=packet(pool,'pool'),terminal=packet(final,'history'),transfer=fresh)
        print(ds,results[ds]['seven']['counts'],fresh.get('counts'),flush=True)
    di.write(HERE/'report.json',results)


if __name__=='__main__':
    main()
