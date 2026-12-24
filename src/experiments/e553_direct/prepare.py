from pathlib import Path
import sys
H=Path(__file__).resolve().parent
E=H.parent
A=E/'e548b_public_context'
src=(A/'eval3/expanded_evaluator.txt').read_text().split('def init_worker')[0].replace("return rows\n","return rows,r4\n")
exec(src)
import sel as S
for ds in ('sparc','cosql'):
    rows=json.loads((E/f'e273_select_train/cache_dev_e335ng_{ds[0]}.json').read_text())
    S.set_ctx(rows)
    formal,r4=formal_candidates(ds,rows,S)
    pickle.dump((formal,r4),open(H/f'{ds}.pkl','wb'))
    print(ds,len(formal),len(r4))
