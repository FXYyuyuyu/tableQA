"""Compare frozen seven-slot e422 and seven independent P1 samples on Llama."""
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e396_dev_history'))
from summarize import counts, difference


def main():
    report = {}
    for ds in ('sparc','cosql'):
        records = []
        for arm in ('llama','llama_sc7'):
            rows = json.loads((HERE/f'paired_{arm}_{ds}.json').read_text())
            ident = [(r['did'],r['tid'],r['db']) for r in rows]
            if records:
                assert ident == identifiers
            identifiers = ident
            records.append(rows)
        full, ids = counts(records[0], 'llama')
        sampled, other = counts(records[1], 'llama_sc7')
        assert ids == other
        report[ds] = dict(dialogue=difference(full,sampled,[did for did,db in ids]),
                          database=difference(full,sampled,[db for did,db in ids]))
    (HERE/'llama_matched_budget.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
