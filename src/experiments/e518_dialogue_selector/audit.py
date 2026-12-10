"""Verify the formal baseline and count eligible repairs before interpreting gains."""
import json
from score518 import H, load, partition


def main():
    from evidence import explicit_request
    rows = load()
    stats = []
    for split in ('fit','cal','dev'):
        for ds in ('sparc','cosql'):
            subset = [r for r in rows if partition(r)==split and r['ds']==ds]
            if split=='dev':
                official = json.loads(next(H.parent.glob(f'e429*/paired_{ds}.json')).read_text())
                assert len(official)==len(subset)
                for src,r in zip(official,subset):
                    full = src['arms']['full']
                    assert (src['did'],src['tid'],src['db'],full['sql'],full['final']['ts'])==(
                        r['did'],r['tid'],r['db'],r['sql'],r['base'])
            for mode in ('lora','nl'):
                active = [r for r in subset if r.get('execution_available') and (mode=='lora' or (r['nl'] and explicit_request(r)))]
                stats.append(dict(split=split,ds=ds,mode=mode,total=len(subset),eligible=len(active),
                                  repair=sum(not r['base'] and r['alt'] for r in active),
                                  harm=sum(r['base'] and not r['alt'] for r in active)))
    (H/'audit.json').write_text(json.dumps(stats,indent=1))


if __name__=='__main__':
    main()
