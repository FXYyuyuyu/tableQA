#!/usr/bin/env python3
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path.insert(0,str(R))
def main():
 freeze=json.loads((H/'blind_freeze.json').read_text())
 for n in ['blind_cases.json','blind_review.json']:assert hashlib.sha256((H/n).read_bytes()).hexdigest()==freeze[n]
 key=json.loads((H/'sealed_key.json').read_text());reviews={r['case']:r for r in json.loads((H/'blind_review.json').read_text())['reviews']}
 stages=json.loads((H/'stages.json').read_text())['cosql'];byidx={r['index']:r for r in stages}
 E=R/'src/experiments/e345_dev_fullstack';flags={m:json.loads((E/f'flags_cosql_{m}.json').read_text()) for m in ['baseline','candidate']}
 meta=json.loads((R/'src/experiments/e273_select_train/cache_dev_e335ng_c.json').read_text())
 from eval.exec_eval import postprocess,remove_distinct
 normal=lambda s:remove_distinct(postprocess(s)) if s else s
 out=[]
 for k in key:
  turns=[]
  for i in k['indices']:
   t=byidx[i];a=t['arms']['baseline'];b=t['arms']['candidate'];fa=flags['baseline'][i];fb=flags['candidate'][i]
   if a['final']==b['final'] and fa==fb:continue
   pool=t['arms']['baseline']['pool']
   before_slots=[c['slot'] for c in pool if normal(c['sql'])==normal(a['core'])]
   after_slots=[c['slot'] for c in pool if normal(c['sql'])==normal(b['core'])]
   turns.append(dict(tid=t['tid'],q=t['q'],gold_evaluation_only=meta[i]['gold'],before=a,after=b,
    before_labels=fa,after_labels=fb,selection_changed_beyond_normalization=normal(a['core'])!=normal(b['core']),
    normalized_before_core_equals_after_core=normal(a['core'])==b['core'],
    normalized_pool_support_before=before_slots,normalized_pool_support_after=after_slots,
    downstream_turns=len(k['indices'])-int(t['tid'])-1))
  out.append(dict(**k,blind_review=reviews[k['case']],changes=turns,history_changed_in_e345=False))
 (H/'unblinded_attribution.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 for c in out:
  if not c['was_new_ts_dialogue']:continue
  print(c['case'],c['did'],c['db'],'blind preference',c['blind_review']['preference'])
  for t in c['changes']:
   print(' turn',t['tid']+1,'TS',t['before_labels']['ts'],'->',t['after_labels']['ts'],'later',t['downstream_turns'])
   for arm in ['before','after']:print(arm,{k:t[arm][k] for k in ['core','representative','final']})
if __name__=='__main__':main()
