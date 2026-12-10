"""Publish only explicitly reviewed, content-matched paired training resources."""
import hashlib,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R/'src'))
from mtsql.planning.transition import _dk

def sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def main():
    review_path=H/'resource_review.json';review=json.loads(review_path.read_text());sources={};drafts={}
    for directory in [H,H/'full_audit',H/'source_vetted']:
        if (directory/'source_cases.jsonl').exists():sources.update((x['case_id'],x) for x in map(json.loads,(directory/'source_cases.jsonl').read_text().splitlines()))
        if (directory/'resource_drafts.jsonl').exists():drafts.update((x['case_id'],x) for x in map(json.loads,(directory/'resource_drafts.jsonl').read_text().splitlines()))
    banks={'single':[],'pool':[]};families=set();dbs=set();drop=set(json.loads((H/'demo_drop_union.json').read_text()))
    for decision in sorted(review['entries'],key=lambda x:x['case_id']):
        if not decision.get('approve'):continue
        cid=decision['case_id'];source=sources[cid];draft=drafts[cid];assert source['bucket'][1]!='correct_control'
        assert sha(draft)==decision['draft_sha256'],'Reviewed draft changed'
        assert _dk(source['q'],source['gold']) not in drop,'Quarantined source'
        assert decision['reason'] and decision['family'];families.add(decision['family']);dbs.add(source['db'])
        for mode in ['single','pool']:
            parsed=draft['stages'][mode]['parsed'];assert parsed.get('status')=='SUPPORTED_ERROR'
            edits=decision.get('edited_'+mode,{})
            value={k:edits.get(k,parsed.get(k,'')) for k in ['mistake','cause','lesson','applies_when']};assert all(value.values())
            banks[mode].append(dict(case_id=cid,db=source['db'],prev_q=source['previous_questions'],q=source['q'],gold=source['gold'],**value,source_dataset=source['dataset'],family=decision['family'],reviewer='Codex assistant, not independent human annotation',curated_fields=sorted(edits)))
    assert len(banks['single'])>=12 and len(dbs)>=6 and len(families)>=3,('Resource gate failed',len(banks['single']),len(dbs),len(families))
    for mode,rows in banks.items():(H/f'bank_{mode}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    files=['bank_single.jsonl','bank_pool.jsonl','base_bank_reviewed.jsonl','demo_drop_union.json']
    manifest=dict(approved=True,paired_cases=len(banks['single']),databases=len(dbs),families=sorted(families),review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),files={name:hashlib.sha256((H/name).read_bytes()).hexdigest() for name in files},single_chain_accuracy_gate=False)
    (H/'bank_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(json.dumps(manifest,ensure_ascii=False))

if __name__=='__main__':main()
