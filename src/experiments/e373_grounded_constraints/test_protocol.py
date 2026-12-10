import collections,importlib.util,json,os,pickle,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
H=Path(__file__).resolve().parent;R=H.parents[2]
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
class ProtocolTests(unittest.TestCase):
 def test_stage_selector_and_fixed_gate_use_real_pool_not_single_accuracy(self):
  with patch.object(sys,'argv',['test','sparc']):M=load('grounded_eval_fixture',H/'evaluate.py')
  class Selector:
   def __init__(self):self._E={}
   def set_ctx(self,T):pass
   def exq(self,s,db):return dict(sig=s)
   def select(self,t,**kw):
    counts=collections.Counter(c['sql'] for c in t['cands']);return max(t['cands'],key=lambda c:counts[c['sql']])
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);home=root/'src/experiments/temp';home.mkdir(parents=True);extra=root/'src/experiments/e341_grain_audit';extra.mkdir(parents=True);(extra/'labels_extra_cosql.json').write_text('{}');old={};cache={};em={};nses={}
   for ds in ['sparc','cosql']:
    base=[];turns=[]
    for tid in range(2):
     sqls=['SELECT 1']*(3 if tid==0 else 4)+['SELECT 2']*(4 if tid==0 else 3);base.append(dict(did='0',tid=tid,db='fixture',gold='SELECT 1',q='q',cands=[dict(slot=k,sql=s,raw=s,r4=False,ok=s=='SELECT 1') for k,s in enumerate(sqls)]));turns.append(dict(tid=tid,arms={a:dict(committed_sql='SELECT 2' if a=='legacy_single' else 'SELECT 1') for a in M.MODES}))
    (home/f'dialogs_{ds}.jsonl').write_text(json.dumps(dict(did='0',turns=turns))+'\n');nses[ds]=dict(BASE=base,S=Selector())
    for sql in ['SELECT 1','SELECT 2']:
     ok=sql=='SELECT 1';old[('ex',(ds,sql,'SELECT 1','fixture'))]=dict(error=None,value=ok);em[(sql,'SELECT 1','fixture')]=dict(error=None,value=ok);cache[(ds,sql,'SELECT 1','fixture')]=dict(error=None,value=dict(sql=sql,r4=False,executions={},labels={sql:{p:dict(ts=ok,ex=ok) for p in ['normal','extended']}}))
   p=root/'src/experiments/e363_parser_integrity';p.mkdir(parents=True);(p/'label_cache.pkl').write_bytes(pickle.dumps(old))
   with patch.object(M,'H',home),patch.object(M,'R',root):report=M.aggregate(nses,cache,em)
   self.assertEqual(report['recommended_arm'],'grounded_pool_hidden');self.assertTrue(report['candidate_gates']['grounded_pool_hidden']['pass_gate']);self.assertEqual(report['datasets']['sparc']['normal']['pools']['legacy_single_add8']['metrics']['ts']['im'],0.)
 def test_no_cosql_if_sparc_fails_and_lock_precedes_cosql_generation(self):
  M=load('grounded_orchestration_fixture',H/'orchestrate.py')
  with tempfile.TemporaryDirectory() as directory:
   home=Path(directory);(home/'preflight.json').write_text('{"complete":true}');calls=[]
   def stage(ds):
    calls.append(ds)
    if ds=='cosql':self.assertTrue((home/'selection_lock.json').exists())
    return dict(recommended_arm='grounded_single',candidate_gates={'grounded_single':dict(pass_gate=ds=='sparc')})
   with patch.object(M,'H',home),patch.object(M,'snapshot',return_value={'f':'h'}),patch.object(M,'record_final') as done,patch.object(M,'status'),patch.object(M,'stage',return_value={'recommended_arm':None}):
    M.main();done.assert_called_with('complete_sparc_gate_failed')
   with patch.object(M,'H',home),patch.object(M,'snapshot',return_value={'f':'h'}),patch.object(M,'record_final') as done,patch.object(M,'status'),patch.object(M,'stage',side_effect=stage):
    M.main();self.assertEqual(calls,['sparc','cosql']);done.assert_called_with('complete_cosql_gate_failed','grounded_single')
 def test_schema_evidence_must_exist_and_unknown_never_certifies(self):
  G=load('grounded_schema_fixture',H/'gate.py');lab=dict(quotes_verified=True,error=None,review=dict(target_family='aggregation',target_schema_evidence=['T.id']))
  with patch.object(G,'catalogue',return_value={'t':{'id'}}):
   self.assertTrue(G.schema_grounded(lab,'db'));self.assertFalse(G.schema_grounded(dict(lab,error='timeout'),'db'));bad=dict(lab,review=dict(lab['review'],target_schema_evidence=['T.invented']));self.assertFalse(G.schema_grounded(bad,'db'))
 def test_positive_supervision_keeps_sources_and_gold_unchanged(self):
  old=list(map(json.loads,(R/'src/experiments/e370_clause_contrast/bank_single.jsonl').read_text().splitlines()));new=list(map(json.loads,(H/'bank_grounded.jsonl').read_text().splitlines()));self.assertEqual([(x['case_id'],x['gold']) for x in old],[(x['case_id'],x['gold']) for x in new]);self.assertTrue(all('required_query_constraint' in x['rendered_example'] and 'specific_constraint_violation' in x['rendered_example'] for x in new))
 def test_pool_hidden_generation_does_not_read_target_proposals(self):
  with patch.object(sys,'argv',['test','sparc']):G=load('grounded_message_fixture',H/'generate.py')
  pairs=list(map(json.loads,(R/'src/experiments/e372_retrieval_audit/blind_pairs.jsonl').read_text().splitlines()));pair=next(p for p in pairs if p['dataset']=='sparc' and G.gate[p['pair_id']]['label'].get('review',{}).get('relevance')=='applicable' and G.schema_grounded(G.gate[p['pair_id']]['label'],p['target_db']))
  legacy=list(map(json.loads,(H/'bank_single.jsonl').read_text().splitlines()));entry=next(x for x in legacy if x['case_id']==pair['source_case_id']);target=dict(did=pair['did'],tid=pair['tid'],db=pair['target_db'],q=pair['target_question'],sqls=["SELECT 'UNIQUE_FORBIDDEN_TARGET_PROPOSAL'"]*7)
  class Tokens:
   def apply_chat_template(self,*a,**kw):return list(range(100))
  class API:
   def __init__(self):self.messages=[]
   def chat(self,messages,**kw):self.messages.append(messages);return 'SELECT 1'
  c=G.Client(None,Tokens(),{(pair['did'],pair['tid']):target},{'single_contrast':legacy});c.did=pair['did'];c.tid=pair['tid'];c.previous=pair['target_previous_questions'];c.client=API()
  with patch.object(G.M,'retrieve',return_value=entry):
   c.mode='grounded_pool_hidden';c.chat([dict(role='user',content='Task')]);self.assertNotIn('UNIQUE_FORBIDDEN_TARGET_PROPOSAL',str(c.client.messages[-1]));self.assertIn('required_query_constraint',str(c.client.messages[-1]))
   c.mode='grounded_single';c.chat([dict(role='user',content='Task')]);self.assertIn('UNIQUE_FORBIDDEN_TARGET_PROPOSAL',str(c.client.messages[-1]))
if __name__=='__main__':unittest.main()
