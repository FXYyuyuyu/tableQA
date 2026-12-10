"""Cross-dataset integration checks in a disposable fixture; no model/eval jobs."""
import collections,copy,importlib.util,json,pickle,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
H=Path(__file__).resolve().parent;R=H.parents[2]

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

class TrialTests(unittest.TestCase):
    def test_complete_four_arm_aggregate_across_both_datasets_and_protocols(self):
        M=module('four_arm_fixture_eval',H/'evaluate.py')
        class Selector:
            def __init__(self):self._E={}
            def set_ctx(self,T):pass
            def exq(self,sql,db):return dict(sig=sql)
            def select(self,t,**_):
                n=collections.Counter(c['sql'] for c in t['cands']);return max(t['cands'],key=lambda c:n[c['sql']])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);home=root/'src/experiments/fixture';home.mkdir(parents=True);cache={};old={};em={};nses={}
            extra=root/'src/experiments/e341_grain_audit';extra.mkdir(parents=True);(extra/'labels_extra_cosql.json').write_text('{}')
            for ds in ['sparc','cosql']:
                base=[];turns=[]
                for tid in range(2):
                    sqls=['SELECT 1']*3+['SELECT 2']*4 if not tid else ['SELECT 1']*4+['SELECT 2']*3
                    base.append(dict(did='0',tid=tid,db='fixture',gold='SELECT 1',q='q',cands=[dict(slot=k,sql=s,raw=s,r4=False,ok=s=='SELECT 1') for k,s in enumerate(sqls)]))
                    arms={m:dict(committed_sql='SELECT 2' if m=='pool_plain' else 'SELECT 1') for m in M.MODES};turns.append(dict(tid=tid,arms=arms))
                (home/f'dialogs_{ds}.jsonl').write_text(json.dumps(dict(did='0',turns=turns))+'\n');nses[ds]=dict(BASE=base,S=Selector())
                for sql in ['SELECT 1','SELECT 2']:
                    ok=sql=='SELECT 1';old[('ex',(ds,sql,'SELECT 1','fixture'))]=dict(value=ok,error=None);em[(sql,'SELECT 1','fixture')]=dict(value=ok,error=None)
                    cache[(ds,sql,'SELECT 1','fixture')]=dict(value=dict(sql=sql,r4=False,executions={},labels={sql:{p:dict(ts=ok,ex=ok) for p in ['normal','extended']}}),error=None)
            p=root/'src/experiments/e363_parser_integrity';p.mkdir(parents=True);(p/'label_cache.pkl').write_bytes(pickle.dumps(old))
            with patch.object(M,'H',home),patch.object(M,'R',root):report=M.aggregate(nses,cache,em)
            self.assertEqual(set(report['datasets']['cosql']),{'normal','extended'})
            self.assertEqual(report['dev_position'],'add8')
            self.assertTrue(report['gates']['add8']['pass_gate'])
            for ds,out in report['datasets'].items():
                d=out['normal'];self.assertEqual(len(d['chains']),4);self.assertEqual(d['baseline']['ts']['im'],0.)
                self.assertEqual(d['pools']['pool_contrast_add8']['metrics']['ts']['im'],100.)
                self.assertEqual(set(d['chains']['positive_only'])&{'em','ts','ex'},{'em','ts','ex'})
            F=module('four_arm_publication_fixture',H/'finish.py')
            docs=root/'docs';docs.mkdir()
            for name in ['STATUS_AND_PLAN.md','PROJECT_SUMMARY.md','RESEARCH_LEDGER.md','NEXT_PROPOSALS.md','BEST_RESULTS.md']:(docs/name).write_text('# Existing record\n')
            for name in ['e340_error_targeted/resources_status.json','e350_normalized_history/workflow_status.json']:
                target=root/'src/experiments'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text('{"state":"complete"}')
            for ds in ['sparc','cosql']:(home/f'status_{ds}.json').write_text('{"state":"complete"}')
            (home/'evaluation_status.json').write_text('{"state":"complete","unknowns":1}')
            (home/'stream_requests.jsonl').write_text(json.dumps(dict(state='complete',usage=dict(prompt_tokens=20,completion_tokens=5)))+'\n')
            with patch.object(F,'H',home),patch.object(F,'R',root):
                with self.assertRaises(AssertionError):F.publish_train(report)
                self.assertFalse((home/'README.md').exists())
                (home/'evaluation_status.json').write_text('{"state":"complete","unknowns":0}')
                F.publish_train(report)
            self.assertIn('完整四臂train已验收',(home/'README.md').read_text())
            self.assertEqual(json.loads((home/'generation_cost.json').read_text())['completion_tokens'],5)
            self.assertEqual(json.loads((root/'src/experiments/e340_error_targeted/resources_status.json').read_text())['latest_review']['state'],'train_complete')

    def test_resource_views_have_same_sources_and_no_generated_causes(self):
        banks=[list(map(json.loads,(H/f'bank_{m}.jsonl').read_text().splitlines())) for m in ['positive','single','pool']]
        self.assertTrue(all([x['case_id'] for x in b]==[x['case_id'] for x in banks[0]] for b in banks))
        for b in banks:
            for x in b:self.assertNotIn('lesson',x);self.assertNotIn('cause',x);self.assertNotIn('mistake',x)
        self.assertIn('untrusted_alternatives',banks[2][0]['rendered_example']);self.assertNotIn('untrusted_alternatives',banks[0][0]['rendered_example'])

    def test_retrieval_uses_predicted_structure_and_abstains_on_generic_words(self):
        G=module('four_arm_retrieval_fixture',H/'generate.py')
        case=dict(db='source',case_id='x',q='How many loans?',prev_q=[],retrieval_sql='SELECT COUNT(*) FROM loans')
        self.assertIs(G.retrieve([case],'target',[],'How many loans?',['SELECT COUNT(*) FROM t']),case)
        self.assertIsNone(G.retrieve([case],'source',[],'How many loans?',['SELECT COUNT(*) FROM t']))
        self.assertIsNone(G.retrieve([case],'target',[],'How many loans?',['SELECT x FROM t']))
        generic=dict(case,q='list names',retrieval_sql='SELECT x FROM t')
        self.assertIsNone(G.retrieve([generic],'target',[],'show names',['SELECT x FROM t']))

if __name__=='__main__':unittest.main()
