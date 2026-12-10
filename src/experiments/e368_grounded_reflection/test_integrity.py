import copy,importlib.util,sys,types,unittest
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R/'src'),str(H)]
import generate as G

class IntegrityTests(unittest.TestCase):
    def test_same_database_resources_never_enter_generation(self):
        class Tokenizer:
            def apply_chat_template(self,*_,**__):return [1]*100
        class Client:
            def __init__(self):self.messages=[]
            def chat(self,messages,**_):self.messages.append(messages);return 'SQL: SELECT 1'
        source=dict(case_id='secret',db='target',q='count rows',prev_q=[],mistake='SECRET_REFERENCE',applies_when='x',lesson='SECRET_REFERENCE',gold='SELECT SECRET_REFERENCE')
        teacher={('0',0):dict(did='0',tid=0,db='target',q='count rows',sqls=['SELECT 1']*7)}
        client=Client();adapter=G.ArmClient(client,Tokenizer(),teacher,{m:[source] for m in ['single_reflection','pool_reflection']});adapter.did='0';adapter.tid=0
        prompts=[dict(role='user',content='Question: count rows')]
        for mode in G.MODES:
            adapter.mode=mode;self.assertEqual(adapter.chat(prompts),'SQL: SELECT 1')
        self.assertEqual(len(client.messages),1);self.assertNotIn('SECRET_REFERENCE',str(client.messages));self.assertEqual(adapter.counts['shared_calls'],2)
        self.assertEqual(prompts,[dict(role='user',content='Question: count rows')])

    def test_unrelated_and_wrong_stage_examples_are_not_padded(self):
        case=dict(db='other',case_id='x',q='list artists',prev_q=[])
        self.assertIsNone(G.retrieve([case],'target',[],'count airports'))
        self.assertIsNone(G.retrieve([case],'target',['earlier question'],'list artists'))

    def test_resource_failure_propagates_past_runner_runtimeerror_handler(self):
        self.assertFalse(issubclass(G.InfrastructureFailure,RuntimeError))

    def test_sql_facts_preserve_real_distinct_group_limit_and_scope(self):
        spec=importlib.util.spec_from_file_location('facts_fixture',H/'build_resources.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        f=m.facts('SELECT DISTINCT a, COUNT(*) FROM t WHERE a IN (SELECT a FROM u) GROUP BY a ORDER BY COUNT(*) DESC LIMIT 1')
        self.assertEqual(len(f['scopes']),2);self.assertTrue(f['scopes'][0]['distinct']);self.assertEqual(f['scopes'][0]['limit'],'LIMIT 1');self.assertEqual(f['scopes'][0]['group'],'GROUP BY a');self.assertIn('COUNT(*)',f['scopes'][0]['order'])

if __name__=='__main__':unittest.main()
