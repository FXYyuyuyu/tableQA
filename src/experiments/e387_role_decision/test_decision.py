import json,unittest,copy
from decision import parse,compile_note
class Tests(unittest.TestCase):
 def setUp(self):
  self.c={'roles':{'r0':dict(source_table='link',target_table='person',column_pairs=[['source_id','id']])},'entities':{'t0':'person'},'constraints':{'c0':dict(scope=0,clause='where',sql="WHERE sex='F'")}};self.q=['Show female people','Only show source users'];self.p=dict(relation_use="choose",roles=[dict(id='r0',turn=1,quote='source users')],grain=dict(kind='entity_rows',entity='t0',turn=1,quote='users'),constraints=[dict(id='c0',action='reconsider',turn=1,quote='Only show')])
 def test_valid_and_fields_split(self):
  p,e=parse(json.dumps(self.p),self.c,self.q);self.assertFalse(e);self.assertNotIn('previous_clause_decisions',compile_note(p,self.c,False));self.assertIn('previous_clause_decisions',compile_note(p,self.c,True))
 def test_unknown_role_abstains(self):
  self.p['roles'][0]['id']='r9';p,e=parse(json.dumps(self.p),self.c,self.q);self.assertTrue(e);self.assertEqual(compile_note(p,self.c,True),'')
 def test_fabricated_quote_abstains(self):
  self.p['roles'][0]['quote']='target users';p,e=parse(json.dumps(self.p),self.c,self.q);self.assertTrue(e);self.assertFalse(p['roles'])
 def test_future_and_bool_indices_rejected(self):
  for i in [2,True,-1]:
   self.p['roles'][0]['turn']=i;self.assertTrue(parse(json.dumps(self.p),self.c,self.q)[1])
 def test_new_condition_not_allowed(self):
  self.p['constraints'][0]['value']='1971';self.assertTrue(parse(json.dumps(self.p),self.c,self.q)[1])
 def test_free_explanation_rejected(self):
  self.p['reason']='Guess the id';self.assertTrue(parse(json.dumps(self.p),self.c,self.q)[1])
 def test_unknown_and_invalid_json_are_safe(self):
  p,e=parse('{"relation_use":"uncertain","roles":[],"grain":null,"constraints":[]}',self.c,self.q);self.assertFalse(e);self.assertEqual(compile_note(p,self.c,True),'')
  p,e=parse('not JSON',self.c,self.q);self.assertTrue(e);self.assertFalse(p['roles'])
 def test_missing_optional_fields_do_not_drop_sample(self):
  p,e=parse(json.dumps({'relation_use':'choose','roles':self.p['roles']}),self.c,self.q);self.assertFalse(e);self.assertIsNone(p['grain']);self.assertFalse(p['constraints'])
 def test_no_relation_with_selection_abstains(self):
  self.p['relation_use']='not_needed';self.assertTrue(parse(json.dumps(self.p),self.c,self.q)[1])
 def test_need_decision_cannot_be_omitted(self):
  self.p.pop('relation_use');self.assertTrue(parse(json.dumps(self.p),self.c,self.q)[1])
if __name__=='__main__':unittest.main()
