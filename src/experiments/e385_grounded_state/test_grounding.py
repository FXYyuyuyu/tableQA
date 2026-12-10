import sqlite3,tempfile,unittest
from pathlib import Path
from grounding import snapshot
class Facts(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'x.sqlite';c=sqlite3.connect(self.path);c.executescript("CREATE TABLE people(id INTEGER PRIMARY KEY,name TEXT); CREATE TABLE jobs(id INTEGER PRIMARY KEY, person INTEGER REFERENCES people(id),name TEXT); INSERT INTO people VALUES(1,'Lewis'); INSERT INTO jobs VALUES(1,1,'lewis');");c.close()
 def tearDown(self):self.tmp.cleanup()
 def test_fk_and_literal_bound_to_actual_column(self):
  x=snapshot("SELECT p.name FROM people p JOIN jobs j ON p.id=j.person WHERE p.name='Lewis'",self.path,['Who is Lewis?'])['scopes'][0]
  self.assertTrue(x['join_equalities'][0]['declared_fk']);self.assertEqual(x['values'][0]['column'],['people','name']);self.assertEqual(x['values'][0]['column_lookup'],'exact')
 def test_ambiguous_does_not_guess(self):
  x=snapshot("SELECT name FROM people p JOIN jobs j ON p.id=j.person WHERE name='Lewis'",self.path,[])['scopes'][0]
  self.assertFalse(x['values']);self.assertTrue(any(b['bound'] is None for b in x['bindings']))
 def test_no_language_claim_from_value_existence(self):
  x=snapshot("SELECT id FROM people WHERE name='Lewis'",self.path,['List all people'])['scopes'][0]['values'][0]
  self.assertEqual(x['column_lookup'],'exact');self.assertFalse(x['verbatim_in_questions'])
 def test_invalid_and_derived_abstain(self):
  self.assertEqual(snapshot('',self.path,[])['status'],'unparsed')
  x=snapshot("SELECT q.name FROM (SELECT name FROM people) q WHERE q.name='Lewis'",self.path,[])
  self.assertFalse(x['scopes'][-1]['values'])
if __name__=='__main__':unittest.main()
