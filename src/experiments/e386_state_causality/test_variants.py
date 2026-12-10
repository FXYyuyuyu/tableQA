import json,sqlite3,tempfile,unittest
from pathlib import Path
from variants import render_variant
from grounding import snapshot,render
class Test(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)/'x.sqlite';c=sqlite3.connect(self.p);c.executescript('CREATE TABLE people(id INTEGER PRIMARY KEY); CREATE TABLE relation(actor INTEGER REFERENCES people(id), recipient INTEGER REFERENCES people(id));');c.close();self.s=snapshot('SELECT id FROM people',self.p,[])
 def tearDown(self):self.tmp.cleanup()
 def test_full_replay(self):self.assertEqual(render_variant(self.s,'combined_replay',self.p),render(self.s))
 def test_nohash_only_removes_hash(self):
  x=dict(self.s);x.pop('sql_sha256');self.assertEqual(render_variant(self.s,'no_hash',self.p),render(x));self.assertIn('sql_sha256',self.s)
 def test_wrapper_has_no_facts(self):self.assertEqual(render_variant(self.s,'wrapper',self.p),render({}))
 def test_distinct_roles_not_merged(self):
  x=render_variant(self.s,'role_links',self.p);self.assertIn('actor',x);self.assertIn('recipient',x);self.assertNotIn('sql_sha256',x)
 def test_no_role_ambiguity_is_exact_nohash(self):
  empty=dict(self.s,scopes=[])
  self.assertEqual(render_variant(empty,'role_links',self.p),render_variant(empty,'no_hash',self.p))
 def test_composite_fk_is_one_relationship(self):
  p=Path(self.tmp.name)/'composite.sqlite';c=sqlite3.connect(p);c.executescript('CREATE TABLE a(x INTEGER,y INTEGER,PRIMARY KEY(x,y)); CREATE TABLE b(x INTEGER,y INTEGER,FOREIGN KEY(x,y) REFERENCES a(x,y));');c.close()
  state=snapshot('SELECT x,y FROM a',p,[])
  self.assertEqual(render_variant(state,'role_links',p),render_variant(state,'no_hash',p))
if __name__=='__main__':unittest.main()
