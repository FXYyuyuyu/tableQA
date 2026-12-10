import sqlite3,unittest
from probe import syntax,witness
class PlanProofTest(unittest.TestCase):
 def setUp(self):
  self.con=sqlite3.connect(':memory:');self.con.executescript("CREATE TABLE t(id INTEGER PRIMARY KEY,g TEXT,v TEXT);INSERT INTO t VALUES(1,'x','z'),(2,'x','a'),(3,'y','b');")
 def tearDown(self):self.con.close()
 def test_unordered_limit_changes_members(self):
  s='SELECT v FROM t LIMIT 1';self.assertIsNotNone(witness(self.con,s,syntax(s,['List the values.'])))
 def test_bare_group_projection_changes_under_index(self):
  s='SELECT g,v FROM t GROUP BY g';self.assertIsNotNone(witness(self.con,s,syntax(s,['Give values per category.'])))
 def test_ordered_top_and_explicit_sample_abstain(self):
  self.assertIsNone(syntax('SELECT v FROM t ORDER BY v LIMIT 1',['List the values.']))
  self.assertIsNone(syntax('SELECT v FROM t LIMIT 2',['Show me two values.']))
 def test_primary_key_determines_projection(self):
  s='SELECT id,v FROM t GROUP BY id';spec=syntax(s,['Give values per id.']);self.assertIsNotNone(spec);self.assertIsNone(witness(self.con,s,spec))
 def test_grouped_aggregate_is_determinate(self):
  self.assertIsNone(syntax('SELECT g,COUNT(*) FROM t GROUP BY g',['Give count per category.']))
if __name__=='__main__':unittest.main()
