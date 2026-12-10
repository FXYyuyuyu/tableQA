import sqlite3,tempfile,unittest
from pathlib import Path
from bounded_match import compare_pair
class BoundedExactMatchTest(unittest.TestCase):
 def setUp(self):
  self.dir=tempfile.TemporaryDirectory();self.path=Path(self.dir.name)/'data.sqlite';c=sqlite3.connect(self.path);c.executescript('CREATE TABLE t(a INTEGER,b TEXT);INSERT INTO t VALUES(1,"x"),(1,"x"),(2,"y"),(3,"z");');c.close()
 def tearDown(self):self.dir.cleanup()
 def test_gold_size_bounds_large_candidate_rejection(self):
  self.assertFalse(compare_pair(self.path,'SELECT a FROM t','SELECT a FROM t LIMIT 1',False,memory_rows=2))
 def test_streamed_multiset_preserves_duplicates(self):
  self.assertTrue(compare_pair(self.path,'SELECT a FROM t ORDER BY a DESC','SELECT a FROM t',False,memory_rows=2))
  self.assertFalse(compare_pair(self.path,'SELECT DISTINCT a FROM t','SELECT a FROM t',False,memory_rows=2))
 def test_streamed_order_is_respected(self):
  self.assertFalse(compare_pair(self.path,'SELECT a FROM t ORDER BY a DESC','SELECT a FROM t ORDER BY a ASC',True,memory_rows=2))
 def test_small_joint_column_permutation_uses_official_match(self):
  self.assertTrue(compare_pair(self.path,'SELECT b,a FROM t','SELECT a,b FROM t',False))
 def test_huge_more_than_six_columns_remains_unknown(self):
  with self.assertRaises(MemoryError):compare_pair(self.path,'SELECT a,b,a,b,a,b,a FROM t','SELECT a,b,a,b,a,b,a FROM t',False,memory_rows=2)
 def test_large_joint_permutation_and_association(self):
  self.assertTrue(compare_pair(self.path,'SELECT b,a FROM t','SELECT a,b FROM t',False,memory_rows=2))
  self.assertFalse(compare_pair(self.path,"SELECT DISTINCT a,CASE b WHEN 'x' THEN 'y' WHEN 'y' THEN 'x' ELSE b END FROM t",'SELECT DISTINCT a,b FROM t',False,memory_rows=1))
 def test_large_ordered_joint_permutation(self):
  self.assertTrue(compare_pair(self.path,'SELECT b,a FROM t ORDER BY a ASC','SELECT a,b FROM t ORDER BY a ASC',True,memory_rows=2))
if __name__=='__main__':unittest.main()
