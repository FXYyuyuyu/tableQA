import unittest,json
from compiler import compile_ir
class CompilerTest(unittest.TestCase):
 def test_population_implemented(self):
  sql,_=compile_ir(json.dumps(dict(population_sql='SELECT x FROM t WHERE y > 1',answer_sql='SELECT COUNT(*) FROM answer_population')))
  self.assertIn('WHERE y > 1',sql);self.assertIn('COUNT(*)',sql)
 def test_reject(self):
  for a,b in [('DELETE FROM t','SELECT * FROM answer_population'),('SELECT x FROM t','SELECT * FROM t'),('SELECT x FROM t','SELECT * FROM answer_population; SELECT 1'),('SELECT * FROM answer_population','SELECT * FROM answer_population')]:
   with self.assertRaises(ValueError):compile_ir(json.dumps(dict(population_sql=a,answer_sql=b)))
if __name__=='__main__':unittest.main()
