from pathlib import Path
import tempfile,sqlite3,unittest
from compiler import compile_answer

class Compile(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.db=Path(self.tmp.name)/'demo.sqlite'
        with sqlite3.connect(self.db) as con:
            con.executescript("CREATE TABLE sale(team TEXT,x INT); INSERT INTO sale VALUES ('a',2),('a',4),('b',2);")
    def tearDown(self):self.tmp.cleanup()
    def test_group_threshold(self):
        query,why=compile_answer('INNER: SELECT team, sum(x) AS n FROM sale GROUP BY team\nOUTER: SELECT team FROM __scope WHERE n>3',self.db)
        self.assertEqual(why,'compiled')
        with sqlite3.connect(self.db) as con:self.assertEqual(con.execute(query).fetchall(),[('a',)])
    def test_reset(self):
        for outer in ('SELECT team FROM sale','SELECT z FROM __scope','DELETE FROM sale'):
            self.assertIsNone(compile_answer('INNER: SELECT team FROM sale\nOUTER: '+outer,self.db)[0])
if __name__=='__main__':unittest.main()
