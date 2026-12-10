from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from typed_state import canonical,update


class ListHistory(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db=Path(self.temp.name)/'a.sqlite'
        self.schema={'company':['Name','Sales']}
        con=sqlite3.connect(self.db)
        con.executescript("CREATE TABLE company(Name,Sales); INSERT INTO company VALUES ('x',250),('y',100);")
        con.close()
        self.prior='SELECT Name FROM company WHERE Sales > 200'

    def step(self,q,cur,prior,anchor=None,t=1):
        return update(q,cur,prior,anchor,t,self.schema,self.db,True)

    def test_crosses_count_only_when_requested(self):
        ranked,_,mem,_=self.step('Sort the list by sales.','SELECT * FROM company ORDER BY Sales',self.prior)
        self.assertIn('WHERE Sales > 200',ranked)
        counted,_,mem,_=self.step('How many companies are in the list?','SELECT COUNT(*) FROM company',ranked,mem,2)
        self.assertEqual(mem.sql,ranked)
        restored,why,_,source=self.step('Show me the list again.',self.prior,counted,mem,3)
        self.assertEqual((restored,why,source),(ranked,'repeat_list',1))
        raw='SELECT MAX(Sales) FROM company'
        self.assertEqual(self.step('What is the maximum overall?',raw,counted,mem,3)[:3],(raw,'ordinary',None))

    def test_table_and_distinct_are_not_previous_rows(self):
        for q in ['How many companies in this table?','How many different names are in the list?']:
            raw='SELECT COUNT(DISTINCT Name) FROM company'
            self.assertEqual(self.step(q,raw,self.prior)[:2],(raw,'ordinary'))

    def test_preserves_original_text_for_an_equivalent_sort(self):
        raw=self.prior+' ORDER BY Sales DESC;'
        updated,why,mem,_=self.step('Order them by descending sales.',raw,self.prior)
        self.assertEqual((updated,why,mem.sql),(raw,'sort_list',raw))

    def test_comparison_preserves_literal_case_direction_and_columns(self):
        a=canonical("SELECT Name FROM company WHERE Name='X' ORDER BY Sales DESC",self.schema)
        for sql in ["SELECT Name FROM company WHERE Name='x' ORDER BY Sales DESC",
                    "SELECT Sales FROM company WHERE Name='X' ORDER BY Sales DESC",
                    "SELECT Name FROM company WHERE Name='X' ORDER BY Sales ASC"]:
            self.assertNotEqual(a,canonical(sql,self.schema))


if __name__=='__main__':
    unittest.main()
