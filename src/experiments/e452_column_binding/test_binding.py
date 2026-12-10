import sqlite3,unittest
from binding import bind,check

class NameBinding(unittest.TestCase):
    def setUp(self):
        self.con=sqlite3.connect(':memory:')
        self.con.executescript('CREATE TABLE sales(id INT, amount INT); CREATE TABLE item(id INT, label TEXT); CREATE TABLE tag(id INT, label TEXT);')
        self.cols={'sales':{'id','amount'},'item':{'id','label'},'tag':{'id','label'}}
    def tearDown(self):self.con.close()
    def fix(self,sql):return bind(sql,check(self.con,sql),self.cols,self.con)
    def test_renamed_source(self):
        self.assertEqual(self.fix('SELECT sales.amount FROM sales AS s')[1],['declared_alias'])
    def test_only_other_joined_source(self):
        self.assertEqual(self.fix('SELECT s.label FROM sales s JOIN item i ON s.id=i.id')[1],['other_joined_table'])
    def test_ambiguous_candidates(self):
        self.assertIsNone(self.fix('SELECT s.label FROM sales s JOIN item i ON s.id=i.id JOIN tag t ON t.id=i.id'))
    def test_nested_shadow(self):
        fixed=self.fix('SELECT i.amount FROM item i JOIN sales s ON s.id=i.id WHERE EXISTS (SELECT 1 FROM sales i WHERE i.amount>3)')
        self.assertIn('i.amount > 3',fixed[0])
if __name__=='__main__':unittest.main()
