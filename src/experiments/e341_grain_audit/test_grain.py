"""Semantic fixture tests: entity identity differs from output-row DISTINCT."""
import sqlite3
import unittest
from unittest.mock import patch

import grain


class GrainTest(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(':memory:')
        self.con.executescript('''
            CREATE TABLE customer(id INTEGER PRIMARY KEY, name TEXT, age INT);
            CREATE TABLE loan(id INTEGER PRIMARY KEY, customer_id INT);
            INSERT INTO customer VALUES(1,'Alex',20),(2,'Alex',40);
            INSERT INTO loan VALUES(1,1),(2,1),(3,2);
        ''')
        meta = {'customer': dict(name='customer', cols={'id','name','age'}, pk=['id']),
                'loan': dict(name='loan', cols={'id','customer_id'}, pk=['id'])}
        self.mock = patch.object(grain, 'schema', return_value=meta)
        self.mock.start()

    def tearDown(self):
        self.mock.stop()
        self.con.close()

    def test_average_is_per_entity(self):
        sql = 'SELECT AVG(c.age) FROM customer c JOIN loan l ON c.id=l.customer_id'
        p = grain.proposals(sql,'x','What is the average age of customers with loans?')
        self.assertAlmostEqual(self.con.execute(sql).fetchone()[0], 80/3)
        self.assertEqual(self.con.execute(p['entity_semijoin']['sql']).fetchone()[0],30)

    def test_same_name_entities_not_collapsed(self):
        sql = 'SELECT c.name, COUNT(*) FROM customer c JOIN loan l ON c.id=l.customer_id GROUP BY c.name'
        p = grain.proposals(sql,'x','How many loans does each customer have?')
        self.assertEqual(len(self.con.execute(p['key_group']['sql']).fetchall()),2)
        # Loan count must not accidentally turn into customer count.
        self.assertNotIn('entity_semijoin', p)

    def test_entity_count_and_duplicate_names(self):
        sql = 'SELECT COUNT(*) FROM customer c JOIN loan l ON c.id=l.customer_id'
        p = grain.proposals(sql,'x','How many customers have loans?')
        self.assertEqual(self.con.execute(p['entity_semijoin']['sql']).fetchone()[0],2)
        sql = 'SELECT c.name FROM customer c JOIN loan l ON c.id=l.customer_id'
        p = grain.proposals(sql,'x','Which customers have loans?')
        self.assertEqual(self.con.execute(p['entity_semijoin']['sql']).fetchall(), [('Alex',),('Alex',)])

    def test_unsupported_scope_abstains(self):
        queries = [
            'SELECT c.name,l.id FROM customer c JOIN loan l ON c.id=l.customer_id',
            'SELECT name FROM customer WHERE id IN (SELECT customer_id FROM loan)',
            'SELECT COUNT(*) FROM customer c LEFT JOIN loan l ON c.id=l.customer_id',
            'SELECT * FROM customer c JOIN loan l ON c.id=l.customer_id',
            '', 'SELECT "unterminated',
        ]
        for sql in queries:
            with self.subTest(sql=sql):
                self.assertNotIn('entity_semijoin',grain.proposals(sql,'x','How many customers have loans?'))

    def test_suite_coincidence_has_counterexample(self):
        # CoSQL train did=34 tid=0: existing 41 databases miss this distinction.
        self.con.executescript('CREATE TABLE trip(id INTEGER PRIMARY KEY,zip_code INT);'
                              'CREATE TABLE weather(zip_code INT,mean_humidity REAL);'
                              'INSERT INTO weather VALUES(123,60),(123,100);')
        self.con.executemany('INSERT INTO trip VALUES(?,123)',[(i,) for i in range(201)])
        pred='''SELECT t.zip_code FROM trip t WHERE t.id IN
                (SELECT t.id FROM trip t JOIN weather w ON t.zip_code=w.zip_code WHERE w.mean_humidity<70)
                GROUP BY t.zip_code HAVING COUNT(*)>200 ORDER BY COUNT(*) DESC LIMIT 1'''
        gold='''SELECT zip_code FROM weather GROUP BY zip_code HAVING AVG(mean_humidity)<70
                INTERSECT SELECT zip_code FROM trip GROUP BY zip_code HAVING COUNT(*)>=200'''
        self.assertEqual(self.con.execute(pred).fetchall(),[(123,)])
        self.assertEqual(self.con.execute(gold).fetchall(),[])


if __name__ == '__main__':
    unittest.main()
