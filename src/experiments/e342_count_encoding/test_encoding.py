import sqlite3
import unittest

from encoding import rewrite


class EncodingTest(unittest.TestCase):
    def test_nulls_duplicates_filter_and_join(self):
        c=sqlite3.connect(':memory:')
        c.executescript('CREATE TABLE customer(id INT,name TEXT);CREATE TABLE loan(customer_id INT);'
                       "INSERT INTO customer VALUES(1,'A'),(2,'A'),(3,NULL),(4,'B');"
                       'INSERT INTO loan VALUES(1),(1),(2),(3),(4);')
        for sql in ['SELECT COUNT(DISTINCT c.id) AS n FROM customer c JOIN loan l ON c.id=l.customer_id',
                    'SELECT COUNT(DISTINCT name) FROM customer WHERE id<4',
                    'SELECT COUNT(DISTINCT name) FROM customer WHERE id>10',
                    'SELECT COUNT(DISTINCT name) FROM customer WHERE id IN (SELECT customer_id FROM loan)']:
            with self.subTest(sql=sql):
                new=rewrite(sql)
                self.assertIsNotNone(new)
                self.assertEqual(c.execute(sql).fetchall(),c.execute(new).fetchall())
                self.assertNotIn('DISTINCT',new)
        c.close()

    def test_unsupported_queries_abstain(self):
        for sql in ['SELECT DISTINCT name FROM t','SELECT COUNT(*) FROM t',
                    'SELECT x,COUNT(DISTINCT y) FROM t GROUP BY x',
                    'SELECT COUNT(DISTINCT x) FROM t LIMIT 0',
                    'SELECT COUNT(DISTINCT x)+1 FROM t','', 'SELECT "bad']:
            self.assertIsNone(rewrite(sql))


if __name__=='__main__':unittest.main()
