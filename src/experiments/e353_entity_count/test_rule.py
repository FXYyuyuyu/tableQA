import sqlite3,unittest
from unittest.mock import patch
from rule import structural
FIELDS={'customers':{'customer_id','details'},'customer_policies':{'policy_id','customer_id'}}
PK={'customers':{'customer_id'},'customer_policies':{'policy_id'}}
FK=[('customer_policies','customer_id','customers','customer_id')]
SQL='SELECT COUNT(*) FROM Customer_Policies p GROUP BY p.customer_id HAVING COUNT(*) > 1'
class EntityCountTest(unittest.TestCase):
 def setUp(self):
  self.p=patch('rule.schema_fields',return_value=(FIELDS,PK,FK));self.p.start()
  self.c=sqlite3.connect(':memory:');self.c.executescript('CREATE TABLE customers(customer_id INTEGER PRIMARY KEY,details TEXT);CREATE TABLE customer_policies(policy_id INTEGER PRIMARY KEY,customer_id INTEGER);INSERT INTO customers VALUES(1,"a"),(2,"b");INSERT INTO customer_policies VALUES(1,1),(2,1),(3,2),(4,2),(5,2),(6,NULL),(7,NULL);')
 def tearDown(self):self.c.close();self.p.stop()
 def test_counts_group_entities_excludes_null(self):
  p=structural(SQL,'db','How many total customers had more than 1 policy?');self.assertIsNotNone(p);self.assertEqual(self.c.execute(p['sql']).fetchall(),[(2,)])
 def test_other_counted_entity_abstains(self):
  self.assertIsNone(structural(SQL,'db','How many policies are there?'))
 def test_explicit_per_entity_abstains(self):
  self.assertIsNone(structural(SQL,'db','How many policies does each customer have?'))
 def test_unrelated_group_key_abstains(self):
  self.assertIsNone(structural(SQL,'db','How many cars have more than one policy?'))
if __name__=='__main__':unittest.main()
