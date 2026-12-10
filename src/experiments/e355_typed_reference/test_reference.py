import sqlite3,unittest
from unittest.mock import patch
from rule import contract,reference_proposal,proof
FIELDS={'customers':{'customer_id','details'},'customer_policies':{'policy_id','customer_id'}}
PK={'customers':{'customer_id'},'customer_policies':{'policy_id'}}
FK=[('customer_policies','customer_id','customers','customer_id')]
class TypedReferenceTest(unittest.TestCase):
 def setUp(self):
  self.p=patch('rule.schema_fields',return_value=(FIELDS,PK,FK));self.p.start()
 def tearDown(self):self.p.stop()
 def test_simple_count_to_full_entity_enumeration(self):
  prev=contract('SELECT COUNT(*) FROM customers','x','How many customers are there?');self.assertEqual(prev['entity'],'customers')
  p=reference_proposal('SELECT details FROM customers LIMIT 4','x','Show those four customers details',prev);self.assertEqual(p['sql'],'SELECT details FROM customers');self.assertIn('customer_id',p['current_keys'])
 def test_repaired_group_count_creates_identity_contract(self):
  prev=contract('SELECT COUNT(*) FROM (SELECT p.customer_id FROM customer_policies p GROUP BY p.customer_id HAVING COUNT(*)>1) AS counted_entities','x','How many customers had more than one policy?');self.assertEqual(prev['entity'],'customers')
  p=reference_proposal('SELECT c.customer_id,c.details FROM customers c JOIN customer_policies p ON c.customer_id=p.customer_id GROUP BY c.customer_id HAVING COUNT(*)>1 LIMIT 4','x','Give those four customers details',prev);self.assertIsNotNone(p);self.assertNotIn('LIMIT',p['sql'])
 def test_explicit_sample_and_other_entity_abstain(self):
  prev=contract('SELECT COUNT(*) FROM customers','x','How many customers are there?')
  self.assertIsNone(reference_proposal('SELECT details FROM customers LIMIT 4','x','Give any of those four customers details',prev))
  self.assertIsNone(reference_proposal('SELECT policy_id FROM customer_policies LIMIT 4','x','Give those four policies',prev))
 def test_same_count_different_identity_sets_rejected(self):
  c=sqlite3.connect(':memory:');c.executescript("CREATE TABLE customers(customer_id INTEGER PRIMARY KEY,details TEXT);INSERT INTO customers VALUES(1,'a'),(2,'b'),(3,'c'),(4,'d');")
  prev=contract('SELECT COUNT(*) FROM customers WHERE customer_id <= 2','x','How many customers are there?')
  p=reference_proposal('SELECT details FROM customers WHERE customer_id > 2 LIMIT 2','x','Show those two customers details',prev)
  with patch('rule.execute',side_effect=lambda sql,db:c.execute(sql).fetchall()):self.assertIsNone(proof('SELECT details FROM customers WHERE customer_id > 2 LIMIT 2',p,'x',0,[]))
  c.close()
 def test_matching_identities_truncation_in_eight_copies(self):
  def make(n):
   c=sqlite3.connect(':memory:');c.execute('CREATE TABLE customers(customer_id INTEGER PRIMARY KEY,details TEXT)');c.executemany('INSERT INTO customers VALUES (?,?)',[(i,str(i)) for i in range(1,n+1)]);return c
  original=make(2);prev=contract('SELECT COUNT(*) FROM customers','x','How many customers are there?')
  sql='SELECT details FROM customers LIMIT 2';p=reference_proposal(sql,'x','Show those two customers details',prev)
  with patch('rule.execute',side_effect=lambda s,db:original.execute(s).fetchall()),patch('gen.build',side_effect=lambda *args:make(4)):
   result=proof(sql,p,'x',0,[]);self.assertEqual(result['proof']['truncating_copies'],8)
  original.close()
if __name__=='__main__':unittest.main()
