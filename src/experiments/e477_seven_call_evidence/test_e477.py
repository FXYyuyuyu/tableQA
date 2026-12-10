import unittest

from e477_components import bound, population, transplant
from e477_common import execute, wave_gate
from waves import difference, probe_decision


class EvidenceTests(unittest.TestCase):
    def test_population_ignores_projection_but_retains_qualifying_conditions(self):
        args=('sparc','flight_2')
        a="SELECT f.Airline FROM airlines AS f WHERE f.Country = 'USA'"
        b="SELECT UID FROM airlines WHERE Country = 'USA'"
        c="SELECT UID FROM airlines WHERE Country = 'France'"
        self.assertIsNotNone(population(*args,a))
        self.assertEqual(population(*args,a),population(*args,b))
        self.assertNotEqual(population(*args,a),population(*args,c))
        self.assertIsNone(population(*args,'SELECT DISTINCT UID FROM airlines'))
        self.assertIsNone(population(*args,'SELECT UID FROM airlines LIMIT 1'))

    def test_transplant_keeps_private_projection(self):
        args=('sparc','flight_2')
        donor="SELECT UID FROM airlines WHERE Country = 'USA'"
        receiver="SELECT Airline FROM airlines WHERE Country = 'France'"
        peers=[bound(*args,donor)]*5
        result=transplant(*args,receiver,peers,execute(*args,receiver))
        self.assertIsNotNone(result)
        self.assertIn('airline',result[0].lower())
        self.assertEqual(result[1],['filters'])

    def test_gate_measures_first_wave_only(self):
        sql=['SELECT 1','SELECT 99','SELECT 2','SELECT 99','SELECT 2','SELECT 1','SELECT 3']
        state,groups=wave_gate('sparc','flight_2',sql)
        self.assertEqual(state,'weak')
        self.assertEqual(groups,[[0,5],[2,4],[6]])

    def test_arbiter_uses_current_question_and_all_changed_clauses(self):
        a='SELECT UID FROM airlines'
        b="SELECT Airline FROM airlines WHERE country='France'"
        choices={'A':{'sql':a},'C':{'sql':b}}
        d={'C':difference(a,b)}
        self.assertEqual(probe_decision(
            '{"choice":"C","quote":"all flight IDs","checked":["filters","projection"]}',
            'Show the airlines in France?',choices,a,d),(None,None))
        self.assertEqual(probe_decision(
            '{"choice":"C","quote":"airlines in France","checked":["projection"]}',
            'Show the airlines in France?',choices,a,d),(None,None))
        self.assertEqual(probe_decision(
            '{"choice":"C","quote":"airlines in France","checked":["filters","projection"]}',
            'Show the airlines in France?',choices,a,d)[0],b)


if __name__=='__main__':
    unittest.main()
