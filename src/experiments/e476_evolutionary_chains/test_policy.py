import unittest
from policy import operation, route


def actions(pattern):
    evidence = [('error' if g == '!' else 'unknown' if g == '?' else
                 'empty' if g == '_' else 'ok', g, []) for g in pattern]
    return route(list(pattern), evidence)


class PolicyTests(unittest.TestCase):
    def test_error_receives_runner_and_both_modes_protect_runner(self):
        a = actions('aaaabb!')
        self.assertEqual(set(a), {6})
        self.assertEqual(a[6]['donor'], 4)
        self.assertEqual(operation('evo', a[6]), 'm2')
        self.assertIsNone(operation('m3', a[6]))

    def test_crowded_peak_and_weak_recipient_are_disjoint(self):
        a = actions('aaaaab_')
        self.assertEqual(set(a), {4, 6})
        self.assertEqual(a[6]['reason'], 'empty')
        self.assertEqual(operation('m1', a[6]), 'm1')
        self.assertEqual(operation('evo', a[4]), 'm3')
        self.assertIsNone(operation('x', a[4]))

    def test_no_unique_nonempty_peak(self):
        for pattern in ('aaabbb!', '____ab!', 'ab!c?de', '!!!!!!!'):
            self.assertFalse(actions(pattern))

    def test_unknowns_and_multi_vote_minorities_survive(self):
        self.assertEqual(set(actions('aaaaab?')), {4, 5})
        self.assertEqual(set(actions('aaaaa__')), {4})
        self.assertEqual(set(actions('aaaaabb')), {4})
        self.assertEqual(set(actions('aaabcd?')), set())

    def test_explorer_prefers_literal_duplicate(self):
        sqls = ['SELECT 1', 'SELECT 2', 'SELECT 1', 'SELECT 3', 'SELECT 4', 'c', 'b']
        vals = [('ok', g, []) for g in 'aaaaabc']
        self.assertEqual(route(sqls, vals)[2]['role'], 'explore')


if __name__ == '__main__':
    unittest.main()
