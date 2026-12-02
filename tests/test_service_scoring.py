import unittest
from agentflow.service_scoring import table_matches


class ScoringTests(unittest.TestCase):
    def test_precision_rule_accepts_cents_but_not_wrong_values_or_counts(self):
        def table(value):
            return {'columns': ['x'], 'rows': [[value]]}
        self.assertTrue(table_matches(table(14583.33), table(14583.333333333334), ordered=False))
        self.assertFalse(table_matches(table(14583.32), table(14583.333333333334), ordered=False))
        self.assertFalse(table_matches(table(3.004), table(3), ordered=False))
        self.assertFalse(table_matches(table('14583.33'), table(14583.333333333334), ordered=False))
        self.assertTrue(table_matches(table(25000), table('US$25,000.00'), ordered=False))
        self.assertFalse(table_matches(table(25001), table('US$25,000.00'), ordered=False))

    def test_duplicates_and_row_order_are_preserved(self):
        a = {'columns': ['x'], 'rows': [[1], [1]]}
        b = {'columns': ['x'], 'rows': [[1], [2]]}
        self.assertFalse(table_matches(a, b, ordered=False))
        self.assertTrue(table_matches({'columns': ['x'], 'rows': [[2], [1]]}, b, ordered=False))
        self.assertFalse(table_matches({'columns': ['x'], 'rows': [[2], [1]]}, b, ordered=True))


if __name__ == '__main__':
    unittest.main()
