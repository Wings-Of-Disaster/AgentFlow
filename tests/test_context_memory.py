import copy
import json
import random
import unittest

from agentflow.context_memory import FORMATS, pack_snapshot, unpack_snapshot


class ContextMemoryTests(unittest.TestCase):
    def snapshot(self, results):
        return {'user_requests': [{'position': 0, 'request': 'Keep all rows, including duplicates.'}],
                'functions': [{'name': 'read', 'arguments': '{"order":"original"}'}],
                'results': results,
                'tool_observations': [{'function_index': 0, 'result_index': i,
                                       'positions': [i * 4 + 2]} for i in range(len(results))]}

    def test_sharing_keeps_order_duplicates_types_and_exact_bytes(self):
        rows = [[True, 'one'], [1, 'one'], [1.0, 'one'], [None, '中文\n"\\']]
        results = [json.dumps({'columns': ['id', 'value'], 'rows': subset}, **style)
                   for style in FORMATS.values()
                   for subset in [rows, [rows[3], rows[0], rows[3]], []]]
        original = self.snapshot(results)
        before = copy.deepcopy(original)
        packed = pack_snapshot(original)
        self.assertEqual(original, before)
        self.assertEqual(len(packed['tables']), 1)
        self.assertEqual(len(packed['tables'][0]['rows']), 4)
        self.assertEqual(packed['results'][1]['rows'], [3, 0, 3])
        self.assertEqual(unpack_snapshot(packed), original)

    def test_noncanonical_error_or_ambiguous_json_is_verbatim(self):
        results = [
            'network failed: incomplete {',
            '{"columns":["x"],"rows":[[1e1000]]}',
            '{"columns":["x"],"rows":[[NaN]]}',
            '{"columns":["x"],"rows":[[-0]]}',
            '{"columns":["x"],"rows":[[1]],"rows":[[2]]}',
            '{"columns":["x"],"rows":[[1]],"error":"partial"}',
            '{"rows": [], "columns": ["x"]}',
            '{"columns": ["x"], "rows": [[1, 2]]}',
            '{"columns": [1], "rows": [[2]]}',
            '{"table": 0, "rows": [0]}',
        ]
        snapshot = self.snapshot(results)
        self.assertEqual(pack_snapshot(snapshot), snapshot)
        self.assertEqual(unpack_snapshot(pack_snapshot(snapshot)), snapshot)

    def test_distinct_schemas_and_modified_values_are_preserved(self):
        results = [json.dumps({'columns': columns, 'rows': rows}) for columns, rows in [
            (['balance'], [[100], [99]]), (['balance'], [[99], [98]]),
            (['count'], [[100], [99]]), (['balance', 'balance'], [[100, 100]])]]
        snapshot = self.snapshot(results)
        packed = pack_snapshot(snapshot)
        self.assertEqual(len(packed['tables']), 3)
        self.assertEqual(packed['tables'][0]['rows'], [[100], [99], [98]])
        self.assertEqual(unpack_snapshot(packed), snapshot)

    def test_randomized_observed_subsets_roundtrip_without_losing_events(self):
        rng = random.Random(67213)
        rows = [[i, rng.choice([None, True, False, '中文', '\\n', '"', 1.25])] for i in range(20)]
        results = []
        for _ in range(100):
            selected = [rng.choice(rows) for _ in range(rng.randrange(30))]
            style = rng.choice(list(FORMATS.values()))
            results.append(json.dumps({'columns': ['id', 'value'], 'rows': selected}, **style))
        snapshot = self.snapshot(results)
        packed = pack_snapshot(snapshot)
        self.assertLess(len(json.dumps(packed)), len(json.dumps(snapshot)))
        self.assertEqual(unpack_snapshot(packed), snapshot)


if __name__ == '__main__':
    unittest.main()
