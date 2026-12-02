import os
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agentflow.service_workloads import audit, grade_table, load_human_resources, reference_table


class TableJudgeTests(unittest.TestCase):
    def test_duplicate_rows_and_order_are_not_discarded(self):
        expected = {'columns': ['x'], 'rows': [[1], [1], [2]]}
        reordered = {'columns': ['alias'], 'rows': [[2], [1], [1]]}
        self.assertTrue(grade_table(reordered, expected, ordered=False))
        self.assertFalse(grade_table(reordered, expected, ordered=True))
        self.assertFalse(grade_table({'columns': ['x'], 'rows': [[1], [2]]}, expected, ordered=False))

    def test_empty_table_still_requires_correct_width(self):
        expected = {'columns': ['a', 'b'], 'rows': []}
        self.assertFalse(grade_table({'columns': ['a'], 'rows': []}, expected, ordered=False))
        self.assertTrue(grade_table({'columns': ['c', 'd'], 'rows': []}, expected, ordered=False))

    def test_reference_connection_rejects_mutations(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / 'test.sqlite'
            with closing(sqlite3.connect(db)) as conn:
                conn.execute('CREATE TABLE t (x INTEGER)')
                conn.execute('INSERT INTO t VALUES (3)')
                conn.commit()
            for sql in ['DELETE FROM t', 'DROP TABLE t', "ATTACH ':memory:' AS extra"]:
                with self.assertRaises(sqlite3.DatabaseError):
                    reference_table(db, sql)
            self.assertEqual(reference_table(db, 'SELECT x FROM t')['rows'], [[3]])


@unittest.skipUnless(os.environ.get('AGENTFLOW_DATA_SERVICE_SOURCE'), 'Original author checkout required')
class PublicWorkloadTests(unittest.TestCase):
    def test_public_inputs_do_not_include_reference_labels(self):
        cases, references, _ = load_human_resources(os.environ['AGENTFLOW_DATA_SERVICE_SOURCE'])
        self.assertEqual(len(cases), 59)
        for case in cases:
            self.assertEqual(set(case), {'id', 'question', 'evidence', 'db_id'})
            self.assertIn(case['id'], references)

    def test_all_author_references_execute_and_overlap_is_reported(self):
        report = audit(os.environ['AGENTFLOW_DATA_SERVICE_SOURCE'])
        self.assertEqual(report['exact_question_train_overlap'], 59)
        self.assertTrue(all(row['reference_status'] == 'executed' for row in report['reference_checks']))
        self.assertEqual(len(report['smoke_task_ids']), 3)
        self.assertFalse(report['ready_for_paid_comparison'])
        self.assertEqual(report['paid_api_calls'], 0)


if __name__ == '__main__':
    unittest.main()
