"""Offline preparation of the pinned ICWS author's public service tasks.

This is an evaluation adaptation, not the author's evaluation metric. Model
inputs and SQL references are separate. Nothing here invokes a model or runs
generated programs. The upstream directory named 'test' overlaps its train file.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .service_baselines.data_service import load_catalog

TASK_HASH = '7f25491386a169950bb3a0844d946e92e83c6c9f5c6a67ed4fcabdcf8a7c3964'
DATABASE_HASH = '9cc6021a63b07908765954f922f86c4f335706a54b956e7c401f8f0c23aaa6f2'


def _verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected public workload version: {path.name}')


def load_human_resources(upstream_root):
    """Return public cases separately from evaluator-only reference SQL.

    Preserve every original question and evidence string, including typos.
    Stable IDs refer to the original zero-based file index. No paraphrases or
    synthetic tasks are introduced.
    """
    src = Path(upstream_root) / 'src'
    task_path = src / 'queries/test/human_resources.json'
    db_path = src / 'data_service_bird/human_resources/human_resources.sqlite'
    _verify(task_path, TASK_HASH)
    _verify(db_path, DATABASE_HASH)
    cases, references = [], {}
    for index, row in enumerate(json.loads(task_path.read_text())):
        task_id = f'icws2025-human-resources-{index:03d}'
        cases.append({'id': task_id, 'question': row['question'],
                      'evidence': row['evidence'], 'db_id': row['db_id']})
        references[task_id] = row['SQL']
    return cases, references, db_path


def reference_table(database, sql, *, timeout_seconds=5.0):
    """Execute evaluator SQL read-only, with bounded execution time.

    Only SELECT, column reads, and ordinary SQL functions are allowed. No
    reference SQL or answer values should be passed to an agent.
    """
    deadline = time.monotonic() + timeout_seconds
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK
                            if action in allowed else sqlite3.SQLITE_DENY)
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cursor = conn.execute(sql)
        if cursor.description is None:
            raise ValueError('Reference must return a table')
        return {'columns': [col[0] for col in cursor.description],
                'rows': [list(row) for row in cursor.fetchall()]}


def grade_table(actual, expected, *, ordered):
    """Exact values, positional columns, duplicate-sensitive row comparison.

    Column aliases are ignored; column count is required even for empty tables.
    The task protocol must explicitly choose ordered or unordered comparison.
    No coercion, rounding, column permutation search, or LLM judge is applied.
    This helper alone does not validate service use or successful execution.
    """
    width = len(expected['columns'])
    if len(actual['columns']) != width:
        return False
    if any(len(row) != width for row in actual['rows']):
        return False
    candidate = [tuple(row) for row in actual['rows']]
    reference = [tuple(row) for row in expected['rows']]
    return candidate == reference if ordered else Counter(candidate) == Counter(reference)


def audit(upstream_root):
    cases, references, database = load_human_resources(upstream_root)
    src = Path(upstream_root) / 'src'
    training = json.loads((src / 'queries/train.json').read_text())
    train_questions = {row['question'] for row in training}
    catalog, _ = load_catalog(database.parent)
    evaluations = []
    for case in cases:
        try:
            table = reference_table(database, references[case['id']])
            evaluations.append({'id': case['id'], 'reference_status': 'executed',
                                'row_count': len(table['rows']),
                                'column_count': len(table['columns'])})
        except (sqlite3.Error, ValueError) as exc:
            evaluations.append({'id': case['id'], 'reference_status': 'error',
                                'error': str(exc)})
    smoke_ids = [case['id'] for case in sorted(
        cases, key=lambda case: hashlib.sha256(case['id'].encode()).hexdigest())[:3]]
    return {
        'source': 'https://github.com/AdrianoRean/data_service_composition',
        'source_commit': '1a4a0bdf3b3dd9cb13d218484f9791f0c76f2f3d',
        'task_file_sha256': TASK_HASH, 'database_sha256': DATABASE_HASH,
        'task_count': len(cases), 'service_count': len(catalog),
        'exact_question_train_overlap': sum(c['question'] in train_questions for c in cases),
        'training_policy': 'Exclude the entire human_resources database from any training/example pool.',
        'split_label': 'Author-distributed service workload; not an independent held-out BIRD test split.',
        'reference_checks': evaluations,
        'smoke_task_ids': smoke_ids,
        'smoke_selection': 'First three by SHA256(task_id), before any model evaluation.',
        'paid_api_calls': 0,
        'ready_for_paid_comparison': False,
        'remaining': [
            'Common service executor and output-table interface for all methods.',
            'DHGL graph-to-execution parameter binding and disjoint length-estimation examples.',
            'Original word2vec and BERT weights.',
            'Freeze task-specific row-order rules and equal public samples.',
            'Specify common model, request/token limits, and current unit prices before estimating cost.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in (
        'task_count', 'service_count', 'exact_question_train_overlap',
        'paid_api_calls', 'ready_for_paid_comparison')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
