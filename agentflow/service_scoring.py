"""Transparent secondary scoring after reviewing all 59 original questions.

Original strict SQL scores are never overwritten. This separate evaluator fixes
identified reference defects and allows declared numeric presentation precision.
It does not change model prompts or inspect answers to choose a reference.
"""
from datetime import datetime
import math
import re

from .service_workloads import reference_table


AUDIT = {
    '000': 'Salary strings sorted lexicographically instead of numerically.',
    '014': 'Office zip-code listing contains duplicate rows from the employee join; accept either listing convention.',
    '024': 'Salary strings sorted lexicographically instead of numerically.',
    '025': 'Question asks who and requests SSN; accept SSN alone or the author full-name-plus-SSN schema.',
    '028': 'Salary strings sorted lexicographically instead of numerically.',
    '033': 'Question says US$1,000,000 and no more than; evidence/SQL says less than US$100,000. Excluded from secondary accuracy.',
    '034': 'Hire dates sorted as text instead of chronological dates.',
    '044': 'Salary strings sorted lexicographically instead of numerically.',
    '049': 'Reference omits the requested Account Representative position filter.',
    '056': 'Question asks performance status but reference selects state.',
}


def audited_references(database, task_id, original_sql):
    suffix = task_id.rsplit('-', 1)[-1]
    sql = original_sql
    if suffix == '033':
        return None
    if suffix in ('000', '044'):
        sql = sql.replace('ORDER BY salary', "ORDER BY CAST(REPLACE(SUBSTR(salary, 4), ',', '') AS REAL)")
    if suffix in ('024', '028'):
        sql = sql.replace('ORDER BY T1.salary', "ORDER BY CAST(REPLACE(SUBSTR(T1.salary, 4), ',', '') AS REAL)")
    if suffix == '049':
        sql += " AND T2.positiontitle = 'Account Representative'"
    if suffix == '056':
        sql = sql.replace('T2.state', 'T1.performance')
    if suffix == '034':
        rows = reference_table(database, 'SELECT salary, hiredate FROM employee')['rows']
        earliest = min(rows, key=lambda row: datetime.strptime(row[1], '%m/%d/%y'))
        return [{'columns': ['salary'], 'rows': [[earliest[0]]]}]
    table = reference_table(database, sql)
    alternatives = [table]
    if suffix == '014':
        alternatives.append({'columns': table['columns'], 'rows': [list(row) for row in dict.fromkeys(map(tuple, table['rows']))]})
    if suffix == '025':
        alternatives.append({'columns': ['ssn'], 'rows': [[row[-1]] for row in table['rows']]})
    return alternatives


def _equal(a, b):
    # Counts/identifiers remain exact; two-decimal presentation is accepted only
    # against nonintegral reference floats (money/percentages in this workload).
    if a == b:
        return True
    if isinstance(b, str) and re.fullmatch(r'(?:US)?\$[\d,]+(?:\.\d+)?', b):
        expected = float(b.replace('US', '').replace('$', '').replace(',', ''))
        if type(a) in (int, float):
            candidate = a
        elif isinstance(a, str) and re.fullmatch(r'(?:(?:US)?\$)?[\d,]+(?:\.\d+)?', a):
            candidate = float(a.replace('US', '').replace('$', '').replace(',', ''))
        else:
            return False
        return math.isfinite(candidate) and abs(candidate - expected) <= 0.005 + 1e-9
    if isinstance(b, float) and math.isfinite(b) and not b.is_integer() and type(a) in (int, float):
        return math.isfinite(a) and abs(a - b) <= 0.005 + 1e-9
    return False


def table_matches(actual, expected, *, ordered):
    width = len(expected['columns'])
    if len(actual['columns']) != width or len(actual['rows']) != len(expected['rows']):
        return False
    if any(len(row) != width for row in actual['rows']):
        return False
    def match(a, b):
        return all(_equal(x, y) for x, y in zip(a, b))
    if ordered:
        return all(match(a, b) for a, b in zip(actual['rows'], expected['rows']))
    # Bipartite matching preserves multiplicity and avoids greedy tolerance
    # matches stealing the only compatible partner of another row.
    edges = [[j for j, ref in enumerate(expected['rows']) if match(row, ref)] for row in actual['rows']]
    owners = {}
    def augment(index, visited):
        for candidate in edges[index]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in owners or augment(owners[candidate], visited):
                owners[candidate] = index
                return True
        return False
    return all(augment(i, set()) for i in range(len(edges)))


def audit_description():
    return {'kind': 'secondary_reference_audit_v1', 'reviewed_original_questions': 59,
            'audit_notes': AUDIT, 'excluded_from_secondary_accuracy': ['icws2025-human-resources-033'],
            'numeric_rule': 'Absolute tolerance 0.005 + 1e-9 for nonintegral reference floats and explicitly currency-prefixed reference values; other values exact. Currency references accept equivalent numeric-dollar presentation.',
            'primary_records': 'Original SQL strict scores and raw responses remain unchanged.',
            'timing': 'All questions reviewed before five-method main run; review prompted by a sequential-pilot discrepancy.'}
