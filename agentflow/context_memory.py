"""Lossless row dictionaries for observed tabular service results.

Only canonical JSON table strings that can be reconstructed byte for byte are
eligible. Other results (including errors and unusual JSON) stay verbatim.
This is a representation of observations, never a cache of tool executions.
"""
from __future__ import annotations

import copy
import json


TABLE_GUIDE = (
    ' For a result with table and rows indices, use tables[table].columns and '
    'select tables[table].rows in the listed order, keeping duplicates. '
    'format only specifies the original JSON spacing/escaping, not data.'
)

FORMATS = {
    'spaced_ascii': dict(ensure_ascii=True),
    'spaced_unicode': dict(ensure_ascii=False),
    'compact_ascii': dict(ensure_ascii=True, separators=(',', ':')),
    'compact_unicode': dict(ensure_ascii=False, separators=(',', ':')),
}


def _key(value):
    # JSON keys keep booleans, integers and floats distinct (unlike Python ==).
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _table(text):
    def reject_constant(value):
        raise ValueError(value)

    try:
        value = json.loads(text, parse_constant=reject_constant)
        if not isinstance(value, dict) or list(value) != ['columns', 'rows']:
            return None
        columns, rows = value['columns'], value['rows']
        if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
            return None
        if not isinstance(rows, list) or not all(isinstance(r, list) and len(r) == len(columns) for r in rows):
            return None
        for name, options in FORMATS.items():
            if json.dumps(value, allow_nan=False, **options) == text:
                return value, name
    except (ValueError, TypeError, RecursionError):
        pass
    return None


def pack_snapshot(snapshot: dict) -> dict:
    """Pool identical schemas and rows, retaining order/multiplicity per result.

    The caller compares the complete rendered candidate with the unpooled
    candidate; dictionaries with little reuse can cost more and are not forced.
    """
    packed = copy.deepcopy(snapshot)
    tables, table_ids, row_ids = [], {}, []
    for i, text in enumerate(snapshot['results']):
        parsed = _table(text)
        if parsed is None:
            continue
        value, style = parsed
        schema = _key(value['columns'])
        if schema not in table_ids:
            table_ids[schema] = len(tables)
            tables.append({'columns': value['columns'], 'rows': []})
            row_ids.append({})
        table_id = table_ids[schema]
        indices = []
        for row in value['rows']:
            key = _key(row)
            if key not in row_ids[table_id]:
                row_ids[table_id][key] = len(tables[table_id]['rows'])
                tables[table_id]['rows'].append(row)
            indices.append(row_ids[table_id][key])
        packed['results'][i] = {'table': table_id, 'rows': indices, 'format': style}
    if tables:
        packed['tables'] = tables
    return packed


def unpack_snapshot(snapshot: dict) -> dict:
    """Reconstruct the original snapshot, including exact result strings."""
    expanded = copy.deepcopy(snapshot)
    tables = expanded.pop('tables', [])
    for i, result in enumerate(expanded['results']):
        if isinstance(result, str):
            continue
        table = tables[result['table']]
        value = {'columns': table['columns'], 'rows': [table['rows'][j] for j in result['rows']]}
        expanded['results'][i] = json.dumps(value, allow_nan=False, **FORMATS[result['format']])
    return expanded
