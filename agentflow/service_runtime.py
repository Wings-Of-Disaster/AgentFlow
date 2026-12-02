"""Load pinned author service methods for a shared, read-only service session.

Only inspected author class/function definitions are executed here, never model
output. A future isolated pipeline backend can expose these sessions to generated
code. The module itself is not a Python sandbox or an execution backend.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sqlite3

from .service_baselines.data_service import load_catalog
from .service_workloads import DATABASE_HASH


SOURCE_HASHES = {
    'utilities.py': 'e4dfe2b724570160cd7a9192eec13174b27d3d97659dcae6a7a21c8f86b522d5',
    'human_resources/employee.py': '5032aca2b93ccbaf7124e601f1e03a0786564be30009d117c64a7827dbcaf6f5',
    'human_resources/position.py': '7fd901dc4e09188a6d55bd0b88427800254eb4ed048d714f9d3892a24f4d69e4',
    'human_resources/location.py': '891b84794f36c7dca2130a7fefa4d83dae8972317f27b837c145f4aefebff9d5',
}


def _definitions(root, filename, namespace):
    raw = (root / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[filename]:
        raise ValueError(f'Unexpected author service version: {filename}')
    tree = ast.parse(raw)
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(tree, filename, 'exec'), namespace)


def table_from_frame(frame):
    # pandas handles its own scalar/NaN conversion; preserve numeric values,
    # column order, row order, duplicates, and empty-table width.
    split = json.loads(frame.to_json(orient='split', double_precision=15))
    return {'columns': split['columns'], 'rows': split['data']}


class AuthorServiceSession:
    """Execute original service call methods; record every success and failure.

    Connections use SQLite read-only mode. Allowed services are enforced before
    invocation; no service selection, parameter correction, or retries are added.
    """
    def __init__(self, upstream_root, *, allowed_services=None):
        import pandas as pd
        self.root = Path(upstream_root) / 'src/data_service_bird'
        self.database = self.root / 'human_resources/human_resources.sqlite'
        if hashlib.sha256(self.database.read_bytes()).hexdigest() != DATABASE_HASH:
            raise ValueError('Unexpected author database version')
        namespace = {'pd': pd, 'sqlite3': sqlite3, 'inspect': inspect}
        _definitions(self.root, 'utilities.py', namespace)
        for name in ('employee', 'location', 'position'):
            _definitions(self.root, f'human_resources/{name}.py', namespace)
        self.catalog, self.parameters = load_catalog(self.database.parent)
        for row in self.catalog:
            row['service_id'] = row['class_name']
        self.classes = {row['service_id']: namespace[row['class_name']] for row in self.catalog}
        self.allowed = set(self.classes) if allowed_services is None else set(allowed_services)
        if not self.allowed <= self.classes.keys():
            raise ValueError('Unknown allowed service')
        self.calls = []

    def call(self, service_id, arguments):
        event = {'service_id': service_id, 'arguments': copy.deepcopy(arguments), 'status': 'error'}
        self.calls.append(event)
        try:
            if service_id not in self.allowed:
                raise ValueError('Service is not in the selected plan')
            if not isinstance(arguments, dict):
                raise ValueError('Service arguments must be an object')
            instance = self.classes[service_id]()
            instance.connection = sqlite3.connect(self.database.resolve().as_uri() + '?mode=ro', uri=True)
            try:
                # Keep the author's filtering/SQL construction unchanged; only
                # supply a read-only connection rather than its relative path.
                frame = instance.call(**arguments)
            finally:
                instance.close_connection()
            event.update(status='ok', row_count=len(frame))
            return frame
        except Exception as exc:
            event['error'] = f'{type(exc).__name__}: {exc}'
            raise


class PublicServiceTools:
    """Native tool interface to the original services, shared by all runners."""
    def __init__(self, upstream_root):
        self.session = AuthorServiceSession(upstream_root)
        self.graded_success = False

    def specs(self, flatten=False):
        # Author parameters are already flat. Arrays stay arrays under L1.
        result = []
        for service in self.session.catalog:
            properties = {
                item.split(':')[0]: {
                    'type': 'array', 'items': {'anyOf': [{'type': 'string'}, {'type': 'number'}]},
                    'minItems': 2, 'maxItems': 2,
                } for item in service['input_parameters']
            }
            result.append({'type': 'function', 'function': {
                'name': service['service_id'], 'description': service['detailed_description'],
                'parameters': {'type': 'object', 'properties': properties, 'additionalProperties': False},
            }})
        return result

    def dispatch(self, name, arguments, nest_flat_args=False):
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
            frame = self.session.call(name, args)
            return json.dumps(table_from_frame(frame), ensure_ascii=False), False
        except Exception as exc:
            return json.dumps({'error': f'{type(exc).__name__}: {exc}'}), True

    def task_success(self):
        return self.graded_success
