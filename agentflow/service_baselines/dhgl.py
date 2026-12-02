"""Run pinned DHGL author functions with transport and wiring fixes only.

https://github.com/Felicity155/DHGL, commit
c7b7413c4c83cbab7b54ab71f71fc05d4dcf489e.

The upstream source stays in a separate checkout. No source is redistributed
here. AST loading avoids its import-time downloads and environment overwrites.
Recall parameters, scoring, top-5 seeds, and greedy expansion are unchanged.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

from .ufold import _text


SOURCE_HASHES = {
    'stage1_decompose.py': '5cd87c884fd11b13f0910e06f7887fb4cb419ee91715f4ed8d7516ba54362231',
    'stage2_recall.py': '7463bd49c46af854ff1c00f5e88490eeac51d919f6aae20cb34ee0afa458c65b',
    'stage3_construct.py': '04909d72b42204967d84191a871d91d33411e68a020e2e0f0333716b720f09ed',
    'get_reference_len.py': '3ea3fd903c574387c2eb239106b5a2ae950ceace0840325c34ce5a79e10794ad',
}


def _parse_steps(text):
    text = text.strip()
    if text.startswith('```json\n') and text.endswith('```'):
        text = text[8:-3].strip()
    try:
        steps = json.loads(text)
    except ValueError:
        # The original recall prompt interpolates a Python repr of its list,
        # so a literal list with single quotes also matches the requested format.
        # literal_eval accepts data only; it never executes response code.
        steps = ast.literal_eval(text)
    if not isinstance(steps, list) or not steps or any(not isinstance(s, str) or not s.strip() for s in steps):
        raise ValueError('DHGL requires a nonempty JSON list of subtask strings')
    return steps


class _WiringFixes(ast.NodeTransformer):
    """Fix missing Q and JSON parsing; do not change prompts or search policy."""
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'recall_llm' and len(node.args) == 3:
            node.args.append(ast.Name(id='Q', ctx=ast.Load()))
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if node.name in ('decompose_task', 'recall_llm'):
            body = []
            for statement in node.body:
                if (isinstance(statement, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'steps' for t in statement.targets)):
                    statement.value = ast.parse('_parse_steps(response.content)', mode='eval').body
                # The old split-on-newline parser deleted boundary items. JSON
                # parsing already excludes brackets, so retain every actual item.
                if isinstance(statement, ast.If) and any(isinstance(n, ast.Delete) for n in ast.walk(statement)):
                    continue
                body.append(statement)
            node.body = body
        return node


def _load_functions(path, namespace, *, fixes=False, assignments=()):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[path.name]:
        raise ValueError(f'Unrecognized DHGL source version: {path.name}')
    tree = ast.parse(raw, filename=str(path))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) or (
        isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id in assignments for t in n.targets))]
    if fixes:
        tree = _WiringFixes().visit(tree)
    ast.fix_missing_locations(tree)
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


class _Transport:
    def __init__(self, owner):
        self.owner = owner

    def __call__(self, prompt):
        return self.invoke(input=prompt)

    def invoke(self, input, **unused):
        response = self.owner.client.chat(
            model=self.owner.model, messages=[{'role': 'user', 'content': input}],
            tools=None, temperature=0.0, max_tokens=self.owner.max_tokens)
        self.owner.responses.append(response)
        self.owner.emit({'type': 'service_baseline_response', 'method': 'dhgl_author',
                         'response': response})
        return SimpleNamespace(content=_text(response))


class DHGL:
    """Original three-stage plan construction with its default recall settings.

    Pass genuine GoogleNews word2vec vectors; no automatic alternative embedding
    is used. The client must record and budget all generation calls. Training
    examples are used only by the author's nearest-five length estimator, not
    for tuning. Returned graph construction is not a claim of service execution.
    """
    name = 'dhgl_author'

    def __init__(self, upstream_root, client, model, word_vectors, *, max_tokens, emit=None):
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.emit = emit or (lambda event: None)
        self.responses = []
        if max_tokens < 1:
            raise ValueError('max_tokens must be positive')
        root = Path(upstream_root) / 'ForTaskBench' / 'DHGL'
        common = dict(np=np, re=re, json=json, TfidfVectorizer=TfidfVectorizer,
                      cosine_similarity=cosine_similarity, word2vec_model=word_vectors,
                      ChatOpenAI=lambda **kwargs: _Transport(self), _parse_steps=_parse_steps)
        self.decompose = _load_functions(root / 'stage1_decompose.py', dict(common),
                                         fixes=True, assignments=('example_response_format',))
        self.recall = _load_functions(root / 'stage2_recall.py', dict(common), fixes=True)
        self.construct = _load_functions(root / 'stage3_construct.py', dict(common))
        self.length = _load_functions(root / 'get_reference_len.py', dict(common))

    def run(self, query, services, graph, training_tasks):
        if not isinstance(query, str) or not query.strip() or not services:
            raise ValueError('A query and nonempty public service catalog are required')
        if len(training_tasks) < 5:
            raise ValueError('Author length estimator requires five separate training examples')
        if any(t['confirmed_task'] == query for t in training_tasks):
            raise ValueError('Evaluation query appears in the length-estimation training split')
        # Do not accept target labels/cached answers through a task record.
        task = {'confirmed_task': query}
        task['decomposed_task'] = self.decompose['decompose_task'](query)
        task = self.recall['process_single_task'](task, copy.deepcopy(services))
        subtasks = task['recall_final_subtasks']
        if len(subtasks) < 2:
            raise ValueError('Author dual-channel construction requires at least two subtasks')
        # The source stage 2 writes a different schema from what stage 3 reads.
        task['recall_results'] = [{'recalled_task': subtasks}]
        similarity = self.length['calculate_similarity']
        vectors = self.length['word2vec_model']
        nearest = sorted(training_tasks,
                         key=lambda t: similarity(query, t['confirmed_task'], vectors),
                         reverse=True)[:5]
        # Same formula as get_reference_len.py; never use this test task's length.
        task['recom_num'] = int(sum(len(t['action_id_list']) for t in nearest) / 5)
        nodes, edges = self.construct['process_task'](task, copy.deepcopy(services), copy.deepcopy(graph))
        return {
            'method': self.name, 'query': query,
            'decomposed_task': task['decomposed_task'], 'recalled_subtasks': subtasks,
            'predicted_length': task['recom_num'],
            'nodes': [{k: v for k, v in n.items() if k != 'vector'} for n in nodes],
            'edges': edges, 'execution_validated': False,
        }
