"""Author-code adapter for ICWS 2025 Data Service Composition in CPS.

Original templates, fenced-code parser, and BERT typo correction are loaded
unchanged from the pinned author checkout. Only transport, paths, and input
plumbing are supplied here. No retry search, prompt changes, or tuning.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .ufold import _text


SOURCE_HASHES = {
    'templates.py': 'f1632a0b16ec2be45d494c99b7ae5818dad4101c17f3c25dad8e575badcf9f5c',
    'pipeline_chain.py': '45fe388877d511e91c049906acdab831f700558fd1bddf647347dbd054d38459',
    'main.py': '9ba263b46abb2883ba4a7d019cf02218cadf4ec8c9463bceba3f2149d8f11ecc',
}


def _tree(root, name):
    path = Path(root) / 'src' / name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError(f'Unrecognized Data Service Composition source: {name}')
    return ast.parse(data, filename=str(path))


def author_corrector(root, tokenizer, bert_model):
    """Unchanged author BERT functions, with caller-provided original weights.

    Use bert-base-uncased, not a substitute or a fine-tuned compressor. No
    automatic model download or alternative similarity implementation.
    """
    import torch
    from sklearn.metrics.pairwise import cosine_similarity
    tree = _tree(root, 'main.py')
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LLMAgent')
    names = {'bert_cosine_similarity', 'check_word_simliarity', 'correct_obvious_word_mistake'}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(torch=torch, cosine_similarity=cosine_similarity, deepcopy=deepcopy, re=re)
    module = ast.Module(body=[cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), 'author_llm_agent', 'exec'), namespace)
    instance = namespace['LLMAgent']()
    instance.bert_tokenizer, instance.bert_model, instance.verbose = tokenizer, bert_model, False
    return instance


def load_catalog(directory):
    """Read original service descriptions without executing service modules.

    No questions, reference SQL, generated answers, or result files are read.
    """
    catalog, parameters = [], []
    for path in sorted(Path(directory).glob('*.py')):
        for cls in ast.parse(path.read_text()).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            fields = {}
            for n in cls.body:
                if (isinstance(n, ast.Assign) and len(n.targets) == 1
                        and isinstance(n.targets[0], ast.Name)
                        and n.targets[0].id in ('description', 'call_parameters_list')):
                    fields[n.targets[0].id] = ast.literal_eval(n.value)
            if 'description' in fields:
                desc = fields['description']
                desc['class_name'] = cls.name
                catalog.append(desc)
                parameters.extend(fields.get('call_parameters_list', []))
    if not catalog:
        raise ValueError('No original service descriptions found')
    return catalog, parameters


class DataServiceComposition:
    """Original all-services pipeline generation branch, with original correction.

    Public evidence and optional database sample rows are inputs; reference SQL
    is deliberately not an input. The original ground-truth-service branch is
    an oracle condition and is not used. Runtime execution is caller-supplied,
    so importing this module never launches generated Python or an API request.
    """
    name = 'data_service_composition_author'

    def __init__(self, upstream_root, client, model, corrector, *, max_tokens,
                 mode='wo_pipeline_view', emit=None):
        if mode not in ('wo_pipeline_view', 'wo_pipeline', 'in_action'):
            raise ValueError('Unsupported author pipeline mode')
        if max_tokens < 1 or not callable(getattr(corrector, 'correct_obvious_word_mistake', None)):
            raise ValueError('An explicit output cap and author BERT corrector are required')
        templates = {}
        for node in _tree(upstream_root, 'templates.py').body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                templates[node.targets[0].id] = ast.literal_eval(node.value)
        tree = _tree(upstream_root, 'pipeline_chain.py')
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CustomOutputParser')
        namespace = {'BaseOutputParser': object}
        module = ast.Module(body=[cls], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), 'author_output_parser', 'exec'), namespace)
        self.parser = namespace['CustomOutputParser']()
        template_name = {'wo_pipeline_view': 'TEMPLATE_WITHOUT_PIPELINE_BUT_VIEW',
                         'wo_pipeline': 'TEMPLATE_WITHOUT_PIPELINE', 'in_action': 'TEMPLATE_IN_ACTION'}[mode]
        self.template = templates[template_name]
        self.service_section = templates['IN_ACTION_DATA_SERVICE_SECTION' if mode == 'in_action' else 'DATA_SERVICE_SECTION']
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.mode, self.corrector = mode, corrector
        self.emit = emit or (lambda event: None)
        self.responses = []

    def generate(self, query, catalog, call_parameters, *, evidence='', samples=None):
        if self.mode == 'wo_pipeline_view' and samples is None:
            raise ValueError('The original view condition requires public database samples')
        prompt = self.template.format(
            query=query, data_services=json.dumps(catalog, indent=4),
            DATA_SERVICE_SECTION=self.service_section, evidence=evidence, data_samples=samples)
        response = self.client.chat(model=self.model,
                                    messages=[{'role': 'user', 'content': prompt}],
                                    tools=None, max_tokens=self.max_tokens, temperature=0.0)
        self.responses.append(response)
        self.emit({'type': 'service_baseline_response', 'method': self.name, 'response': response})
        action, fenced = self.parser.parse(_text(response))
        # Same prefix removal and correction call as the original get_chain.
        raw_code = fenced.strip()[len('python'):].strip()
        code = self.corrector.correct_obvious_word_mistake(
            raw_code, call_parameters, similarity_treshold=0.9)
        return {'method': self.name, 'query': query, 'mode': self.mode,
                'action': action, 'raw_code': raw_code, 'code': code,
                'execution_validated': False}

    def run(self, query, catalog, call_parameters, *, executor, evidence='', samples=None):
        result = self.generate(query, catalog, call_parameters, evidence=evidence, samples=samples)
        # The executor owns isolation and service state. A generated function is
        # not itself a completed service task. Correctness needs the common judge.
        result['execution'] = executor(result['code'], catalog)
        return result
