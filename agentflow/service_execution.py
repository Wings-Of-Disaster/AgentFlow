"""Shared service execution contracts and the explicit DHGL execution adaptation.

DHGL's author algorithm supplies a graph, not invocation arguments or a final
answer. The optional binder below adds ONE separately recorded model request.
It is not part of the original DHGL algorithm. Generated Python must be handed
to an isolated backend supplied by the experiment; this module never execs it.
"""
from __future__ import annotations

import copy
import json

from .service_baselines.ufold import _text


BINDING_INSTRUCTION = (
    'Implement the supplied service plan for the user request. Return exactly one '
    'python code block defining pipeline_function(), with no required arguments. '
    'Use the listed service classes via from data_services.<module> import <class_name>. '
    'Instantiate each service, open_connection(), call() with the arguments described '
    'in the catalog, and close_connection(). Use every selected service and no other '
    'service. Respect the directed dependencies in the plan. Bind arguments from '
    'the request, public evidence, samples, and returned service data. Compute the '
    'answer from those returned data using Python or pandas. Return a pandas DataFrame '
    'or a list of dictionaries. Do not change the selected services or their '
    'dependencies. Do not access a database directly or fabricate observations.'
)


def validate_plan(plan, catalog):
    """Validate the graph without repairing it; preserve the original node order."""
    by_id = {row['service_id']: row for row in catalog}
    if len(by_id) != len(catalog):
        raise ValueError('Duplicate catalog service IDs')
    ids = [node['id'] for node in plan['nodes']]
    if not ids or len(ids) != len(set(ids)) or any(i not in by_id for i in ids):
        raise ValueError('Plan contains empty, duplicate, or unknown service IDs')
    parents = {i: set() for i in ids}
    for edge in plan['edges']:
        source, target = edge['source'], edge['target']
        if source not in parents or target not in parents or source == target:
            raise ValueError('Plan has an invalid edge')
        parents[target].add(source)
    pending, done = set(ids), set()
    while pending:
        ready = {i for i in pending if parents[i] <= done}
        if not ready:
            raise ValueError('Plan contains a directed cycle')
        done.update(ready)
        pending.difference_update(ready)
    return [copy.deepcopy(by_id[i]) for i in ids]


def parse_pipeline(text):
    """Unwrap one Python fence only; invalid output is not repaired or retried."""
    text = text.strip()
    if not text.startswith('```python\n') or not text.endswith('```') or text.count('```') != 2:
        raise ValueError('Expected exactly one Python code block')
    code = text[len('```python\n'):-3].strip()
    if not code:
        raise ValueError('Empty pipeline')
    return code


def validate_execution(execution, selected_ids, edges=()):
    """Check backend-produced trace and table shape, not answer correctness.

    The backend must generate the trace outside model-controlled return values.
    First successful calls must respect each graph dependency. Repeated calls
    remain visible and are never removed from cost or failure records.
    """
    if execution.get('status') != 'completed':
        raise ValueError('Pipeline execution did not complete')
    first = {}
    for index, event in enumerate(execution['service_calls']):
        service = event['service_id']
        if service not in selected_ids or event['status'] != 'ok':
            raise ValueError('Execution called an unselected service or had a service error')
        first.setdefault(service, index)
    if set(first) != set(selected_ids):
        raise ValueError('Execution did not call every selected service')
    for edge in edges:
        if first[edge['source']] >= first[edge['target']]:
            raise ValueError('Execution violated a directed dependency')
    table = execution['table']
    if (not isinstance(table['columns'], list) or not isinstance(table['rows'], list)
            or any(not isinstance(row, list) or len(row) != len(table['columns'])
                   for row in table['rows'])):
        raise ValueError('Execution returned an invalid table')


class PlanBinder:
    """A fixed one-shot execution adapter, with no search or corrective retry."""
    def __init__(self, client, model, *, max_tokens, emit=None):
        if max_tokens < 1:
            raise ValueError('An explicit positive output cap is required')
        self.client, self.model, self.max_tokens = client, model, max_tokens
        self.emit = emit or (lambda event: None)
        self.responses = []

    def bind(self, query, plan, catalog, *, evidence, samples):
        selected = validate_plan(plan, catalog)
        payload = {
            'query': query, 'evidence': evidence, 'samples': samples,
            'services': selected,
            'plan': {'nodes': [node['id'] for node in plan['nodes']],
                     'edges': [{'source': e['source'], 'target': e['target']}
                               for e in plan['edges']]},
        }
        response = self.client.chat(
            model=self.model, temperature=0.0, tools=None, max_tokens=self.max_tokens,
            messages=[{'role': 'system', 'content': BINDING_INSTRUCTION},
                      {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}])
        self.responses.append(response)
        self.emit({'type': 'service_baseline_response', 'method': 'dhgl_execution_adapter',
                   'stage': 'parameter_binding_and_assembly', 'response': response})
        return parse_pipeline(_text(response))


class DHGLExecutionAdapter:
    """Compose the untouched planner with explicit binding and shared execution.

    executor(code, selected_catalog) returns status/table/service_calls. Its
    preflight() MUST verify isolated execution availability before any API call.
    It must expose only selected services and must not mount reference answers.
    No default executor or host-Python fallback is provided.
    """
    name = 'dhgl_author_with_execution_adapter'

    def __init__(self, planner, binder, executor):
        if planner.model != binder.model or planner.client is not binder.client:
            raise ValueError('Planner and binder must use the same model and recorded client')
        self.planner, self.binder, self.executor = planner, binder, executor

    def run(self, query, services, graph, training_tasks, catalog, *, evidence, samples):
        self.executor.preflight()
        plan = self.planner.run(query, services, graph, training_tasks)
        selected = validate_plan(plan, catalog)
        code = self.binder.bind(query, plan, catalog, evidence=evidence, samples=samples)
        execution = self.executor(code, selected)
        result = {'method': self.name, 'plan': plan, 'code': code, 'execution': execution,
                  'execution_validated': False, 'task_success': None,
                  'adaptation': 'one_shot_parameter_binding_and_assembly_no_tuning'}
        try:
            validate_execution(execution, {node['id'] for node in plan['nodes']}, plan['edges'])
        except (KeyError, TypeError, ValueError) as exc:
            result['execution_error'] = str(exc)
        else:
            result['execution_validated'] = True
        return result
