"""Fixed local fixtures only; no model calls or model-generated code execution."""
import copy
import json
import os
from types import SimpleNamespace
import unittest

from agentflow.service_execution import (
    DHGLExecutionAdapter, PlanBinder, validate_execution, validate_plan,
)


PLAN = {'nodes': [{'id': 'GetDataFromEmployee'}, {'id': 'GetDataFromLocation'}],
        'edges': [{'source': 'GetDataFromEmployee', 'target': 'GetDataFromLocation'}]}
CATALOG = [{'service_id': name, 'class_name': name} for name in (
    'GetDataFromEmployee', 'GetDataFromLocation', 'GetDataFromPosition')]


class FixedClient:
    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, **request):
        self.calls.append(copy.deepcopy(request))
        return {'choices': [{'message': {'content': self.text}}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}


class BindingTests(unittest.TestCase):
    def test_binder_uses_selected_graph_and_records_one_request(self):
        client = FixedClient('```python\ndef pipeline_function():\n    return []\n```')
        binder = PlanBinder(client, 'fixture', max_tokens=200)
        binder.bind('Find offices', PLAN, CATALOG, evidence='', samples=[])
        self.assertEqual(len(client.calls), 1)
        payload = json.loads(client.calls[0]['messages'][1]['content'])
        self.assertEqual([s['service_id'] for s in payload['services']],
                         ['GetDataFromEmployee', 'GetDataFromLocation'])
        self.assertNotIn('GetDataFromPosition', json.dumps(payload))
        self.assertEqual(len(binder.responses), 1)

    def test_invalid_binding_is_charged_without_retry(self):
        client = FixedClient('broken')
        binder = PlanBinder(client, 'fixture', max_tokens=200)
        with self.assertRaises(ValueError):
            binder.bind('Find offices', PLAN, CATALOG, evidence='', samples=[])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(binder.responses), 1)

    def test_cycles_and_unknown_nodes_fail_before_binding_request(self):
        client = FixedClient('unused')
        binder = PlanBinder(client, 'fixture', max_tokens=200)
        cyclic = copy.deepcopy(PLAN)
        cyclic['edges'].append({'source': 'GetDataFromLocation', 'target': 'GetDataFromEmployee'})
        unknown = {'nodes': [{'id': 'unknown'}], 'edges': []}
        for plan in (cyclic, unknown):
            with self.assertRaises(ValueError):
                binder.bind('Find offices', plan, CATALOG, evidence='', samples=[])
        self.assertEqual(client.calls, [])

    def test_trace_rejects_missing_extra_failed_and_reordered_calls(self):
        ids = ['GetDataFromEmployee', 'GetDataFromLocation']
        good = {'status': 'completed', 'table': {'columns': ['x'], 'rows': [[1]]},
                'service_calls': [{'service_id': i, 'status': 'ok'} for i in ids]}
        validate_execution(good, set(ids), PLAN['edges'])
        bad = []
        for calls in (good['service_calls'][:1], good['service_calls'][::-1],
                      good['service_calls'] + [{'service_id': 'GetDataFromPosition', 'status': 'ok'}]):
            bad.append({**good, 'service_calls': calls})
        failed = copy.deepcopy(good)
        failed['service_calls'][0]['status'] = 'error'
        bad.append(failed)
        for execution in bad:
            with self.assertRaises(ValueError):
                validate_execution(execution, set(ids), PLAN['edges'])

    def test_missing_isolation_fails_before_planning_or_binding(self):
        client = FixedClient('unused')
        planner = SimpleNamespace(model='fixture', client=client)
        binder = PlanBinder(client, 'fixture', max_tokens=200)

        class UnavailableExecutor:
            def preflight(self):
                raise RuntimeError('Isolation unavailable')

        adapter = DHGLExecutionAdapter(planner, binder, UnavailableExecutor())
        with self.assertRaisesRegex(RuntimeError, 'Isolation unavailable'):
            adapter.run('Query', [], [], [], CATALOG, evidence='', samples=[])
        self.assertEqual(client.calls, [])


SOURCE = os.environ.get('AGENTFLOW_DATA_SERVICE_SOURCE')


@unittest.skipUnless(SOURCE, 'Original author checkout required')
class AuthorExecutionTests(unittest.TestCase):
    def test_original_service_filter_and_error_trace(self):
        from agentflow.service_runtime import AuthorServiceSession
        from agentflow.service_workloads import reference_table
        session = AuthorServiceSession(SOURCE, allowed_services=['GetDataFromEmployee'])
        frame = session.call('GetDataFromEmployee', {'performance': ['Good', 'EQUAL']})
        expected = reference_table(session.database, "SELECT * FROM employee WHERE performance = 'Good'")
        self.assertEqual(len(frame), len(expected['rows']))
        self.assertGreater(len(frame), 0)
        with self.assertRaises(ValueError):
            session.call('GetDataFromLocation', {})
        with self.assertRaises(TypeError):
            session.call('GetDataFromEmployee', {'nonexistent_parameter': 1})
        self.assertEqual([c['status'] for c in session.calls], ['ok', 'error', 'error'])

    def test_fixed_pipeline_connects_binding_services_and_result(self):
        from agentflow.service_runtime import AuthorServiceSession, table_from_frame
        from agentflow.service_workloads import grade_table, reference_table

        # Handwritten constant fixture. Never execute arbitrary client output.
        code = ('def pipeline_function():\n'
                '    employees = service_call("GetDataFromEmployee", {})\n'
                '    locations = service_call("GetDataFromLocation", {})\n'
                '    joined = employees.merge(locations, on="locationID")\n'
                '    return joined[["firstname", "lastname", "locationcity"]]')
        client = FixedClient('```python\n' + code + '\n```')
        session = AuthorServiceSession(SOURCE)

        class FixedFixtureExecutor:
            def preflight(self):
                pass  # This fixture permits only the exact handwritten literal.

            def __call__(self, received_code, catalog):
                if received_code != code:
                    raise ValueError('Fixture code mismatch; refusing host execution')
                self.session = AuthorServiceSession(
                    SOURCE, allowed_services=[s['service_id'] for s in catalog])
                namespace = {'__builtins__': {}, 'service_call': self.session.call}
                exec(code, namespace)
                frame = namespace['pipeline_function']()
                return {'status': 'completed', 'table': table_from_frame(frame),
                        'service_calls': self.session.calls}

        planner = SimpleNamespace(model='fixture', client=client,
                                  run=lambda *args: copy.deepcopy(PLAN))
        adapter = DHGLExecutionAdapter(planner, PlanBinder(client, 'fixture', max_tokens=200),
                                       FixedFixtureExecutor())
        result = adapter.run('Fixture office lookup', [], [], [], session.catalog,
                             evidence='', samples=[])
        expected = reference_table(session.database,
                                   'SELECT firstname, lastname, locationcity FROM employee '
                                   'JOIN location USING (locationID)')
        self.assertTrue(grade_table(result['execution']['table'], expected, ordered=False))
        self.assertTrue(result['execution_validated'])
        self.assertIsNone(result['task_success'])  # No benchmark result claimed.
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result['method'], 'dhgl_author_with_execution_adapter')


if __name__ == '__main__':
    unittest.main()
