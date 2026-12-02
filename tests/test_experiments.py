from __future__ import annotations

import copy
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from agentflow.core import (AgentFlowRunner, ContextBuilder, FailureInjector, FaultProfile,
    LayerConfig, MockServiceTools, OpenAICompatClient, heal_tool_pairs, usage_from_response)
from agentflow.recording import BudgetExceeded, Journal, RecordingClient, atomic_json
from agentflow.cli import DEFAULT_CONFIG, FixtureClient, main
from agentflow.tasks import TASKS, requirements
from agentflow.workflows import Requirements, valid_fixture, validate_workflow


class WorkflowTests(unittest.TestCase):
    def test_diagnostic_names_are_not_a_workflow(self):
        tools = MockServiceTools()
        self.assertFalse(tools.validate_artifact_text('auth payment inventory shipping notify'))
        _, error = tools.dispatch('compose_workflow', '{"workflow":{"name":"bad","steps":[]}}')
        self.assertTrue(error)
        self.assertFalse(tools.task_success())

    def test_every_scenario_has_a_feasible_solution(self):
        for task in TASKS:
            with self.subTest(task=task):
                r = requirements(task, 30)
                report = validate_workflow(json.dumps(valid_fixture(r)), r)
                self.assertTrue(report.ok, report.diagnostics)
                if task == 'compensation':
                    self.assertEqual(report.execution[-2:], ['refund_payment', 'release_inventory'])
                    self.assertFalse(report.state['paid'])
                    self.assertFalse(report.state['reserved'])

    def test_dependency_order_is_executed(self):
        workflow = valid_fixture()
        workflow['steps'] = ['auth', 'shipping', 'inventory', 'payment', 'notify']
        report = validate_workflow(json.dumps(workflow))
        self.assertFalse(report.ok)
        self.assertTrue(any('dependency' in s for s in report.diagnostics))

    def test_cost_sla_region_and_retry_must_match_active_requirements(self):
        r = requirements('constraints', 30)
        for key, value in [('max_cost', 0.10), ('min_sla', 100), ('region', 'us'),
                           ('retry', {'attempts': 1, 'backoff': 'fixed'}),
                           ('retry', {'attempts': 3, 'backoff': 'fixed'})]:
            workflow = valid_fixture(r)
            workflow['constraints'][key] = value
            self.assertFalse(validate_workflow(json.dumps(workflow), r).ok)

    def test_reject_invalid_types_unknown_services_and_duplicates(self):
        for content in ['{}', '[]', '{"workflow":null}', '{"name":"bad","steps":[1]}',
                        '{"name":"bad","steps":["fake"]}', '{"name":"bad","steps":["auth","auth"]}',
                        '{"name":"bad","steps":["auth"],"constraints":{"max_cost":NaN}}']:
            self.assertFalse(validate_workflow(content).ok)
        workflow = valid_fixture()
        workflow['constraints'] = {'max_cost': True}
        self.assertFalse(validate_workflow(json.dumps(workflow)).ok)

    def test_shipping_failure_requires_ordered_compensation(self):
        r = requirements('compensation', 30)
        workflow = valid_fixture(r)
        workflow['compensation'].reverse()
        self.assertFalse(validate_workflow(json.dumps(workflow), r).ok)

    def test_flat_arguments_round_trip_into_validator(self):
        tools = MockServiceTools()
        result, error = tools.dispatch('compose_workflow', json.dumps({'workflow.name': 'checkout', 'workflow.steps': valid_fixture()['steps']}))
        self.assertFalse(error, result)
        self.assertTrue(tools.task_success())


class ContextAndFaultTests(unittest.TestCase):
    def test_fixed_prefix_does_not_depend_on_turn_number(self):
        context = ContextBuilder('fixed', LayerConfig(False, False, False))
        context.append_user('hello')
        self.assertEqual(context.messages(1), context.messages(2))
        with self.assertRaises(ValueError):
            ContextBuilder('fixed', LayerConfig(), context_strategy='timestamp')

    def test_raw_context_never_truncates_or_summarizes_tool_results(self):
        context = ContextBuilder('fixed', LayerConfig(), max_context_tokens=1, max_result_chars=1)
        context.append_user('read')
        call = {'id': 'one', 'function': {'name': 'f', 'arguments': '{}'}}
        context.append_assistant({'tool_calls': [call]})
        result = 'Complete observation ' * 500
        context.append_tool(call, result)
        self.assertFalse(context.maybe_compact())
        self.assertEqual(context.messages(1)[-1]['content'], result)

    def test_pairing_drops_duplicate_results(self):
        messages = [{'role': 'assistant', 'tool_calls': [{'id': 'x'}]},
                    {'role': 'tool', 'tool_call_id': 'x', 'content': 'a'},
                    {'role': 'tool', 'tool_call_id': 'x', 'content': 'a'}]
        self.assertEqual(len(heal_tool_pairs(messages)), 2)

    def test_dropout_exposure_is_paired_for_flat_and_nested_schemas(self):
        profile = FaultProfile(schema_dropout=1, seed=17)
        observed = []
        for flat in (False, True):
            injector = FailureInjector(profile, True)
            args = {'workflow.steps': ['auth']} if flat else {'workflow': {'steps': ['auth']}}
            msg = {'tool_calls': [{'function': {'name': 'compose_workflow', 'arguments': json.dumps(args)}}]}
            _, stats = injector.mutate_response(msg, 1, flat)
            self.assertEqual(stats.schema_dropout, 1)
            observed.append(injector.last_event)
        self.assertEqual(observed[0], observed[1])

    def test_ineligible_responses_do_not_shift_the_fault_schedule(self):
        profile = FaultProfile.realistic(17)
        a, b = FailureInjector(profile, True), FailureInjector(profile, True)
        a.mutate_response({'content': 'hello'}, 1, True)
        b.mutate_response({'tool_calls': [{'function': {'name': 'f', 'arguments': '{}'}}]}, 1, False)
        a.mutate_response({'content': 'next'}, 2, True)
        b.mutate_response({'content': 'next'}, 2, False)
        self.assertEqual(a.last_event['scheduled'], b.last_event['scheduled'])

    def test_controller_does_not_read_injector_labels(self):
        class NoCalls:
            calls = 0
            def chat(self, **kwargs):
                self.calls += 1
                return {'choices': [{'message': {'content': 'No tool calls'}}], 'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}
        client = NoCalls()
        runner = AgentFlowRunner(client, MockServiceTools(), LayerConfig(), 'fixed', fault_profile=FaultProfile(context_degradation_turn=1), inject_failures=True)
        runner.run_turn('continue', 1)
        self.assertEqual(client.calls, 1)
        self.assertEqual(runner.retries, 0)


class AccountingTests(unittest.TestCase):
    def settings(self):
        settings = json.loads(DEFAULT_CONFIG.read_text())
        settings['request_delay_seconds'] = 0
        return settings

    def test_missing_cache_is_distinct_from_zero_cache(self):
        missing = usage_from_response({'usage': {'prompt_tokens': 10, 'completion_tokens': 2}})
        zero = usage_from_response({'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'prompt_cache_hit_tokens': 0}})
        self.assertFalse(missing.cache_available)
        self.assertTrue(zero.cache_available)
        self.assertFalse(usage_from_response({}).available)
        self.assertFalse(usage_from_response({'usage': {'prompt_tokens': 10, 'completion_tokens': 1, 'prompt_cache_hit_tokens': 12}}).accounting_valid)

    def test_incomplete_request_consumes_reservation_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            journal = Journal(Path(temp))
            journal.append({'type': 'request_started', 'request_id': 'old', 'reservation_usd': 0.3})
            journal.path.write_bytes(journal.path.read_bytes() + b'{broken')
            recorder = RecordingClient(None, Journal(Path(temp)), self.settings())
            self.assertAlmostEqual(recorder.committed_cost, 0.3)
            self.assertTrue(recorder.incomplete_cost)
            self.assertEqual(len(journal.read()), 1)

    def test_budget_blocks_before_backend_call(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = self.settings(); settings['max_cost_usd'] = 0
            recorder = RecordingClient(None, Journal(Path(temp)), settings)
            with self.assertRaises(BudgetExceeded):
                recorder.chat(settings['model'], [])
            self.assertEqual(recorder.calls, 0)

    def test_secret_redaction_handles_quotes_and_newlines(self):
        with tempfile.TemporaryDirectory() as temp:
            secret = 'key"\nprivate'
            journal = Journal(Path(temp), [secret])
            journal.append({'type': 'fixture', 'value': secret})
            self.assertEqual(journal.read()[0]['value'], '[REDACTED]')

    def test_missing_usage_stops_and_retains_response(self):
        class Missing:
            def chat(self, **kwargs):
                return {'choices': [{'message': {'content': 'done'}}]}
        with tempfile.TemporaryDirectory() as temp:
            settings = self.settings()
            journal = Journal(Path(temp))
            recorder = RecordingClient(Missing(), journal, settings)
            with self.assertRaises(RuntimeError):
                recorder.chat(settings['model'], [])
            self.assertEqual(journal.read()[-1]['type'], 'request_finished')
            self.assertFalse(journal.read()[-1]['cost_complete'])
            self.assertGreater(recorder.committed_cost, 0)


class EndToEndTests(unittest.TestCase):
    def invoke(self, args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(args)

    def test_fixture_collection_report_and_resume_do_not_duplicate_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'run'
            args = ['offline', '--out', str(out), '--tasks', 'checkout', '--configs', 'agentflow', '--seeds', '17', '--max-turns', '3']
            self.assertEqual(self.invoke(args), 0)
            before = (out / 'events.jsonl').read_bytes()
            self.assertEqual(self.invoke(args + ['--resume']), 0)
            self.assertEqual(before, (out / 'events.jsonl').read_bytes())
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['kind'], 'offline_fixture')
            self.assertFalse(summary['sessions'][0]['success'])  # A partial smoke is not a completed task.
            self.assertTrue((out / 'table.tex').exists())
            self.assertEqual(self.invoke(args + ['--resume', '--context-tokens', '1']), 1)

    def test_all_five_full_tasks_execute_with_fixture_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'run'
            args = ['offline', '--out', str(out), '--configs', 'agentflow', '--seeds', '17']
            self.assertEqual(self.invoke(args), 0)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(len(summary['sessions']), 5)
            self.assertTrue(all(row['success'] for row in summary['sessions']))

    def test_http_request_shape_and_local_endpoint(self):
        bodies = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                bodies.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                payload = {'choices': [{'message': {'content': 'done'}}], 'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}
                self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(payload).encode())
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}'
            client = OpenAICompatClient(api_key='fixture', base_url=url)
            client.chat('deepseek-flash', [{'role': 'user', 'content': 'hi'}])
            self.assertEqual(bodies[0][0], '/v1/chat/completions')
            self.assertEqual(bodies[0][1]['thinking'], {'type': 'disabled'})
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_live_cli_against_loopback_backend_saves_redacted_records(self):
        backend = FixtureClient(MockServiceTools())
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append(self.headers.get('Authorization'))
                body.pop('thinking', None)
                body.pop('tool_choice', None)
                response = backend.chat(**body)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', {'DEEPSEEK_API_KEY': 'fixture-api-key', 'AGENTFLOW_BASE_URL': ''}):
                out = Path(temp) / 'run'
                args = ['run', '--out', str(out), '--tasks', 'checkout', '--configs', 'agentflow',
                        '--seeds', '17', '--max-turns', '3', '--base-url', f'http://127.0.0.1:{server.server_port}']
                self.assertEqual(self.invoke(args), 0)
                report = json.loads((out / 'summary.json').read_text())
                self.assertEqual(report['kind'], 'live_model_evaluation')
                self.assertEqual(report['accounting']['requests_started'], 9)
                self.assertEqual(set(seen), {'Bearer fixture-api-key'})
                self.assertNotIn('fixture-api-key', (out / 'events.jsonl').read_text())
                self.assertNotIn(f'http://127.0.0.1:{server.server_port}', (out / 'manifest.json').read_text())
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_plan_needs_no_credentials(self):
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(self.invoke(['plan']), 0)
            self.assertEqual(self.invoke(['check']), 2)


if __name__ == '__main__':
    unittest.main()
