"""Offline evaluator checks; scripted replies are not experiment results."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentflow.service_comparison import TrialClient, TrialRequestLimit, prepare, run


class CountingClient:
    def __init__(self):
        self.calls = 0

    def chat(self, **request):
        self.calls += 1
        return {}


class LimitTests(unittest.TestCase):
    def test_author_recall_accepts_literal_list_without_executing_code(self):
        from agentflow.service_baselines.dhgl import _parse_steps
        self.assertEqual(_parse_steps('["First step", \'Second step\']'), ['First step', 'Second step'])
        with self.assertRaises((ValueError, SyntaxError)):
            _parse_steps("__import__('os').getcwd()")

    def test_auxiliary_and_regular_requests_share_trial_limit(self):
        recorder = CountingClient()
        client = TrialClient(recorder, 2)
        client.chat(messages=[{'role': 'user', 'content': 'summary'}])
        client.chat(messages=[{'role': 'user', 'content': 'answer'}])
        with self.assertRaises(TrialRequestLimit):
            client.chat(messages=[])
        self.assertEqual(recorder.calls, 2)
        TrialClient(recorder, 1).chat(messages=[])
        self.assertEqual(recorder.calls, 3)


SOURCE = os.environ.get('AGENTFLOW_DATA_SERVICE_SOURCE')
DHGL_SOURCE = os.environ.get('AGENTFLOW_DHGL_SOURCE')


def config(variants):
    task_id = 'icws2025-human-resources-045'
    return {'provider': 'openai', 'model': 'fixture', 'variants': variants,
            'task_ids': [task_id], 'row_order': {task_id: False},
            'max_output_tokens': 500, 'input_token_ceiling': 20000,
            'max_requests': 20, 'max_requests_per_task': 4,
            'max_context_tokens': 12000, 'max_result_chars': 4000,
            'max_cost_usd': 1, 'timeout_seconds': 5,
            'pricing': {'model': 'fixture', 'cache_hit': 1, 'cache_miss': 1, 'output': 1}}


def reply(message):
    return {'choices': [{'message': message}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}


class ScriptedClient:
    api_key = ''

    def __init__(self, replies):
        self.replies = iter(replies)
        self.inputs = []

    def chat(self, **request):
        self.inputs.append(request)
        return reply(next(self.replies))


@unittest.skipUnless(SOURCE, 'Pinned public author services required')
class PublicProtocolTests(unittest.TestCase):
    def test_public_samples_have_three_rows_and_no_evaluator_sql(self):
        prepared = prepare(SOURCE, config(['naive', 'agentflow', 'u_fold']))
        public = prepared['public_inputs']
        self.assertEqual(len(public['samples']), 3)
        self.assertNotIn('reference', public)
        self.assertNotIn('SQL', public)
        self.assertEqual(len(public['graph']), 2)
        for sample in public['samples']:
            self.assertEqual(len(sample['table_data_samples'].splitlines()), 4)

    @unittest.skipUnless(DHGL_SOURCE, 'Pinned DHGL source required')
    def test_length_pool_uses_only_author_annotations_from_other_domain(self):
        settings = config(['dhgl'])
        settings['dhgl_source'] = DHGL_SOURCE
        public = prepare(SOURCE, settings)['public_inputs']
        self.assertGreater(len(public['training_tasks']), 5)
        self.assertTrue(all(set(t) == {'confirmed_task', 'action_id_list'} for t in public['training_tasks']))
        self.assertEqual(len(public['length_pool_provenance']['sha256']), 64)

    def test_native_result_requires_service_execution(self):
        answer = {'role': 'assistant', 'content': json.dumps({'columns': ['city'],
                    'rows': [['Denver'], ['Salt Lake City'], ['Los Angeles']]})}
        client = ScriptedClient([answer])
        settings = config(['naive'])
        settings['output_columns'] = {settings['task_ids'][0]: ['locationcity']}
        with tempfile.TemporaryDirectory() as tmp:
            report = run(SOURCE, Path(tmp), settings, backend=client)
            rows = json.loads((Path(tmp) / 'results.json').read_text())
            self.assertTrue(rows[0]['answer_correct'])
            self.assertFalse(rows[0]['success'])
            self.assertEqual(report['model_requests'], 1)
            self.assertIn('table_data_samples', client.inputs[0]['messages'][0]['content'])
            self.assertIn('Required output table columns', client.inputs[0]['messages'][-1]['content'])

    def test_limit_failure_does_not_erase_paid_calls_or_skip_next_variant(self):
        client = ScriptedClient([{'role': 'assistant', 'content': 'Summary'},
                                 {'role': 'assistant', 'content': '{}'}])
        settings = config(['u_fold', 'naive'])
        settings['max_requests_per_task'] = 1
        with tempfile.TemporaryDirectory() as tmp:
            report = run(SOURCE, Path(tmp), settings, backend=client)
            rows = json.loads((Path(tmp) / 'results.json').read_text())
            self.assertEqual(report['actual_task_trials'], 2)
            self.assertEqual(rows[0]['error_type'], 'TrialRequestLimit')
            self.assertEqual(rows[0]['model_requests'], 1)
            self.assertEqual(report['model_requests'], 2)

    def test_resume_retains_completed_method_failure_without_retesting(self):
        settings = config(['naive'])
        client = ScriptedClient([{'role': 'assistant', 'content': '{}'}])
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / 'first', Path(tmp) / 'second'
            run(SOURCE, first, settings, backend=client)
            resumed = {**settings, 'resume_from': str(first)}
            report = run(SOURCE, second, resumed, backend=ScriptedClient([]))
            self.assertEqual(report['model_requests'], 0)
            self.assertEqual(report['retained_prior_trials_without_api'], 1)
            self.assertEqual(report['covered_trials_including_prior'], 1)


if __name__ == '__main__':
    unittest.main()
