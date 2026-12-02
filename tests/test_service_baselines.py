"""Offline wiring checks only. Fixtures are not experimental model outputs."""
import copy
import io
import json
import os
from pathlib import Path
from contextlib import redirect_stdout
import unittest
from types import SimpleNamespace

from agentflow.protocol import validate_pairs
from agentflow.service_baselines.ufold import UFold, UFoldRunner


def response(text):
    return {'choices': [{'message': {'role': 'assistant', 'content': text}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5,
                      'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': 10}}


class ScriptedFixture:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def chat(self, **request):
        self.calls.append(copy.deepcopy(request))
        return response(next(self.outputs))


def interaction():
    return [
        {'role': 'system', 'content': 'Service policy'},
        {'role': 'user', 'content': 'Find a hotel'},
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'one', 'type': 'function', 'function': {'name': 'search', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'one', 'name': 'search',
         'content': 'Hotel A costs 100\nHotel B costs 80\n'},
        {'role': 'assistant', 'content': 'Two hotels are available.'},
        {'role': 'user', 'content': 'Only consider B.'},
    ]


class UFoldChecks(unittest.TestCase):
    def test_full_source_retained_and_old_observation_recoverable(self):
        client = ScriptedFixture(['Want B', '[[2,2]]', 'Now want A', '[[1,1]]'])
        policy = UFold(client, 'fixture', [], max_tokens=200)
        raw = interaction()
        before = copy.deepcopy(raw)
        out = policy.transform(raw)
        self.assertEqual(raw, before)
        self.assertIn('Hotel B costs 80', out[1]['content'])
        self.assertNotIn('Hotel A costs 100', out[1]['content'])
        self.assertEqual(out[-1], raw[-1])
        raw += [{'role': 'assistant', 'content': 'B selected.'},
                {'role': 'user', 'content': 'Actually compare A again.'}]
        out = policy.transform(raw)
        memory = json.loads(out[1]['content'].split('\n', 1)[1])
        self.assertEqual(memory['selected_observations'][0]['text'], 'Hotel A costs 100\n')
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(policy.history, raw)

    def test_inner_calls_are_not_refolded_and_protocol_stays_valid(self):
        client = ScriptedFixture(['Want B', '[[2,2]]'])
        policy = UFold(client, 'fixture', [], max_tokens=200)
        raw = interaction()
        policy.transform(raw)
        added = [{'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'two', 'type': 'function', 'function': {'name': 'book', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'two', 'content': 'Booked B'}]
        out = policy.transform(raw + added)
        validate_pairs(out)
        self.assertEqual(out[-2:], added)
        self.assertEqual(len(client.calls), 2)

    def test_invalid_extraction_is_recorded_and_not_silently_repaired(self):
        client = ScriptedFixture(['Want B', '[[2,99]]'])
        policy = UFold(client, 'fixture', [], max_tokens=200)
        with self.assertRaises(ValueError):
            policy.transform(interaction())
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(policy.responses), 2)
        self.assertIsNone(policy.memory)

    def test_rejects_rewritten_raw_history(self):
        policy = UFold(ScriptedFixture(['Want B', '[]']), 'fixture', [], max_tokens=200)
        raw = interaction()
        policy.transform(raw)
        raw[1]['content'] = 'Changed earlier request'
        with self.assertRaises(ValueError):
            policy.transform(raw)

    def test_runner_bills_both_fold_calls_and_agent(self):
        from agentflow.core import MockServiceTools
        client = ScriptedFixture(['Pending task', '[]', 'Answer'])
        runner = UFoldRunner(client, MockServiceTools(), 'Service policy',
                             model='fixture', folding_max_tokens=200)
        runner.run_turn('Request', 0)
        self.assertEqual(len(client.calls), 3)
        self.assertTrue(all(call['temperature'] == 0.0 for call in client.calls))
        self.assertEqual(runner.usage.prompt_tokens, 30)
        self.assertEqual(runner.turn_reports[-1].prompt_tokens, 30)
        self.assertEqual(runner.summary()['folding_requests'], 2)
        self.assertFalse(runner.layers.l1_prevention)
        self.assertFalse(runner.layers.l2_repair)
        self.assertFalse(runner.layers.l3_adaptation)

    def test_runner_preserves_full_tool_result_for_later_selection(self):
        from agentflow.core import MockServiceTools
        runner = UFoldRunner(ScriptedFixture([]), MockServiceTools(), 'Policy',
                             model='fixture', folding_max_tokens=200, max_result_chars=10)
        text = 'Long observation ' * 400
        runner.context.append_tool({'id': 'one', 'function': {'name': 'lookup'}}, text)
        self.assertEqual(runner.context.log[-1]['content'], text)

    def test_runner_bills_fold_output_even_if_invalid(self):
        from agentflow.core import MockServiceTools
        client = ScriptedFixture(['Pending task', '[[1,1]]'])
        runner = UFoldRunner(client, MockServiceTools(), 'Service policy',
                             model='fixture', folding_max_tokens=200)
        with self.assertRaises(ValueError):
            runner.run_turn('Request', 0)
        self.assertEqual(runner.usage.prompt_tokens, 20)


DHGL_ROOT = os.environ.get('AGENTFLOW_DHGL_SOURCE')


@unittest.skipUnless(DHGL_ROOT, 'Set AGENTFLOW_DHGL_SOURCE to the pinned author checkout')
class DHGLChecks(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from agentflow.service_baselines.dhgl import DHGL

        class FixtureVectors:
            """Tiny synthetic vocabulary for wiring only, not GoogleNews weights."""
            vector_size = 2
            values = {'hotel': np.array([1., 0.]), 'taxi': np.array([0., 1.])}

            def __contains__(self, key):
                return key in self.values

            def __getitem__(self, key):
                return self.values[key]

        self.client = ScriptedFixture(['["hotel", "taxi"]', '["hotel", "taxi"]'])
        self.method = DHGL(DHGL_ROOT, self.client, 'fixture', FixtureVectors(), max_tokens=200)
        self.services = [{'action_uid': 'hotel', 'target_action_reprs': 'hotel'},
                         {'action_uid': 'taxi', 'target_action_reprs': 'taxi'}]
        self.graph = [{'source': 'hotel', 'target': 'taxi', 'weight': 1.0}]
        self.training = [{'confirmed_task': f'hotel taxi training {i}',
                          'action_id_list': ['TRAIN_LABEL_SECRET_A', 'TRAIN_LABEL_SECRET_B']}
                         for i in range(5)]

    def test_author_pipeline_runs_with_missing_argument_and_schema_fixes(self):
        services = copy.deepcopy(self.services)
        with redirect_stdout(io.StringIO()):
            result = self.method.run('hotel and taxi', self.services, self.graph, self.training)
        self.assertEqual(result['decomposed_task'], ['hotel', 'taxi'])
        self.assertEqual(result['predicted_length'], 2)
        self.assertEqual({x['id'] for x in result['nodes']}, {'hotel', 'taxi'})
        self.assertFalse(result['execution_validated'])
        self.assertEqual(self.services, services)
        self.assertEqual(len(self.client.calls), 2)
        self.assertNotIn('TRAIN_LABEL_SECRET', json.dumps(self.client.calls))
        json.dumps(result)  # No NumPy arrays leak into recorded plans.

    def test_evaluation_query_cannot_supply_its_own_length(self):
        self.training[0]['confirmed_task'] = 'hotel and taxi'
        with self.assertRaises(ValueError):
            self.method.run('hotel and taxi', self.services, self.graph, self.training)
        self.assertEqual(self.client.calls, [])

    def test_author_subtask_list_keeps_boundary_items(self):
        self.client.outputs = iter(['["first", "middle", "last"]'])
        with redirect_stdout(io.StringIO()):
            result = self.method.decompose['decompose_task']('A request')
        self.assertEqual(result, ['first', 'middle', 'last'])


DATA_SERVICE_ROOT = os.environ.get('AGENTFLOW_DATA_SERVICE_SOURCE')


@unittest.skipUnless(DATA_SERVICE_ROOT, 'Set AGENTFLOW_DATA_SERVICE_SOURCE to the author checkout')
class DataServiceChecks(unittest.TestCase):
    def setUp(self):
        import torch
        from agentflow.service_baselines.data_service import author_corrector, DataServiceComposition

        class FixtureTokenizer:
            def tokenize(self, sentence):
                return [sentence]

            def convert_tokens_to_ids(self, tokens):
                return [1] * len(tokens)

        class FixtureBert:
            def __call__(self, input_ids):
                return SimpleNamespace(last_hidden_state=torch.tensor([[[1.0, 0.0]]]))

        self.client = ScriptedFixture(['```python\ndef pipeline_function():\n    return [{"count": 2}]\n```'])
        self.corrector = author_corrector(DATA_SERVICE_ROOT, FixtureTokenizer(), FixtureBert())
        self.method = DataServiceComposition(DATA_SERVICE_ROOT, self.client, 'fixture',
                                             self.corrector, max_tokens=200)

    def test_original_prompt_parser_and_execution_handoff(self):
        def fixture_executor(code, catalog):
            namespace = {'__builtins__': {}}
            exec(code, namespace)  # Only the fixed function literal above is used.
            return namespace['pipeline_function']()

        result = self.method.run('Count rows', [{'module': 'employee', 'class_name': 'Employee'}], [],
                                 executor=fixture_executor, samples='public sample rows')
        self.assertEqual(result['execution'], [{'count': 2}])
        self.assertFalse(result['execution_validated'])
        self.assertEqual(len(self.client.calls), 1)
        request = self.client.calls[0]
        self.assertEqual(request['temperature'], 0.0)
        self.assertIn('Count rows', request['messages'][0]['content'])
        self.assertIn('public sample rows', request['messages'][0]['content'])
        self.assertIsNone(request['tools'])

    def test_original_correction_runs_without_changing_threshold(self):
        code = 'result = svc.call(Salary=("100", "GREATER"))'
        result = self.corrector.correct_obvious_word_mistake(code, ['salary'], similarity_treshold=0.9)
        self.assertIn('salary=', result)
        self.assertNotIn('Salary=', result)

    def test_original_parser_failure_is_recorded_without_retry(self):
        self.client.outputs = iter(['No fenced code'])
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            self.method.generate('Count rows', [], [], samples=[])
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(len(self.method.responses), 1)

    def test_original_catalog_is_loaded_without_executing_services(self):
        from agentflow.service_baselines.data_service import load_catalog
        catalog, params = load_catalog(Path(DATA_SERVICE_ROOT) / 'src/data_service_bird/human_resources')
        # The author's descriptor contains a leading space. Preserve its literal
        # metadata rather than silently improving the comparator's catalog.
        self.assertEqual({d['module'] for d in catalog}, {'employee', ' position', 'location'})
        self.assertIn('salary', params)
        self.assertTrue(all('class_name' in d for d in catalog))


if __name__ == '__main__':
    unittest.main()
