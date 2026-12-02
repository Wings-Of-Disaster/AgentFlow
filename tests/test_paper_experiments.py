import copy
import itertools
import json
import unittest

from agentflow.core import LayerConfig, MockServiceTools
from agentflow.paper_experiments import PaperContext, PaperRunner, VARIANTS, manifest


class FixtureClient:
    def __init__(self, outputs):
        self.outputs, self.calls = iter(outputs), []

    def chat(self, **request):
        self.calls.append(copy.deepcopy(request))
        return {'choices': [{'message': next(self.outputs)}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}


class PaperExperimentTests(unittest.TestCase):
    def context(self, bits, **kwargs):
        return PaperContext('Original policy', LayerConfig(*bits), max_context_tokens=1000,
                            max_prompt_tokens=100000, max_result_chars=100, **kwargs)

    def add_round(self, context, index, result):
        context.append_user(f'Original question {index}')
        call = {'id': str(index), 'function': {'name': 'read', 'arguments': '{}'}}
        context.append_assistant({'role': 'assistant', 'content': 'Explanation. ' * 100, 'tool_calls': [call]})
        context.append_tool(call, result)

    def test_all_off_is_naive_and_every_combination_exists(self):
        self.assertEqual(VARIANTS['naive'], (False, False, False))
        self.assertEqual(set(VARIANTS.values()), set(itertools.product((False, True), repeat=3)))
        self.assertNotIn('stable', manifest()['main_comparison'])
        self.assertEqual(manifest()['cumulative_ablation'][-1], 'naive')

    def test_naive_preserves_full_history_and_results_beyond_soft_budget(self):
        c = self.context(VARIANTS['naive'])
        result = json.dumps({'data': 'unchanged observation ' * 200})
        for i in range(12):
            self.add_round(c, i, result)
        before = copy.deepcopy(c.log)
        self.assertFalse(c.maybe_compact())
        self.assertEqual(c.log, before)
        self.assertEqual(c.messages(12)[0]['content'], 'Original policy')
        self.assertTrue(all(m['content'] == result for m in c.log if m['role'] == 'tool'))
        self.assertEqual(c.result_references, 0)
        self.assertEqual(c.compactions, 0)

    def test_l1_off_preserves_raw_results_even_with_l3_enabled(self):
        c = self.context(VARIANTS['without_l1'])
        result = json.dumps({'data': 'x' * 6000})
        self.add_round(c, 0, result)
        self.add_round(c, 1, result)
        self.assertEqual(c.log[-1]['content'], result)
        self.assertEqual(c.result_references, 0)
        self.assertEqual(c.system_prompt, 'Original policy')

    def test_l1_alone_can_reference_but_cannot_compact(self):
        c = self.context(VARIANTS['l1_only'])
        result = json.dumps({'ok': True, 'data': 'x' * 1000})
        for i in range(12):
            self.add_round(c, i, result)
        self.assertGreater(c.result_references, 0)
        self.assertFalse(c.maybe_compact())
        self.assertEqual(c.compactions, 0)

    def test_naive_stops_at_hard_limit_without_rewriting(self):
        c = PaperContext('policy', LayerConfig(False, False, False), max_prompt_tokens=50)
        c.append_user('Never truncate this. ' * 200)
        before = copy.deepcopy(c.log)
        with self.assertRaisesRegex(RuntimeError, 'common request allowance'):
            c.maybe_compact()
        self.assertEqual(c.log, before)

    def test_full_method_uses_budgeted_archive_and_cost_gate(self):
        c = PaperContext('policy', LayerConfig(), max_context_tokens=4000,
                         max_prompt_tokens=100000, pricing={'cache_hit': 1, 'cache_miss': 1})
        for i in range(24):
            self.add_round(c, i, '{"ok":true}')
        self.assertTrue(c.maybe_compact())
        self.assertEqual(c.decisions[-1]['reason'], 'amortized_cost')
        self.assertEqual(len([m for m in c.archive if m['role'] == 'user']), 24)

    def test_runner_keeps_naive_parameters_and_prompt_plain(self):
        client = FixtureClient([{'role': 'assistant', 'content': 'done'}])
        runner = PaperRunner(client, MockServiceTools(), 'Exact instruction', 'fixture', variant='naive')
        runner.run_turn('Task', 1)
        self.assertEqual(client.calls[0]['temperature'], 0.0)
        self.assertEqual(client.calls[0]['messages'], [
            {'role': 'system', 'content': 'Exact instruction'}, {'role': 'user', 'content': 'Task'}])
        self.assertEqual(runner.summary()['variant'], 'naive')
        self.assertEqual(runner.summary()['token_estimator']['observations'], 1)
        self.assertFalse(runner.summary()['token_estimator']['provider_exact'])

    def test_historical_stable_is_not_an_alias_for_naive(self):
        with self.assertRaises(ValueError):
            PaperRunner(FixtureClient([]), MockServiceTools(), 'policy', 'fixture', variant='stable')


if __name__ == '__main__':
    unittest.main()
