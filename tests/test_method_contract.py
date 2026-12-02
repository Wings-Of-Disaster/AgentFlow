"""Check the public controller against the method's invariants and boundaries."""
import copy
import json
import unittest
from unittest.mock import patch

from agentflow import AgentFlow
from agentflow.context import BudgetedContextBuilder
from agentflow.core import LayerConfig, MockServiceTools, ToolRepair, flatten_tool_schema, nest_args
from agentflow.paper_experiments import PaperContext


class MethodContractTests(unittest.TestCase):
    def history(self, **kwargs):
        c = BudgetedContextBuilder('Fixed service instructions.', LayerConfig(), **kwargs)
        for i in range(20):
            c.append_user(f'Question {i}')
            c.append_assistant({'content': 'A retained explanation. ' * 20})
        return c

    def test_public_defaults_match_paper_and_reserve_output(self):
        runner = AgentFlow(object(), MockServiceTools(), 'Policy', 'fixture',
                           pricing={'cache_miss': 2, 'cache_hit': .4, 'output': 10})
        self.assertIsInstance(runner.context, PaperContext)
        self.assertEqual(runner.context.max_context_tokens, 12000)
        self.assertEqual(runner.max_output_tokens, 1600)
        self.assertEqual(runner.context.max_prompt_tokens, 18400)
        self.assertEqual(runner.context.reuse_requests, 16)
        self.assertEqual(runner.context.token_estimator.margin, 1.05)

    def test_standalone_assistant_notes_keep_content_and_every_position(self):
        c = self.history(max_context_tokens=1000, max_prompt_tokens=50000)
        note = 'The selected address is on the second result page.'
        c.append_assistant({'content': note})
        c.append_assistant({'content': note})
        state = c._snapshot(len(c.archive), set())
        record = next(x for x in state['assistant_notes'] if x['content'] == note)
        self.assertEqual(record['positions'], [40, 41])
        self.assertEqual([c.archive[p]['content'] for p in record['positions']], [note, note])

    def test_cost_equality_rejects_optional_rewrite_without_mutating_history(self):
        c = self.history(max_context_tokens=10000, max_prompt_tokens=20000,
                         pricing={'cache_hit': 1, 'cache_miss': 17})
        history = c.log
        original = copy.deepcopy(history)
        def estimate(messages):
            if messages is history:
                return 9800
            if any(m.get('content', '').startswith('[Historical user') for m in messages):
                return 5000
            return 100 if not messages else 200
        with patch.object(c, 'estimate', side_effect=estimate):
            self.assertFalse(c.maybe_compact())
        decision = c.decisions[-1]
        self.assertEqual(decision['estimated_saving_weight'], 76800)
        self.assertEqual(decision['estimated_rebuild_weight'], 76800)
        self.assertTrue(decision['meets_soft_target'])
        self.assertEqual(c.log, original)

    def test_hard_recovery_accepts_small_savings_without_cost_gate(self):
        c = self.history(max_context_tokens=10000, max_prompt_tokens=9990,
                         pricing={'cache_hit': .01, 'cache_miss': 100})
        history = c.log
        def estimate(messages):
            if messages is history:
                return 10000
            if any(m.get('content', '').startswith('[Historical user') for m in messages):
                return 9950
            return 100 if not messages else 200
        with patch.object(c, 'estimate', side_effect=estimate):
            self.assertTrue(c.maybe_compact())
        d = c.decisions[-1]
        self.assertTrue(d['hard_limit_recovery'])
        self.assertFalse(d['material_token_reduction'])
        self.assertGreater(d['estimated_rebuild_weight'], d['estimated_saving_weight'])

    def test_incomplete_group_cannot_escape_hard_request_limit(self):
        c = self.history(max_context_tokens=1000, max_prompt_tokens=50000)
        c.append_assistant({'tool_calls': [{'id': 'pending', 'function': {'name': 'read', 'arguments': '{}'}}]})
        original = copy.deepcopy(c.log)
        c.max_prompt_tokens = 1
        with self.assertRaisesRegex(RuntimeError, 'incomplete tool group'):
            c.maybe_compact()
        self.assertEqual(c.log, original)

    def test_schema_arrays_and_required_leaf_paths_survive_normalization(self):
        tool = {'type': 'function', 'function': {'name': 'read', 'parameters': {
            'type': 'object', 'required': ['filter'], 'properties': {'filter': {
                'type': 'object', 'required': ['region'], 'properties': {
                    'region': {'type': 'object', 'required': ['values'], 'properties': {
                        'values': {'type': 'array', 'items': {'type': 'string'}}}}}}}}}}
        normalized = flatten_tool_schema(tool)['function']['parameters']
        self.assertEqual(normalized['required'], ['filter.region.values'])
        self.assertEqual(normalized['properties']['filter.region.values']['type'], 'array')
        self.assertEqual(nest_args({'filter.region.values': ['EU']}),
                         {'filter': {'region': {'values': ['EU']}}})

    def test_repaired_calls_execute_and_same_results_resolve_afterward(self):
        class Tools:
            executions = 0
            def specs(self, flatten=False):
                return [{'type': 'function', 'function': {'name': 'lookup',
                        'parameters': {'type': 'object', 'properties': {}}}}]
            def dispatch(self, name, arguments, nest_flat_args=False):
                self.executions += 1
                return json.dumps({'ok': True, 'rows': ['complete result ' * 50]}), False
            def task_success(self):
                return self.executions == 2
        class Client:
            requests = []
            def chat(self, **request):
                self.requests.append(copy.deepcopy(request))
                count = len(self.requests)
                message = {'content': 'Done'} if count == 3 else {
                    'content': '', 'tool_calls': [{'id': 'source', 'function': {
                        'name': 'lookup', 'arguments': '{' if count == 1 else '{}'}}]}
                return {'choices': [{'message': message}], 'usage': {
                    'prompt_tokens': 10, 'completion_tokens': 3,
                    'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': 10}}
        tools, client = Tools(), Client()
        runner = AgentFlow(client, tools, 'Read the service.', 'fixture',
                           pricing={'cache_hit': .4, 'cache_miss': 2, 'output': 10},
                           escalation_model='recovery-fixture')
        runner.run_turn('Look up the records twice.', 1)
        self.assertEqual(tools.executions, 2)
        self.assertEqual(runner.context.result_references, 1)
        self.assertEqual([q['model'] for q in client.requests],
                         ['fixture', 'recovery-fixture', 'recovery-fixture'])
        self.assertTrue(all(q['temperature'] == 0 for q in client.requests))
        runner.run_turn('Confirm the result.', 2)
        self.assertEqual(client.requests[-1]['model'], 'fixture')
        self.assertEqual(runner.context.archive[2]['content'], runner.context.archive[4]['content'])

    def test_repetition_counts_only_accepted_calls_and_resets_per_turn(self):
        repair = ToolRepair({'lookup'})
        call = {'function': {'name': 'lookup', 'arguments': '{}'}}
        accepted, stats, _ = repair.process([copy.deepcopy(call) for _ in range(4)], '', None)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(stats.storms_broken, 2)
        self.assertEqual(len(repair.recent), 2)
        repair.reset()
        self.assertEqual(len(repair.process([call], '', None)[0]), 1)


if __name__ == '__main__':
    unittest.main()
