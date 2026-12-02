from __future__ import annotations

import copy
import json
import io
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from pathlib import Path

from agentflow.context import BudgetedContextBuilder
from agentflow.context_memory import unpack_snapshot
from agentflow.core import LayerConfig, heal_tool_pairs
from agentflow.cli import CONFIGS, main


class BudgetedContextTests(unittest.TestCase):
    def context(self, **kwargs):
        return BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                      max_context_tokens=4000, max_prompt_tokens=4000, **kwargs)

    def append_round(self, context, n, *, user=None, args='{"path":"flow.json"}',
                     result='{"ok":true}', reply=None):
        context.append_user(user or f'Validate the saved artifact, request {n}.')
        call = {'id': f'call_{n}', 'type': 'function', 'function': {
            'name': 'validate_workflow', 'arguments': args}}
        context.append_assistant({'content': '', 'tool_calls': [call]})
        context.append_tool(call, result)
        context.append_assistant({'content': reply or 'Earlier verbose explanation. ' * 30})

    def populate(self, context):
        for n in range(24):
            self.append_round(context, n, user='Deploy in eu; keep this requirement.' if n == 0 else None)

    def snapshot(self, context):
        message = next(m for m in context.log if m.get('content', '').startswith('[Historical user'))
        return unpack_snapshot(json.loads(message['content'].split('\n', 1)[1]))

    def test_smaller_context_preserves_exact_user_requests_and_tool_pairing(self):
        c = self.context()
        self.populate(c)
        original = copy.deepcopy(c.archive)
        before = c.estimate(c.log)
        self.assertTrue(c.maybe_compact())
        self.assertLess(c.estimate(c.log), before * .6)
        self.assertEqual(c.archive, original)
        self.assertEqual(c.log, heal_tool_pairs(c.log))
        users = [m['content'] for m in c.log if m['role'] == 'user']
        users += [r['request'] for r in self.snapshot(c)['user_requests']]
        self.assertCountEqual(users, [m['content'] for m in original if m['role'] == 'user'])

    def test_repeated_side_effects_keep_occurrence_positions(self):
        c = self.context()
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        records = self.snapshot(c)['tool_observations']
        self.assertEqual(len(records), 1)
        positions = records[0]['positions']
        self.assertGreater(len(positions), 1)
        self.assertEqual(positions, sorted(set(positions)))
        for p in positions:
            self.assertEqual(c.archive[p]['content'], self.snapshot(c)['results'][records[0]['result_index']])

    def test_distinct_artifacts_and_diagnostics_are_not_merged(self):
        c = self.context()
        self.append_round(c, 100, args='{"path":"v1.json"}', result='{"ok":true,"version":1}')
        self.append_round(c, 101, args='{"path":"v2.json"}', result='{"ok":false,"diagnostics":["region"]}')
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        text = json.dumps(c.log, ensure_ascii=False)
        self.assertIn('v1.json', text)
        self.assertIn('v2.json', text)
        self.assertIn('diagnostics', text)

    def test_non_json_tool_results_remain_exact(self):
        c = self.context()
        self.append_round(c, 100, result='network failed: incomplete {')
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        retained = [m['content'] for m in c.log if m['role'] == 'tool']
        retained += self.snapshot(c)['results']
        self.assertIn('network failed: incomplete {', retained)

    def test_repeated_compaction_keeps_early_requirement(self):
        c = self.context()
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        for n in range(24, 48):
            self.append_round(c, n)
        self.assertTrue(c.maybe_compact())
        self.assertIn('Deploy in eu; keep this requirement.', json.dumps(c.log))
        expected_ids = {id(m) for m in c.log if not m.get('content', '').startswith('[Historical user')}
        self.assertEqual(set(c._positions), expected_ids)

    def test_pending_tool_call_is_not_folded(self):
        c = self.context()
        self.populate(c)
        c.max_prompt_tokens = 100000
        c.append_assistant({'tool_calls': [{'id': 'pending', 'function': {'name': 'f', 'arguments': '{}'}}]})
        before = copy.deepcopy(c.log)
        self.assertFalse(c.maybe_compact())
        self.assertEqual(c.log, before)
        self.assertEqual(c.decisions[-1]['reason'], 'incomplete_tool_group')

    def test_recompaction_does_not_carry_old_memory_into_a_large_tail(self):
        c = self.context()
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        # A larger tail allowance would otherwise swallow the old synthetic
        # memory and duplicate its observations in a newly rebuilt snapshot.
        c.max_context_tokens = 100000
        c.max_prompt_tokens = 9000
        with patch.object(c, 'estimate', side_effect=lambda ms: 10000 if ms is c.log else 1000):
            self.assertTrue(c.maybe_compact())
        memories = [m for m in c.log if id(m) not in c._positions]
        self.assertEqual(len(memories), 1)
        snapshot = self.snapshot(c)
        users = [m['content'] for m in c.log if m['role'] == 'user']
        users += [r['request'] for r in snapshot['user_requests']]
        self.assertCountEqual(users, [m['content'] for m in c.archive if m['role'] == 'user'])
        occurrences = [c._positions[id(m)] for m in c.log if m['role'] == 'tool']
        occurrences += [p for obs in snapshot['tool_observations'] for p in obs['positions']]
        self.assertCountEqual(occurrences, [i for i, m in enumerate(c.archive) if m['role'] == 'tool'])

    def test_essential_records_are_not_cut_to_force_budget(self):
        c = self.context()
        for n in range(12):
            self.append_round(c, n, user=f'Unique user condition {n}: ' + str(n) * 3000)
        before = copy.deepcopy(c.log)
        with self.assertRaisesRegex(RuntimeError, 'Essential context exceeds'):
            c.maybe_compact()
        self.assertEqual(c.log, before)
        self.assertEqual(c.decisions[-1]['reason'], 'essential_records_exceed_target')

    def test_soft_target_never_forces_an_uneconomic_rewrite(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                   max_context_tokens=4000, max_prompt_tokens=100000,
                                   reuse_requests=1)
        self.populate(c)
        before = copy.deepcopy(c.log)
        self.assertFalse(c.maybe_compact())
        self.assertEqual(c.log, before)
        self.assertEqual(c.decisions[-1]['reason'], 'amortized_cost')
        self.assertGreater(c.decisions[-1]['estimated_rebuild_weight'],
                           c.decisions[-1]['estimated_saving_weight'])

    def test_profitable_compaction_can_happen_below_request_limit(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                   max_context_tokens=4000, max_prompt_tokens=100000,
                                   pricing={'cache_hit': 1, 'cache_miss': 1})
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        self.assertEqual(c.decisions[-1]['reason'], 'amortized_cost')

    def test_single_oversized_user_request_is_refused_without_truncation(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                   max_context_tokens=12000, max_prompt_tokens=500)
        c.append_user('Keep this exact requirement. ' * 300)
        original = copy.deepcopy(c.log)
        with self.assertRaisesRegex(RuntimeError, 'Essential context exceeds'):
            c.maybe_compact()
        self.assertEqual(c.log, original)

    def test_request_limit_applies_even_when_soft_target_is_larger(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                   max_context_tokens=20000, max_prompt_tokens=4000)
        self.populate(c)
        try:
            c.maybe_compact()
        except RuntimeError:
            pass  # All essential records are preserved instead of forcing a fit.
        else:
            self.assertLessEqual(c.estimate(c.log), 4000)

    def hard_boundary_context(self, allowance):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                   max_context_tokens=1000, max_prompt_tokens=allowance,
                                   reuse_requests=1, pricing={'cache_hit': .01, 'cache_miss': 2})
        for n in range(12):
            self.append_round(c, n, user=f'Preserve distinct requirement {n}: ' + str(n) * 100,
                              reply='Observed result is valid. ' * 20)
        return c

    def test_hard_limit_accepts_lossless_candidate_above_soft_target(self):
        c = self.hard_boundary_context(2000)
        archive = copy.deepcopy(c.archive)
        self.assertGreater(c.estimate(c.log), c.max_prompt_tokens)
        self.assertTrue(c.maybe_compact())
        decision = c.decisions[-1]
        self.assertEqual(decision['reason'], 'request_limit')
        self.assertFalse(decision['meets_soft_target'])
        self.assertGreater(decision['estimated_rebuild_weight'], decision['estimated_saving_weight'])
        self.assertLessEqual(c.estimate(c.log), c.max_prompt_tokens)
        self.assertEqual(c.archive, archive)
        self.assertEqual(c.log, heal_tool_pairs(c.log))
        users = [m['content'] for m in c.log if m['role'] == 'user']
        users += [r['request'] for r in self.snapshot(c)['user_requests']]
        self.assertCountEqual(users, [m['content'] for m in archive if m['role'] == 'user'])

    def test_hard_limit_still_rejects_candidate_that_cannot_fit(self):
        c = self.hard_boundary_context(800)
        original = copy.deepcopy(c.log)
        with self.assertRaisesRegex(RuntimeError, 'Essential context exceeds'):
            c.maybe_compact()
        self.assertFalse(c.decisions[-1]['fits_request_limit'])
        self.assertEqual(c.log, original)

    def test_system_and_tools_are_included_in_estimate(self):
        c = self.context(tools=[{'description': 'x' * 1000}])
        without_tools = self.context()
        self.assertGreater(c.estimate([]), without_tools.estimate([]))
        without_tools.system_prompt = ''
        self.assertLess(without_tools.estimate([]), self.context().estimate([]))

    def test_small_lossless_reduction_recovers_hard_limit(self):
        c = self.hard_boundary_context(31168)
        archive = copy.deepcopy(c.archive)
        original = c.log
        # Reproduce the measured boundary: 5.52% reduction, but 1324 tokens
        # of headroom. Candidate construction still uses real archived records.
        with patch.object(c, 'estimate', side_effect=lambda m: 31589 if m is original else (9376 if not m else 29844)):
            self.assertTrue(c.maybe_compact())
        d = c.decisions[-1]
        self.assertTrue(d['hard_limit_recovery'])
        self.assertFalse(d['material_token_reduction'])
        self.assertEqual(d['reason'], 'request_limit')
        self.assertEqual(c.archive, archive)

    def test_soft_target_accounts_for_fixed_catalog(self):
        c = BudgetedContextBuilder('Catalog. ' * 4000, LayerConfig(),
                                   max_context_tokens=4000, max_prompt_tokens=20000,
                                   pricing={'cache_hit': 1, 'cache_miss': 1})
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        d = c.decisions[-1]
        self.assertGreater(d['fixed_prefix_estimated_tokens'], 4000)
        self.assertEqual(d['target_estimated_tokens'], c.estimate([]) + 2400)
        self.assertLessEqual(c.estimate(c.log), c.max_prompt_tokens)

    def test_large_json_and_reference_retain_complete_observation(self):
        c = self.context(max_result_chars=40)
        result = json.dumps({'ok': True, 'rows': [[i, 'value' * 20] for i in range(20)]})
        self.append_round(c, 0, result=result)
        self.append_round(c, 1, result=result)
        tools = [m for m in c.log if m['role'] == 'tool']
        self.assertEqual(json.loads(tools[0]['content']), json.loads(result))
        self.assertIn('same_result_as_tool_call', json.loads(tools[1]['content']))
        self.assertEqual([m['content'] for m in c.archive if m['role'] == 'tool'], [result, result])
        self.assert_references_resolve(c)

    def test_large_non_json_failure_is_not_silently_truncated(self):
        c = self.context(max_result_chars=40)
        result = 'Incomplete transport diagnostic {' * 100
        call = {'id': 'failure', 'function': {'name': 'service', 'arguments': '{}'}}
        c.append_assistant({'tool_calls': [call]})
        c.append_tool(call, result, is_error=True)
        self.assertEqual(c.log[-1]['content'], result)
        self.assertEqual(c.archive[-1]['content'], result)

    def long_result(self, **changes):
        return json.dumps({'ok': True, 'diagnostics': [], 'state': 'full observed state ' * 30, **changes})

    def assert_references_resolve(self, context):
        full = {}
        for m in context.messages(1):
            if m['role'] != 'tool':
                continue
            try:
                value = json.loads(m['content'])
            except ValueError:
                continue
            if isinstance(value, dict) and 'same_result_as_tool_call' in value:
                source = value['same_result_as_tool_call']
                self.assertIn(source, full)
                original = context.archive[context._positions[id(m)]]['content']
                self.assertEqual(original, full[source])
            else:
                full[m['tool_call_id']] = m['content']

    def test_new_duplicate_result_keeps_previous_prefix_unchanged(self):
        c = self.context()
        result = self.long_result()
        self.append_round(c, 0, result=result)
        prefix = copy.deepcopy(c.messages(1))
        self.append_round(c, 1, result=result)
        self.assertEqual(c.messages(2)[:len(prefix)], prefix)
        self.assertEqual(c.result_references, 1)
        self.assertGreater(c.result_chars_saved, 0)
        self.assertEqual(c.archive[-2]['content'], result)
        self.assert_references_resolve(c)

    def test_identical_failed_results_keep_full_diagnostics(self):
        c = self.context()
        result = self.long_result(ok=False, diagnostics=['region mismatch'])
        self.append_round(c, 0, result=result)
        self.append_round(c, 1, result=result)
        self.assertEqual(c.log[-2]['content'], result)
        self.assertEqual(c.result_references, 0)

    def test_changed_result_and_different_tool_are_not_referenced(self):
        c = self.context()
        self.append_round(c, 0, result=self.long_result(region='eu'))
        self.append_round(c, 1, result=self.long_result(region='us'))
        call = {'id': 'other', 'function': {'name': 'search_service', 'arguments': '{}'}}
        c.append_assistant({'tool_calls': [call]})
        c.append_tool(call, self.long_result(region='us'))
        self.assertEqual(c.result_references, 0)

    def test_tool_error_flag_preserves_unknown_error_schema(self):
        c = self.context()
        result = json.dumps({'status': 'failed', 'detail': 'diagnostic ' * 40})
        for n in range(2):
            call = {'id': f'err{n}', 'function': {'name': 'custom', 'arguments': '{}'}}
            c.append_assistant({'tool_calls': [call]})
            c.append_tool(call, result, is_error=True)
        self.assertEqual(c.result_references, 0)
        self.assertEqual(c.log[-1]['content'], result)

    def test_without_prevention_references_are_disabled_but_memory_still_works(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(False, True, True),
                                   max_context_tokens=4000, max_prompt_tokens=4000)
        for n in range(24):self.append_round(c, n, result=self.long_result())
        self.assertEqual(c.result_references, 0)
        self.assertTrue(c.maybe_compact())

    def test_without_adaptation_references_remain_but_no_soft_compaction(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(True, True, False),
                                   max_context_tokens=4000, max_prompt_tokens=100000)
        for n in range(24):self.append_round(c, n, result=self.long_result())
        self.assertGreater(c.result_references, 0)
        original = copy.deepcopy(c.log)
        self.assertFalse(c.maybe_compact())
        self.assertEqual(c.log, original)

    def test_without_adaptation_request_limit_still_stops(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(True, True, False),
                                   max_context_tokens=4000, max_prompt_tokens=500)
        c.append_user('Requirements ' * 1000)
        with self.assertRaisesRegex(RuntimeError, 'adaptation is disabled'):
            c.maybe_compact()

    def test_all_factorial_configurations_match_their_bits_and_execute(self):
        names = ['budgeted_' + f'{n:03b}' for n in range(8)]
        for name in names:
            layers, policy = CONFIGS[name]
            self.assertEqual(policy, 'budgeted_state')
            self.assertEqual([layers.l1_prevention, layers.l2_repair, layers.l3_adaptation],
                             [x == '1' for x in name[-3:]])
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            directory = Path(temp) / 'factorial'
            self.assertEqual(main(['offline', '--out', str(directory), '--tasks', 'checkout',
                                   '--configs', ','.join(names), '--seeds', '101']), 0)
            report = json.loads((directory / 'summary.json').read_text())
            self.assertEqual(len(report['sessions']), 8)
            self.assertTrue(all(row['success'] for row in report['sessions']))

    def test_references_point_to_full_results_without_alias_chains(self):
        c = self.context()
        for n in range(5):
            self.append_round(c, n, result=self.long_result())
        self.assertEqual(c.result_references, 4)
        self.assert_references_resolve(c)

    def test_compaction_expands_references_if_old_source_is_folded(self):
        c = self.context()
        for n in range(24):
            self.append_round(c, n, result=self.long_result())
        self.assertTrue(c.maybe_compact())
        self.assert_references_resolve(c)
        self.append_round(c, 99, result=self.long_result())
        self.assert_references_resolve(c)

    def test_retained_source_does_not_expand_tail_alias(self):
        c = self.context()
        for n in range(2):
            self.append_round(c, n, result=self.long_result())
        head, tail = c.log[:4], c.log[4:]
        candidate, positions, references = c._expand_tail_references(tail, head)
        self.assertEqual(candidate, tail)
        self.assertIs(candidate[2], tail[2])
        self.assertEqual(positions, {})
        self.assertIn(id(candidate[2]), references)

    def test_folded_source_expands_once_and_retargets_later_aliases(self):
        c = self.context()
        for n in range(4):
            self.append_round(c, n, result=self.long_result())
        archive = copy.deepcopy(c.archive)
        original = copy.deepcopy(c.log)
        candidate, positions, references = c._expand_tail_references(c.log[4:], [])
        self.assertEqual(c.log, original)
        self.assertEqual(c.archive, archive)
        tool_results = [m for m in candidate if m['role'] == 'tool']
        self.assertEqual(tool_results[0]['content'], self.long_result())
        for message in tool_results[1:]:
            self.assertEqual(json.loads(message['content'])['same_result_as_tool_call'], 'call_1')
        c.log = candidate
        c._positions.update(positions)
        c._reference_ids.update(references)
        c._refresh_tool_sources()
        self.assert_references_resolve(c)
        self.append_round(c, 99, result=self.long_result())
        self.assert_references_resolve(c)

    def test_tail_reference_never_resolves_to_a_later_source(self):
        c = self.context()
        for n in range(3):
            self.append_round(c, n, result=self.long_result())
        # The first original full result survives, but only after an alias.
        tail = c.log[4:8] + c.log[:4]
        candidate, _, references = c._expand_tail_references(tail, [])
        self.assertEqual(candidate[2]['content'], self.long_result())
        self.assertNotIn(id(candidate[2]), references)

    def test_rejected_compaction_does_not_expand_live_aliases(self):
        c = BudgetedContextBuilder('Compose workflows.', LayerConfig(),
                                   max_context_tokens=4000, max_prompt_tokens=100000,
                                   reuse_requests=1)
        for n in range(24):
            self.append_round(c, n, result=self.long_result())
        before = copy.deepcopy(c.log)
        self.assertFalse(c.maybe_compact())
        self.assertEqual(c.log, before)
        self.assert_references_resolve(c)

    def test_equal_capped_views_of_distinct_raw_results_are_not_deduplicated(self):
        c = self.context(max_result_chars=40)
        self.append_round(c, 0, result=json.dumps({'value': 'x' * 200 + 'A' + 'y' * 200}))
        self.append_round(c, 1, result=json.dumps({'value': 'x' * 200 + 'B' + 'y' * 200}))
        self.assertEqual(c.result_references, 0)

    def test_current_user_stays_in_live_tail_after_tool_round(self):
        c = self.context()
        self.populate(c)
        self.append_round(c, 99, user='Now require region eu.', result='large ' * 600, reply='Ready.')
        c.maybe_compact()
        self.assertTrue(any(m['role'] == 'user' and m['content'] == 'Now require region eu.' for m in c.log))
        self.assertEqual(c.log, heal_tool_pairs(c.log))

    def test_same_result_for_different_queries_is_stored_once(self):
        c = self.context()
        self.append_round(c, 100, args='{"path":"a.json"}')
        self.append_round(c, 101, args='{"path":"b.json"}')
        self.populate(c)
        self.assertTrue(c.maybe_compact())
        state = self.snapshot(c)
        self.assertEqual(state['results'].count('{"ok":true}'), 1)
        seen = [state['functions'][r['function_index']]['arguments'] for r in state['tool_observations']]
        # The first query may be retained verbatim in the fixed head.
        self.assertTrue('{"path":"b.json"}' in seen or 'b.json' in json.dumps(c.log))

    def test_new_configuration_runs_all_offline_workflow_scenarios(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            directory = Path(temp) / 'fixtures'
            self.assertEqual(main(['offline', '--out', str(directory), '--configs',
                                   'agentflow_budgeted', '--seeds', '41',
                                   '--context-tokens', '3000']), 0)
            report = json.loads((directory / 'summary.json').read_text())
            self.assertEqual(report['kind'], 'offline_fixture')
            self.assertEqual(len(report['sessions']), 5)
            self.assertTrue(all(s['success'] for s in report['sessions']))
            events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e['type'] == 'context_decision' for e in events))


if __name__ == '__main__':
    unittest.main()
