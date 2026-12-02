"""Scripted, offline checks of persistent public-task sessions."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from agentflow.service_sessions import ReplayThenLive, prepare, run
from agentflow.service_protocol import question_with_output_contract


class ReplayTests(unittest.TestCase):
    def test_declared_output_columns_are_shared_and_do_not_include_answers(self):
        task = {'id': 'example', 'question': 'List employee names.'}
        config = {'output_columns': {'example': ['fname', 'lname']}}
        query = question_with_output_contract(task, config)
        self.assertIn('["fname", "lname"]', query)
        self.assertTrue(query.startswith(task['question']))
        self.assertEqual(question_with_output_contract(task, {}), task['question'])
        self.assertEqual(task['question'], 'List employee names.')

    def test_exact_replay_makes_no_live_call_and_rejects_changed_request(self):
        class Live:
            def chat(self, **request):
                raise AssertionError('Unexpected paid call')
        record = {'request': {'model': 'fixture', 'messages': []}, 'response': {'value': [1]}}
        transport = ReplayThenLive(Live(), [record])
        out = transport.chat(**record['request'])
        out['value'].append(2)
        self.assertEqual(record['response']['value'], [1])
        with self.assertRaises(ValueError):
            ReplayThenLive(Live(), [record]).chat(model='changed', messages=[])


SOURCE = os.environ.get('AGENTFLOW_DATA_SERVICE_SOURCE')


@unittest.skipUnless(SOURCE, 'Pinned author services required')
class SessionTests(unittest.TestCase):
    def settings(self):
        ids = ['icws2025-human-resources-045', 'icws2025-human-resources-010']
        return {'provider': 'openai', 'model': 'fixture', 'variants': ['naive'],
                'sessions': [ids], 'row_order': {i: False for i in ids},
                'max_output_tokens': 500, 'input_token_ceiling': 20000,
                'max_requests': 20, 'max_requests_per_task': 4,
                'max_context_tokens': 12000, 'max_result_chars': 4000, 'max_cost_usd': 1,
                'pricing': {'model': 'fixture', 'cache_hit': 1, 'cache_miss': 1, 'output': 1}}

    def test_original_turns_keep_history_and_count_actual_calls(self):
        replies = iter([
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'fixture', 'type': 'function', 'function': {'name': 'GetDataFromLocation', 'arguments': '{}'}}]},
            {'role': 'assistant', 'content': json.dumps({'columns': ['city'], 'rows': [['Denver'], ['Salt Lake City'], ['Los Angeles']]})},
            {'role': 'assistant', 'content': json.dumps({'columns': ['difference'], 'rows': [[22500]]})},
        ])

        class FixtureClient:
            api_key = ''
            def __init__(self):
                self.requests = []
            def chat(self, **request):
                self.requests.append(request)
                return {'choices': [{'message': next(replies)}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}

        client = FixtureClient()
        with tempfile.TemporaryDirectory() as tmp:
            report = run(SOURCE, Path(tmp), self.settings(), backend=client)
            self.assertEqual(report['actual_user_turns'], 2)
            self.assertEqual(report['model_requests'], 3)
            users = [m for m in client.requests[-1]['messages'] if m['role'] == 'user']
            self.assertEqual(len(users), 2)
            self.assertNotEqual(users[0], users[1])
            rows = json.loads((Path(tmp) / 'results.json').read_text())
            self.assertEqual([r['model_requests'] for r in rows], [2, 1])

    def test_rejects_external_stateless_methods_and_duplicate_questions(self):
        settings = self.settings()
        settings['variants'] = ['dhgl']
        with self.assertRaises(ValueError):
            prepare(SOURCE, settings)
        settings = self.settings()
        settings['sessions'][0].append(settings['sessions'][0][0])
        with self.assertRaises(ValueError):
            prepare(SOURCE, settings)

    def test_staged_stop_preserves_sequence_and_resumes_without_repaying_prefix(self):
        replies = iter([
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'fixture', 'type': 'function', 'function': {'name': 'GetDataFromLocation', 'arguments': '{}'}}]},
            {'role': 'assistant', 'content': json.dumps({'columns': ['city'], 'rows': [['Denver'], ['Salt Lake City'], ['Los Angeles']]})},
            {'role': 'assistant', 'content': json.dumps({'columns': ['difference'], 'rows': [[22500]]})},
        ])
        class Fixture:
            api_key = ''
            def chat(self, **request):
                return {'choices': [{'message': next(replies)}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / 'first', Path(tmp) / 'second'
            config = {**self.settings(), 'stop_after_turn': 1}
            prepared = prepare(SOURCE, config)
            self.assertEqual(prepared['planned_user_turns'], 2)
            self.assertEqual(prepared['scheduled_user_turns'], 1)
            report = run(SOURCE, first, config, backend=Fixture())
            self.assertEqual(report['actual_user_turns'], 1)
            self.assertEqual(report['model_requests'], 2)
            config.update(stop_after_turn=2, resume_from=str(first))
            resumed = run(SOURCE, second, config, backend=Fixture())
            self.assertEqual(resumed['replayed_prior_turns_without_api'], 1)
            self.assertEqual(resumed['actual_user_turns'], 1)
            self.assertEqual(resumed['model_requests'], 1)
            config['resume_from'] = str(second)
            third = Path(tmp) / 'third'
            replayed = run(SOURCE, third, config, backend=Fixture())
            self.assertEqual(replayed['replayed_prior_turns_without_api'], 2)
            self.assertEqual(replayed['actual_user_turns'], 0)
            self.assertEqual(replayed['model_requests'], 0)
            self.assertEqual(json.loads((third / 'results.json').read_text()), [])
    def test_resume_can_select_only_unfinished_session_variant(self):
        old = self.settings()
        old['variants'] = ['naive', 'agentflow']
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'manifest.json').write_text(json.dumps({'config': old}))
            resumed = {**old, 'variants': ['agentflow'], 'resume_from': tmp}
            self.assertEqual(prepare(SOURCE, resumed)['config']['variants'], ['agentflow'])

    def test_extension_preserves_prefix_and_existing_judging_rules(self):
        old = self.settings()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'manifest.json').write_text(json.dumps({'config': old}))
            new_id = 'icws2025-human-resources-022'
            extended = {**old, 'resume_from': tmp, 'extend_sessions': True,
                        'sessions': [old['sessions'][0] + [new_id]],
                        'row_order': {**old['row_order'], new_id: False}}
            self.assertEqual(prepare(SOURCE, extended)['planned_user_turns'], 3)
            extended['sessions'][0].reverse()
            with self.assertRaises(ValueError):
                prepare(SOURCE, extended)


if __name__ == '__main__':
    unittest.main()
