import copy
import unittest
from unittest.mock import patch

from agentflow.context import BudgetedContextBuilder
from agentflow.core import LayerConfig
from agentflow.token_budget import PromptTokenEstimator


class TokenBudgetTests(unittest.TestCase):
    def test_bpe_distinguishes_equal_length_payloads_and_accepts_special_text(self):
        meter = PromptTokenEstimator()
        self.assertGreater(meter.text_tokens('验证' * 500), meter.text_tokens('a' * 1000))
        self.assertGreater(meter.text_tokens('<|endoftext|>'), 0)

    def test_tools_calls_and_protocol_fields_are_counted(self):
        meter = PromptTokenEstimator()
        messages = [{'role': 'user', 'content': 'Read the service.'}]
        base = meter.estimate(messages, [])
        self.assertGreater(meter.estimate(messages, [{'function': {'name': 'read', 'description': 'Service reader'}}]), base)
        messages.append({'role': 'assistant', 'tool_calls': [{'id': 'call0', 'function': {'name': 'read', 'arguments': '{}'}}]})
        self.assertGreater(meter.estimate(messages, []), base)

    def test_usage_feedback_only_raises_budget_and_never_changes_history(self):
        meter = PromptTokenEstimator()
        messages = [{'role': 'user', 'content': 'Read the service.'}]
        original = copy.deepcopy(messages)
        first = meter.estimate(messages, [])
        meter.observe(messages, [], first * 2)
        raised = meter.estimate(messages, [])
        self.assertGreaterEqual(raised, first * 2)
        meter.observe(messages, [], 1)
        self.assertEqual(meter.estimate(messages, []), raised)
        for invalid in (None, 0, -1, True, float('nan')):
            meter.observe(messages, [], invalid)
        self.assertEqual(meter.metadata()['observations'], 2)
        self.assertFalse(meter.metadata()['provider_exact'])
        self.assertEqual(messages, original)

    def test_fitting_lossless_candidate_recovers_hard_boundary_below_ten_percent(self):
        c = BudgetedContextBuilder('policy', LayerConfig(), max_context_tokens=1000, max_prompt_tokens=1950)
        for i in range(20):
            c.append_user(f'Requirement {i}')
            c.append_assistant({'content': 'Observed result. ' * 30})
        original = copy.deepcopy(c.archive)
        before = c.log
        # Isolate the acceptance guard: candidate fits but only saves 5%.
        def estimate(messages):
            return 2000 if messages is before else 1900
        with patch.object(c, 'estimate', side_effect=estimate):
            self.assertTrue(c.maybe_compact())
        self.assertEqual(c.archive, original)
        self.assertEqual(c.decisions[-1]['reason'], 'request_limit')
        self.assertFalse(c.decisions[-1]['material_token_reduction'])
        self.assertTrue(c.decisions[-1]['compacted'])


if __name__ == '__main__':
    unittest.main()
