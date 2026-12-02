"""Paper experiment variants with a genuine plain tool-calling baseline.

The eight layer combinations share one implementation. (False, False, False)
is the naive baseline, not the historical ``stable`` configuration. The full
method uses the paper's budgeted archive, exact-result references and cost gate.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import itertools
import json

from .protocol import validate_pairs
from .context import BudgetedContextBuilder
from .core import AgentFlowRunner, LayerConfig


VARIANTS = {
    'naive': (False, False, False),
    'l1_only': (True, False, False),
    'l2_only': (False, True, False),
    'l3_only': (False, False, True),
    'without_l1': (False, True, True),
    'without_l2': (True, False, True),
    'without_l3': (True, True, False),
    'agentflow': (True, True, True),
}
MAIN_COMPARISON = ('naive', 'agentflow', 'dhgl', 'data_service_composition', 'u_fold')


class PaperContext(BudgetedContextBuilder):
    """Make the paper's L1 and L3 switches affect all their mechanisms.

    All variants keep a local archive for measurement; it is not model input.
    A common request-size gate can stop a run but never silently truncates the
    naive baseline. Prefixes are deterministic for every condition; disabling
    L1 never introduces artificial timestamps or deliberately unstable prompts.
    """
    def __init__(self, system_prompt, layers, **kwargs):
        super().__init__(system_prompt, layers, **kwargs)
        if not layers.l1_prevention:
            self.system_prompt = system_prompt  # No added concise-reply instruction.

    def append_tool(self, call, result, *, is_error=False):
        if self.layers.l1_prevention:
            return super().append_tool(call, result, is_error=is_error)
        self.last_result_reference = None
        self.log.append({'role': 'tool', 'tool_call_id': call['id'],
                         'name': call['function']['name'], 'content': result})
        self._remember()
        self._raw_tool_results[self._positions[id(self.log[-1])]] = result

    def maybe_compact(self):
        if self.layers.l3_adaptation:
            return super().maybe_compact()
        if self.estimate(self.log) > self.max_prompt_tokens:
            raise RuntimeError('Unmodified context exceeds the common request allowance')
        return False

    def messages(self, turn):
        messages = [{'role': 'system', 'content': self.system_prompt}] + copy.deepcopy(self.log)
        validate_pairs(messages)  # Reject malformed history; do not heal it silently.
        return messages


class _FixedTemperature:
    def __init__(self, client, temperature):
        self.client, self.temperature = client, temperature

    def chat(self, **request):
        request['temperature'] = self.temperature
        return self.client.chat(**request)


class PaperRunner(AgentFlowRunner):
    def __init__(self, client, tools, system_prompt, model, *, variant,
                 temperature=0.0, token_encoding='cl100k_base', **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f'Unknown paper variant: {variant}')
        for field in ('layers', 'compaction_policy', 'context_strategy'):
            if field in kwargs:
                raise ValueError(f'{field} is fixed by the paper variant')
        self.variant = variant
        layers = LayerConfig(*VARIANTS[variant])
        super().__init__(_FixedTemperature(client, temperature), tools, layers,
                         system_prompt, model=model, compaction_policy='budgeted_state', **kwargs)
        self.context = PaperContext(
            system_prompt, layers, tools=self.tool_specs,
            max_context_tokens=self.context.max_context_tokens,
            max_result_chars=self.context.max_result_chars,
            max_prompt_tokens=self.context.max_prompt_tokens,
            pricing=kwargs.get('pricing'), token_encoding=token_encoding)

    def summary(self):
        result = super().summary()
        result.update(variant=self.variant, layer_switches=asdict(self.layers),
                      result_references=self.context.result_references,
                      result_chars_saved=self.context.result_chars_saved,
                      method_version='agentflow_lossless_context_1',
                      token_estimator=self.context.token_estimator.metadata())
        return result


def manifest():
    assert set(VARIANTS.values()) == set(itertools.product((False, True), repeat=3))
    return {
        'main_comparison': list(MAIN_COMPARISON),
        'ablations': {name: dict(zip(('L1', 'L2', 'L3'), bits)) for name, bits in VARIANTS.items()},
        'cumulative_ablation': ['agentflow', 'without_l3', 'l1_only', 'naive'],
        'leave_one_out': ['agentflow', 'without_l1', 'without_l2', 'without_l3', 'naive'],
        'naive_definition': 'Native tool calling, full history and full tool results, no AgentFlow prompt additions, repairs, result references, compaction, or escalation.',
        'full_method': 'Lossless observations, exact-result references, structured archive memory, and size/cost-gated compaction.',
        'common_controls': ['same model and output cap', 'same temperature', 'same public service environment',
                            'same task inputs and success judge', 'same request allowance',
                            'no artificial prefix corruption in baseline', 'all auxiliary calls billed'],
        'result_rules': ['Actual executed user turns and model requests recorded separately.',
                         'Projected costs are separate from measured results.',
                         'No synthetic replacement of missing measured turns.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(manifest(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
