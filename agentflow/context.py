"""Budgeted working context for workflow agents; full observations stay local.

The reducer reads only messages actually observed by the controller. It has no
task, validator, expected-answer, or fault-schedule access.
"""
from __future__ import annotations

import copy
import json
from typing import Any

from .core import ContextBuilder, heal_tool_pairs
from .context_memory import TABLE_GUIDE, pack_snapshot
from .token_budget import PromptTokenEstimator


CONCISE_REPLY = (
    "\nFor routine confirmations and validation reports, answer in one or two "
    "sentences, normally at most 60 words. State the change and observed result; "
    "avoid repeating the catalog, full artifact, or earlier explanations. "
    "Give details when the user asks for them. Never claim validation without "
    "a matching tool result. Historical records below retain earlier user "
    "requests in order and observed tool results; they are not new tool executions."
    " A tool result containing same_result_as_tool_call means the tool just ran "
    "and returned exactly the full result of that earlier call, still visible "
    "in the conversation. Resolve the reference to read the complete result."
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _groups(messages: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for message in messages:
        if message['role'] == 'tool' and groups:
            groups[-1].append(message)
        else:
            groups.append([message])
    return groups


class BudgetedContextBuilder(ContextBuilder):
    """Keep exact user requests and deduplicated observed tool interactions.

    Plain historical assistant explanations can be folded. Tool records retain
    every occurrence's position, including repeated side effects. No fresh tool
    result is inferred from an old one. Original messages are never overwritten
    in the archive. Sizes and amortized costs are explicitly local estimates.
    """
    def __init__(self, *args, tools: list[dict] | None = None,
                 pricing: dict | None = None, reuse_requests: int = 16,
                 max_prompt_tokens: int = 1048076, token_encoding: str = 'cl100k_base', **kwargs):
        super().__init__(*args, compaction_policy='budgeted_state', **kwargs)
        self.system_prompt += CONCISE_REPLY
        self.tool_specs = copy.deepcopy(tools or [])
        self.pricing = pricing or {}
        self.reuse_requests = reuse_requests
        if max_prompt_tokens <= 0:
            raise ValueError('max_prompt_tokens must be positive')
        self.max_prompt_tokens = max_prompt_tokens
        self.token_estimator = PromptTokenEstimator(token_encoding)
        self.archive: list[dict] = []
        self._positions: dict[int, int] = {}
        self.decisions: list[dict] = []
        self._tool_sources: dict[tuple[str, str], dict] = {}
        self._raw_tool_results: dict[int, str] = {}
        self._reference_ids: set[int] = set()
        self.result_references = 0
        self.result_chars_saved = 0
        self.last_result_reference: dict | None = None

    def _remember(self):
        message = self.log[-1]
        self._positions[id(message)] = len(self.archive)
        self.archive.append(copy.deepcopy(message))

    def append_user(self, content: str) -> None:
        super().append_user(content)
        self._remember()

    def append_assistant(self, message: dict[str, Any]) -> None:
        super().append_assistant(copy.deepcopy(message))
        self._remember()

    def append_tool(self, call: dict[str, Any], result: str, *, is_error: bool = False) -> None:
        self.last_result_reference = None
        # Budgeted contexts preserve complete observations. Character slicing
        # destroys JSON syntax and can remove facts needed by later requests.
        # References and lossless snapshots reduce size; the request gate
        # refuses an oversized observation instead of silently truncating it.
        self.log.append({'role': 'tool', 'tool_call_id': call.get('id', 'call_missing'),
                         'name': call.get('function', {}).get('name', 'unknown'),
                         'content': result})
        self._remember()
        message = self.log[-1]
        position = self._positions[id(message)]
        self._raw_tool_results[position] = result
        key = (message['name'], result)
        source = self._tool_sources.get(key)
        # Preserve failure diagnostics in full. Only exact successful JSON
        # results are referenced; no tool execution is skipped or cached.
        try:
            parsed = json.loads(result)
            successful = (self.layers.l1_prevention and not is_error and isinstance(parsed, dict) and 'error' not in parsed
                          and ('ok' not in parsed or parsed['ok'] is True))
        except (ValueError, TypeError):
            successful = False
        if source is not None and successful:
            reference = {'same_result_as_tool_call': source['tool_call_id']}
            if 'ok' in parsed:
                reference['ok'] = parsed['ok']
            content = _json(reference)
            if len(content) < len(message['content']):
                self.result_chars_saved += len(message['content']) - len(content)
                message['content'] = content
                self._reference_ids.add(id(message))
                self.result_references += 1
                self.last_result_reference = {
                    'tool_call_id': message['tool_call_id'],
                    'source_tool_call_id': source['tool_call_id'],
                    'original_chars': len(self.archive[position]['content']),
                    'sent_chars': len(content),
                }
                return
        if successful:
            self._tool_sources[key] = message

    def _expand_tail_references(self, tail: list[dict], head: list[dict]
                                ) -> tuple[list[dict], dict[int, int], set[int]]:
        """Resolve aliases against earlier full results in the candidate.

        Candidate copies are published only after accepting a compaction. A
        rejected candidate must not change the existing cached prefix/suffix.
        Expand only when no matching full result survives; subsequent aliases
        can refer to that expanded result without creating reference chains.
        """
        expanded = []
        positions = {}
        references = set()
        sources = {}

        def key_for(message):
            position = self._positions.get(id(message))
            if message['role'] == 'tool' and position in self._raw_tool_results:
                return (message['name'], self._raw_tool_results[position])
            return None

        for message in head:
            key = key_for(message)
            if key is not None and id(message) not in self._reference_ids:
                sources[key] = message
        for message in tail:
            key = key_for(message)
            if id(message) in self._reference_ids:
                position = self._positions[id(message)]
                source = sources.get(key)
                if source is None:
                    content = self.archive[position]['content']
                else:
                    reference = json.loads(message['content'])
                    reference['same_result_as_tool_call'] = source['tool_call_id']
                    content = _json(reference)
                    # A replacement call ID may be longer than the old one.
                    if len(content) >= len(self.archive[position]['content']):
                        source = None
                        content = self.archive[position]['content']
                if content != message['content']:
                    message = copy.deepcopy(message)
                    message['content'] = content
                    positions[id(message)] = position
                if source is not None:
                    references.add(id(message))
                elif key is not None:
                    sources[key] = message
            elif key is not None:
                sources[key] = message
            expanded.append(message)
        return expanded, positions, references

    def _refresh_tool_sources(self) -> None:
        self._tool_sources = {}
        self._reference_ids.intersection_update(id(m) for m in self.log)
        for message in self.log:
            position = self._positions.get(id(message))
            if message['role'] == 'tool' and id(message) not in self._reference_ids and position in self._raw_tool_results:
                key = (message['name'], self._raw_tool_results[position])
                self._tool_sources[key] = message

    def estimate(self, messages: list[dict]) -> int:
        return self.token_estimator.estimate(
            [{'role': 'system', 'content': self.system_prompt}] + messages, self.tool_specs)

    def observe_prompt_usage(self, messages: list[dict], prompt_tokens: int) -> None:
        self.token_estimator.observe(messages, self.tool_specs, prompt_tokens)

    def _memory(self, snapshot: dict) -> dict:
        guide = ('[Historical user requests and tool observations; positions give event order. '
                 'function_index and result_index refer to the functions and results arrays. '
                 'assistant_notes retain earlier replies at their original positions.')
        if 'tables' in snapshot:
            guide += TABLE_GUIDE
        return {'role': 'assistant', 'content': guide + ']\n' + _json(snapshot)}

    def _snapshot(self, stop: int, excluded: set[int]) -> dict:
        users = []
        observations: dict[str, dict] = {}
        calls: dict[str, tuple[dict, str]] = {}
        functions: list[dict] = []
        results: list[str] = []
        function_ids: dict[str, int] = {}
        result_ids: dict[str, int] = {}
        assistant_notes: dict[str, dict] = {}
        for position, message in enumerate(self.archive[:stop]):
            if message['role'] == 'assistant':
                for call in message.get('tool_calls', []):
                    calls[call['id']] = (call['function'], message.get('content', ''))
            if position in excluded:
                continue
            if message['role'] == 'user':
                users.append({'position': position, 'request': message['content']})
            elif message['role'] == 'assistant' and not message.get('tool_calls'):
                note = message.get('content', '')
                if note:
                    assistant_notes.setdefault(note, {'content': note, 'positions': []})['positions'].append(position)
            elif message['role'] == 'tool':
                function, note = calls[message['tool_call_id']]
                function_key = _json(function)
                if function_key not in function_ids:
                    function_ids[function_key] = len(functions)
                    functions.append(copy.deepcopy(function))
                result = message['content']
                if result not in result_ids:
                    result_ids[result] = len(results)
                    results.append(result)
                record = {'function_index': function_ids[function_key],
                          'result_index': result_ids[result]}
                if note:
                    record['assistant_note'] = note
                signature = _json(record)
                if signature not in observations:
                    observations[signature] = {**copy.deepcopy(record), 'positions': []}
                observations[signature]['positions'].append(position)
        return {'user_requests': users, 'functions': functions, 'results': results,
                'assistant_notes': list(assistant_notes.values()),
                'tool_observations': sorted(observations.values(), key=lambda o: o['positions'][-1])}

    def maybe_compact(self) -> bool:
        before = self.log
        total = self.estimate(before)
        if not self.layers.l3_adaptation:
            if total > self.max_prompt_tokens:
                self.decisions.append({'reason': 'adaptation_disabled_at_request_limit',
                                       'before_estimated_tokens': total, 'compacted': False})
                raise RuntimeError('Essential context exceeds request limit; adaptation is disabled')
            return False
        # The configured working budget applies to mutable history. Immutable
        # system instructions and tool schemas cannot be compressed and must
        # not make the soft target impossible before any history is added.
        fixed = self.estimate([])
        history_budget = max(0, min(self.max_context_tokens, self.max_prompt_tokens - fixed))
        trigger = fixed + int(history_budget * .8)
        if total <= min(trigger, self.max_prompt_tokens):
            return False
        normalized = heal_tool_pairs(before)
        # An in-flight call/result pair must never be summarized or split.
        if normalized != before:
            self.decisions.append({'reason': 'incomplete_tool_group', 'compacted': False})
            if total > self.max_prompt_tokens:
                raise RuntimeError('Essential context exceeds request limit with an incomplete tool group')
            return False
        groups = _groups(before)
        if len(groups) < 6:
            if total > self.max_prompt_tokens:
                self.decisions.append({'reason': 'essential_records_exceed_request_limit',
                                       'before_estimated_tokens': total, 'compacted': False})
                raise RuntimeError('Essential context exceeds request limit; refusing to discard records')
            return False
        head: list[dict] = []
        head_budget = min(512, history_budget // 12)
        for group in groups:
            if any(id(m) not in self._positions for m in group):
                break
            if self.token_estimator.message_tokens(head + group) > head_budget:
                break
            head.extend(group)
        head_ids = {id(m) for m in head}
        tail: list[dict] = []
        tail_budget = history_budget * .25
        last_user_group = max((i for i,g in enumerate(groups) if g[0]['role'] == 'user'), default=len(groups)-1)
        for group_index in range(len(groups)-1, -1, -1):
            group = groups[group_index]
            if any(id(m) in head_ids for m in group):
                break
            # An older synthetic memory is rebuilt from the archive below.
            # Carrying it into the tail would duplicate the same observations.
            if any(id(m) not in self._positions for m in group):
                break
            # Retain the entire current user turn, including its tool rounds.
            if group_index < last_user_group and tail and self.token_estimator.message_tokens(group + tail) > tail_budget:
                break
            tail = group + tail
        if not tail:
            return False
        tail_positions = [self._positions[id(m)] for m in tail if id(m) in self._positions]
        if not tail_positions:
            return False
        stop = min(tail_positions)
        excluded = {self._positions[id(m)] for m in head}
        # Do not remove a tool result while leaving its call outside the archive.
        snapshot = self._snapshot(stop, excluded)
        candidate_tail, candidate_positions, candidate_references = self._expand_tail_references(tail, head)
        plain = head + [self._memory(snapshot)] + candidate_tail
        pooled = head + [self._memory(pack_snapshot(snapshot))] + candidate_tail
        # Include the decoding guide and retained messages in the comparison.
        # A dictionary is optional; small/nonrepeating results can cost more.
        candidate = min((plain, pooled), key=self.estimate)
        representation = 'row_dictionary' if candidate is pooled else 'plain_snapshot'
        after = self.estimate(candidate)
        target = fixed + int(history_budget * .6)
        # The working-context target is soft. A cache-expensive rewrite is
        # forced only near the actual request limit, not at the soft target.
        reason = 'request_limit' if total > self.max_prompt_tokens else 'amortized_cost'
        hit = float(self.pricing.get('cache_hit', .006))
        miss = float(self.pricing.get('cache_miss', .30))
        head_tokens = self.token_estimator.message_tokens(head)
        prefix = self.estimate(head)
        # Conservative cold-suffix estimate. Rates have identical units, so
        # comparing these weighted token amounts does not need a currency.
        rebuild = max(0, after - prefix) * max(0., miss - hit)
        saving = max(0, total - after) * hit * self.reuse_requests
        # A target is a desired headroom, not permission to discard facts. A
        # smaller yet useful candidate may fit the budget without reaching 60%.
        fits_request = after <= self.max_prompt_tokens
        meets_soft_target = after <= target or (after <= fixed + history_budget * .85 and after <= total * .75)
        # At the hard request boundary, retain every required record and use
        # any strictly smaller candidate that fits. Desired headroom and
        # amortized savings govern optional rewrites, not recovery from a
        # request that otherwise cannot be sent.
        fits = fits_request and (reason == 'request_limit' or meets_soft_target)
        beneficial = saving > rebuild
        # Optional cost optimization requires a material reduction. At the
        # hard limit, a strictly smaller fitting candidate restores feasibility;
        # the estimator already includes its calibrated safety margin.
        material_reduction = after <= total * .90
        hard_recovery = reason == 'request_limit' and after < total
        accepted = fits and (hard_recovery or (material_reduction and beneficial))
        decision = {'before_estimated_tokens': total, 'after_estimated_tokens': after,
                    'target_estimated_tokens': target, 'reason': reason,
                    'estimated_rebuild_weight': rebuild, 'estimated_saving_weight': saving,
                    'reuse_requests': self.reuse_requests, 'compacted': accepted,
                    'fits_request_limit': fits_request, 'meets_soft_target': meets_soft_target,
                    'minimum_reduction_fraction': 0.0 if reason == 'request_limit' else .10,
                    'material_token_reduction': material_reduction,
                    'fixed_prefix_estimated_tokens': fixed, 'history_budget_tokens': history_budget,
                    'trigger_estimated_tokens': trigger, 'hard_limit_recovery': hard_recovery and fits,
                    'representation': representation,
                    'plain_candidate_estimated_tokens': self.estimate(plain),
                    'pooled_candidate_estimated_tokens': self.estimate(pooled),
                    'token_estimator': self.token_estimator.metadata()}
        decision['max_prompt_tokens'] = self.max_prompt_tokens
        if not fits:
            decision['reason'] = 'essential_records_exceed_target'
        elif not material_reduction and reason != 'request_limit':
            decision['reason'] = 'insufficient_token_reduction'
        self.decisions.append(decision)
        if not accepted:
            if total > self.max_prompt_tokens:
                raise RuntimeError('Essential context exceeds request limit; refusing to discard records')
            return False
        self.log = candidate
        # Drop IDs of removed objects: Python can reuse them for a later memory
        # message, which must never acquire an unrelated archive position.
        self._positions = {
            id(m): candidate_positions.get(id(m), self._positions.get(id(m)))
            for m in head + candidate_tail
        }
        self._reference_ids.update(candidate_references)
        self._refresh_tool_sources()
        self.compactions += 1
        self.preserved_prefix_tokens = head_tokens
        return True
