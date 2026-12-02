"""Explicit local BPE estimates, with feedback from measured prompt usage.

The encoding and chat overhead are proxies, not a claim about a relay's model
identity. Measured usage is kept separate and can raise the budgeting margin.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache


class PromptTokenEstimator:
    def __init__(self, encoding='cl100k_base', margin=1.05):
        if not math.isfinite(margin) or margin < 1:
            raise ValueError('token budget margin must be finite and at least 1')
        try:
            import tiktoken
        except ImportError as exc:
            raise RuntimeError('Budgeted context needs tiktoken. Install configs/context-requirements.txt.') from exc
        self.encoder = tiktoken.get_encoding(encoding)
        self.encoding = encoding
        self.margin = margin
        self.observed_ratio = 1.0
        self.observations = 0
        # Bound retained text as well as entry count; large tool outputs must
        # not accumulate in an unbounded tokenization cache.
        self._count_cached = lru_cache(maxsize=512)(self._count)

    def _count(self, text):
        return len(self.encoder.encode(text, disallowed_special=()))

    def text_tokens(self, text):
        return self._count_cached(text) if len(text) <= 16384 else self._count(text)

    def message_tokens(self, messages):
        total = 0
        for message in messages:
            total += 4  # Explicit proxy for per-message protocol overhead.
            for key in ('role', 'content', 'reasoning_content', 'name', 'tool_call_id', 'tool_calls'):
                value = message.get(key)
                if value is not None:
                    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                    total += self.text_tokens(text)
        return total

    def raw_estimate(self, messages, tools):
        schemas = json.dumps(tools, ensure_ascii=False, separators=(',', ':'))
        return 3 + self.message_tokens(messages) + (self.text_tokens(schemas) + 8 if tools else 0)

    def estimate(self, messages, tools):
        return math.ceil(self.raw_estimate(messages, tools) * self.margin * self.observed_ratio)

    def observe(self, messages, tools, prompt_tokens):
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
            return
        raw = self.raw_estimate(messages, tools)
        self.observed_ratio = max(self.observed_ratio, prompt_tokens / raw)
        self.observations += 1

    def metadata(self):
        return {'kind': 'bpe_proxy', 'encoding': self.encoding, 'margin': self.margin,
                'observed_max_ratio': self.observed_ratio, 'observations': self.observations,
                'provider_exact': False}
