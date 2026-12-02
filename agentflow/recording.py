"""Crash-resistant JSON records and request-level budget accounting."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .core import usage_from_response


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class Journal:
    def __init__(self, directory: Path, secrets: list[str] = ()):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / 'events.jsonl'
        self.secrets = [s for s in secrets if s]
        # Truncate an interrupted final line, preserving every complete event.
        if self.path.exists():
            raw = self.path.read_bytes()
            complete = raw[:raw.rfind(b'\n') + 1]
            if complete != raw:
                with self.path.open('r+b') as stream:
                    stream.truncate(len(complete))

    def redact(self, data: Any) -> Any:
        if isinstance(data, str):
            for secret in self.secrets:
                data = data.replace(secret, '[REDACTED]')
            return data
        if isinstance(data, list):
            return [self.redact(item) for item in data]
        if isinstance(data, dict):
            return {self.redact(key): self.redact(value) for key, value in data.items()}
        return data


    def append(self, data: dict) -> None:
        event = self.redact({'timestamp': now(), **data})
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines()]


class BudgetExceeded(RuntimeError):
    pass


class RecordingClient:
    def __init__(self, backend: Any, journal: Journal, settings: dict):
        self.backend, self.journal, self.settings = backend, journal, settings
        self.provider = settings['provider']
        self.session_id = ''
        self.request_index = 0
        events = journal.read()
        self.calls = sum(e['type'] == 'request_started' for e in events)
        starts = {e['request_id']: e for e in events if e['type'] == 'request_started'}
        ends = {e['request_id']: e for e in events if e['type'] in ('request_finished', 'request_failed')}
        self.committed_cost = sum(ends[k].get('budget_charge_usd', s['reservation_usd']) if k in ends else s['reservation_usd'] for k, s in starts.items())
        self.incomplete_cost = any(k not in ends or not ends[k].get('cost_complete', False) for k in starts)

    def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int = 500, temperature: float = 0.1) -> dict:
        if model != self.settings['model'] or model != self.settings['pricing']['model']:
            raise ValueError('Model must match the frozen pricing configuration')
        rates = self.settings['pricing']
        reservation = (self.settings['input_token_ceiling'] * max(rates['cache_hit'], rates['cache_miss']) + max_tokens * rates['output']) / 1e6
        if self.calls >= self.settings['max_requests']:
            raise BudgetExceeded('Request limit reached')
        if self.committed_cost + reservation > self.settings['max_cost_usd']:
            raise BudgetExceeded('Remaining budget is below the worst-case request reservation')
        self.calls += 1
        self.request_index += 1
        request_id = f'request-{self.calls:07d}'
        payload = {'model': model, 'messages': copy.deepcopy(messages), 'tools': copy.deepcopy(tools),
                   'max_tokens': max_tokens, 'temperature': temperature}
        self.journal.append({'type': 'request_started', 'session_id': self.session_id,
                             'request_id': request_id, 'reservation_usd': reservation, 'request': payload})
        started = time.monotonic()
        try:
            response = self.backend.chat(**payload)
        except Exception as exc:
            self.committed_cost += reservation
            self.incomplete_cost = True
            self.journal.append({'type': 'request_failed', 'session_id': self.session_id,
                                 'request_id': request_id, 'error_type': type(exc).__name__,
                                 'elapsed_ms': (time.monotonic() - started) * 1000,
                                 'budget_charge_usd': reservation, 'cost_complete': False})
            raise
        usage = usage_from_response(response, self.provider)
        complete = usage.available and usage.accounting_valid
        if complete:
            if usage.cache_available:
                cost = (usage.cache_hit_tokens * rates['cache_hit'] + usage.cache_miss_tokens * rates['cache_miss'] + usage.completion_tokens * rates['output']) / 1e6
            else:
                cost = (usage.prompt_tokens * rates['cache_miss'] + usage.completion_tokens * rates['output']) / 1e6
        else:
            cost = None
        charge = cost if cost is not None else reservation
        self.committed_cost += charge
        self.incomplete_cost = self.incomplete_cost or not complete
        self.journal.append({'type': 'request_finished', 'session_id': self.session_id,
                             'request_id': request_id, 'response': response, 'usage': usage.__dict__,
                             'elapsed_ms': (time.monotonic() - started) * 1000,
                             'estimated_cost_usd': cost, 'budget_charge_usd': charge,
                             'cost_complete': complete, 'cache_cost_is_upper_bound': not usage.cache_available})
        delay = self.settings.get('request_delay_seconds', 0)
        if delay:
            time.sleep(delay)
        if not complete:
            raise RuntimeError('Endpoint usage is missing or inconsistent; request saved, collection stopped')
        if self.committed_cost > self.settings['max_cost_usd']:
            raise BudgetExceeded('Reported cost exceeded the configured reservation; collection stopped')
        return response
