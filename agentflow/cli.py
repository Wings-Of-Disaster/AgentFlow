"""AgentFlow workflow CLI, using the paper controller by default."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .core import FaultProfile, LayerConfig, MockServiceTools, OpenAICompatClient, run_id_seed
from .recording import BudgetExceeded, Journal, RecordingClient, atomic_json, digest, now
from .paper_experiments import PaperRunner, VARIANTS
from .tasks import SYSTEM_PROMPT, TASKS, manifest as task_manifest, requirements, turns
from .workflows import valid_fixture, validate_workflow

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'default_config.json'
CONFIGS = {name: (LayerConfig(*bits), 'budgeted_state') for name, bits in VARIANTS.items()}
CONFIGS['agentflow_budgeted'] = CONFIGS['agentflow']
for bits in VARIANTS.values():
    CONFIGS['budgeted_' + ''.join(str(int(x)) for x in bits)] = (LayerConfig(*bits), 'budgeted_state')


class FixtureClient:
    """Oracle fixtures for testing orchestration plumbing, explicitly outside evaluation."""
    def __init__(self, tools):
        self.tools = tools

    def chat(self, model, messages, tools=None, max_tokens=500, temperature=0.1):
        if messages[-1]['role'] != 'tool':
            function = {'name': 'compose_workflow', 'arguments': json.dumps({'workflow': valid_fixture(self.tools.requirements)})}
        elif messages[-1].get('name') == 'compose_workflow':
            function = {'name': 'validate_workflow', 'arguments': '{"path":"checkout_flow.json"}'}
        else:
            function = None
        message = {'role': 'assistant', 'content': '' if function else 'Offline fixture finished.'}
        if function:
            message['tool_calls'] = [{'id': 'fixture', 'type': 'function', 'function': function}]
        prompt = max(1, len(json.dumps(messages)) // 4)
        return {'model': 'offline-fixture', 'choices': [{'message': message, 'finish_reason': 'tool_calls' if function else 'stop'}],
                'usage': {'prompt_tokens': prompt, 'completion_tokens': 40, 'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': prompt}}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def load_settings(args) -> dict:
    settings = json.loads(args.config.read_text())
    for key in ('model', 'base_url', 'fault_profile'):
        if getattr(args, key, None):
            settings[key] = getattr(args, key)
    if os.environ.get('AGENTFLOW_BASE_URL'):
        settings['base_url'] = os.environ['AGENTFLOW_BASE_URL']
    for key in ('tasks', 'configs', 'seeds'):
        value = getattr(args, key, None)
        if value:
            settings[key] = value.split(',') if key != 'seeds' else [int(x) for x in value.split(',')]
    if getattr(args, 'max_cost_usd', None) is not None:
        settings['max_cost_usd'] = args.max_cost_usd
    if getattr(args, 'context_tokens', None) is not None:
        settings['max_context_tokens'] = args.context_tokens
    settings['turn_limit'] = args.max_turns
    if set(settings['tasks']) - set(TASKS) or not settings['tasks']:
        raise ValueError('Unknown or empty task list')
    if set(settings['configs']) - set(CONFIGS) or not settings['configs']:
        raise ValueError('Unknown or empty configuration list')
    for key in ('tasks', 'configs', 'seeds'):
        if not settings[key] or len(settings[key]) != len(set(settings[key])):
            raise ValueError(f'{key} must be non-empty and contain no duplicates')
    if any(type(x) is not int or x < 0 for x in settings['seeds']):
        raise ValueError('Seeds must be non-negative integers')
    for key in ('max_output_tokens', 'max_requests_per_turn', 'max_context_tokens', 'max_result_chars', 'max_requests', 'input_token_ceiling', 'timeout_seconds'):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('max_cost_usd', 'request_delay_seconds'):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be a finite non-negative number')
    if settings['thinking'] not in ('enabled', 'disabled'):
        raise ValueError('thinking must be enabled or disabled')
    if settings['fault_profile'] not in ('none', 'controlled'):
        raise ValueError('fault_profile must be none or controlled')
    if settings['model'] != settings['pricing']['model']:
        raise ValueError('Override the model and matching pricing together in the config file')
    for key in ('cache_hit', 'cache_miss', 'output'):
        if type(settings['pricing'][key]) not in (int, float) or not math.isfinite(settings['pricing'][key]) or settings['pricing'][key] < 0:
            raise ValueError(f'Invalid pricing rate: {key}')
    if settings['pricing']['cache_miss'] < settings['pricing']['cache_hit']:
        raise ValueError('cache_miss rate must be at least cache_hit rate')
    if settings['provider'] != 'deepseek' and settings['thinking'] == 'enabled':
        raise ValueError('Thinking-mode mapping is currently provided for DeepSeek only')
    return settings


def schedule(settings):
    sessions = []
    for task in settings['tasks']:
        for seed in settings['seeds']:
            configs = settings['configs'][:]
            random.Random(run_id_seed(task, seed)).shuffle(configs)
            for config in configs:
                sessions.append({'id': f'{task}-seed{seed}-{config}', 'task': task, 'seed': seed, 'config': config})
    return sessions


def code_identity():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    files = {p.name: digest(p.read_text()) for p in sorted((ROOT / 'agentflow').glob('*.py'))}
    return {'git_commit': commit, 'harness_files': files}


def public_settings(settings):
    result = copy.deepcopy(settings)
    # Retain endpoint identity without leaking a private gateway URL.
    result['endpoint_sha256'] = digest(result.pop('base_url'))
    return result


def export_report(directory: Path):
    journal = Journal(directory)
    events = journal.read()
    outcomes = sorted((directory / 'sessions').glob('*/result.json'))
    rows = []
    for file in outcomes:
        result = json.loads(file.read_text())
        sid = result['id']
        started = [e for e in events if e.get('session_id') == sid and e['type'] == 'request_started']
        done = [e for e in events if e.get('session_id') == sid and e['type'] == 'request_finished']
        complete = len(started) == len(done) and all(e['cost_complete'] for e in done)
        cost = sum(e['estimated_cost_usd'] for e in done) if complete else None
        cache_available = bool(done) and all(e['usage']['cache_available'] for e in done)
        prompt = sum(e['usage']['prompt_tokens'] for e in done)
        hits = sum(e['usage']['cache_hit_tokens'] for e in done)
        rows.append({**{key: result[key] for key in ('id', 'task', 'seed', 'config', 'status', 'success', 'latency_ms')},
                     'requests': len(started), 'cost_usd': cost, 'prompt_tokens': prompt,
                     'completion_tokens': sum(e['usage']['completion_tokens'] for e in done),
                     'cache_hit_tokens': hits if cache_available else None,
                     'cache_miss_tokens': sum(e['usage']['cache_miss_tokens'] for e in done) if cache_available else None,
                     'cache_hit_ratio': hits / prompt if cache_available and prompt else None,
                     'compactions': result['summary']['compactions']})
    grouped = []
    for config in sorted({r['config'] for r in rows}):
        group = [r for r in rows if r['config'] == config]
        valid = sum(r['success'] for r in group)
        total_cost = sum(r['cost_usd'] for r in group) if all(r['cost_usd'] is not None for r in group) else None
        cache_available = all(r['cache_hit_tokens'] is not None for r in group)
        prompt = sum(r['prompt_tokens'] for r in group)
        grouped.append({'config': config, 'sessions': len(group), 'valid': valid, 'success_rate': valid / len(group),
                        'estimated_cost_usd': total_cost,
                        'cost_per_valid_usd': total_cost / valid if valid and total_cost is not None else None,
                        'mean_latency_ms': sum(r['latency_ms'] for r in group) / len(group),
                        'cache_hit_ratio': sum(r['cache_hit_tokens'] for r in group) / prompt if cache_available and prompt else None,
                        'prompt_tokens': prompt,
                        'cache_miss_tokens': sum(r['cache_miss_tokens'] for r in group) if cache_available else None})
    run_manifest = json.loads((directory / 'manifest.json').read_text())
    starts = {e['request_id']: e for e in events if e['type'] == 'request_started'}
    ends = {e['request_id']: e for e in events if e['type'] in ('request_finished', 'request_failed')}
    accounting = {'requests_started': len(starts), 'requests_without_complete_cost': sum(k not in ends or not ends[k].get('cost_complete') for k in starts),
                  'budget_charged_usd': sum(ends[k].get('budget_charge_usd', e['reservation_usd']) if k in ends else e['reservation_usd'] for k, e in starts.items()),
                  'unfinished_session_ids': sorted({e['session_id'] for e in starts.values()} - {r['id'] for r in rows})}
    result = {'kind': run_manifest['kind'], 'pricing': run_manifest['settings']['pricing'], 'accounting': accounting, 'summary': grouped, 'sessions': rows}
    atomic_json(directory / 'summary.json', result)
    if rows:
        with (directory / 'sessions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['% Generated from ' + result['kind'] + '; offline fixtures are not model evaluation.',
             r'\begin{tabular}{lrrrr}', r'\toprule', r'Configuration & Valid & USD/valid & Miss tokens & Hit (\%) \\', r'\midrule']
    def fmt(value, digits=5):
        return 'xxx' if value is None else f'{value:.{digits}f}'
    for item in grouped:
        label = item['config'].replace('_', r'\_')
        hit = item['cache_hit_ratio']
        lines.append(f"{label} & {item['valid']}/{item['sessions']} & {fmt(item['cost_per_valid_usd'])} & {fmt(item['cache_miss_tokens'], 0)} & {fmt(hit * 100 if hit is not None else None, 1)} " + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (directory / 'table.tex').write_text('\n'.join(lines) + '\n')
    return result


def collect(args, settings):
    offline = args.command == 'offline'
    secret = os.environ.get(settings['api_key_env'], '')
    if not offline and not secret:
        raise ValueError(f"Set {settings['api_key_env']} before live collection; do not place keys in config files")
    directory = args.out or ROOT / 'results' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    if directory.exists() and not args.resume:
        raise ValueError('Output directory already exists; choose a new directory or use --resume')
    directory.mkdir(parents=True, exist_ok=True)
    identity = {'settings': public_settings(settings), 'code': code_identity(), 'tasks': [task_manifest(t) for t in settings['tasks']],
                'sessions': schedule(settings), 'kind': 'offline_fixture' if offline else 'live_model_evaluation'}
    manifest_file = directory / 'manifest.json'
    if manifest_file.exists():
        previous = json.loads(manifest_file.read_text())
        if previous['identity_sha256'] != digest(identity):
            raise ValueError('Resume refused: code, endpoint, task, pricing, or settings differ from saved manifest')
    else:
        atomic_json(manifest_file, {**identity, 'created_at': now(), 'identity_sha256': digest(identity)})
    lock = directory / 'run.lock'
    if lock.exists() and args.resume:
        owner = json.loads(lock.read_text())
        if owner['host'] == socket.gethostname():
            try:
                os.kill(owner['pid'], 0)
            except ProcessLookupError:
                lock.unlink()
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError('Another process owns run.lock; do not run concurrent collectors in one directory') from None
    with os.fdopen(descriptor, 'w') as stream:
        json.dump({'pid': os.getpid(), 'host': socket.gethostname()}, stream)
    journal = Journal(directory, [secret])
    if offline:
        settings = {**settings, 'request_delay_seconds': 0}
    recorder = RecordingClient(None, journal, settings)
    interrupted = False
    try:
        for session in identity['sessions']:
            target = directory / 'sessions' / session['id']
            outcome = target / 'result.json'
            if outcome.exists() and json.loads(outcome.read_text())['status'] == 'completed':
                continue
            target.mkdir(parents=True, exist_ok=True)
            tools = MockServiceTools()
            backend = FixtureClient(tools) if offline else OpenAICompatClient(provider=settings['provider'],
                      api_key=secret, base_url=settings['base_url'], timeout=settings['timeout_seconds'], thinking=settings['thinking'])
            recorder.backend, recorder.session_id = backend, session['id']
            layers, policy = CONFIGS[session['config']]
            profile = FaultProfile.realistic(run_id_seed(session['task'], session['seed'])) if settings['fault_profile'] == 'controlled' else FaultProfile.none()
            options = dict(model=settings['model'],
                        escalation_model=settings['model'], provider=settings['provider'], fault_profile=profile,
                        inject_failures=settings['fault_profile'] != 'none',
                        max_context_tokens=settings['max_context_tokens'], max_result_chars=settings['max_result_chars'],
                        max_output_tokens=settings['max_output_tokens'],
                        pricing=settings['pricing'],
                        input_token_limit=settings['input_token_ceiling'],
                        emit=lambda event: journal.append({'session_id': session['id'], **event}))
            bits = (layers.l1_prevention, layers.l2_repair, layers.l3_adaptation)
            variant = next(name for name, flags in VARIANTS.items() if flags == bits)
            runner = PaperRunner(recorder, tools, SYSTEM_PROMPT, variant=variant, **options)
            journal.append({'type': 'session_started', **session})
            started = time.monotonic()
            status, error = 'completed', None
            completed_turns = 0
            try:
                for index, text in enumerate(turns(session['task'])[:settings['turn_limit']], 1):
                    tools.requirements = requirements(session['task'], index)
                    runner.run_turn(text, index, max_tool_rounds=settings['max_requests_per_turn'] - 1)
                    completed_turns = index
                    atomic_json(target / 'checkpoint.json', journal.redact({'turn': index, 'summary': runner.summary(), 'files': tools.files}))
            except KeyboardInterrupt:
                status, error, interrupted = 'interrupted', 'KeyboardInterrupt', True
            except Exception as exc:
                status, error = 'error', type(exc).__name__ + ': ' + str(exc)
            validation = validate_workflow(tools.files.get('checkout_flow.json', ''), tools.requirements, tools.catalog)
            for path, content in tools.files.items():
                # Tools are in-memory; only the fixed workflow path is exported to disk.
                if path == 'checkout_flow.json':
                    (target / path).write_text(journal.redact(content), encoding='utf-8')
            result = {**session, 'status': status, 'success': status == 'completed' and validation.ok and completed_turns == 30,
                      'completed_turns': completed_turns, 'artifact_valid': validation.ok,
                      'error': error, 'latency_ms': (time.monotonic() - started) * 1000,
                      'validation': asdict(validation), 'summary': runner.summary()}
            atomic_json(outcome, journal.redact(result))
            journal.append({'type': 'session_finished', **{k: v for k, v in result.items() if k != 'summary'}})
            export_report(directory)
            print(f"{session['id']}: status={status}, valid={result['success']}, requests={recorder.calls}", flush=True)
            if interrupted:
                break
            if status != 'completed':
                raise RuntimeError(f'Collection stopped at {session["id"]}: {error}; saved at {directory}')
    finally:
        lock.unlink(missing_ok=True)
        if (directory / 'sessions').exists():
            export_report(directory)
    print(f'Saved {identity["kind"]}: {directory}')
    return 130 if interrupted else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'check', 'offline', 'run', 'report'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--tasks')
    parser.add_argument('--configs')
    parser.add_argument('--seeds')
    parser.add_argument('--max-turns', type=positive_int, default=30)
    parser.add_argument('--context-tokens', type=positive_int)
    parser.add_argument('--max-cost-usd', type=float)
    parser.add_argument('--fault-profile', choices=['none', 'controlled'])
    parser.add_argument('--model')
    parser.add_argument('--base-url')
    args = parser.parse_args(argv)
    try:
        if args.command == 'report':
            if args.out is None:
                raise ValueError('report requires --out EXISTING_RUN_DIRECTORY')
            result = export_report(args.out)
            print(json.dumps(result['summary'], indent=2))
            return 0
        settings = load_settings(args)
        if args.command in ('plan', 'check'):
            sessions = schedule(settings)
            print(json.dumps({'model': settings['model'], 'kind': 'plan_only_no_api_calls', 'sessions': len(sessions),
                'user_turns_per_session': min(30, args.max_turns), 'max_requests': min(len(sessions) * min(30, args.max_turns) * settings['max_requests_per_turn'], settings['max_requests']),
                'max_cost_usd': settings['max_cost_usd'], 'api_key_present': bool(os.environ.get(settings['api_key_env'])),
                'configs': settings['configs'], 'tasks': settings['tasks']}, indent=2))
            if args.command == 'check' and not os.environ.get(settings['api_key_env']):
                print(f'Missing environment variable: {settings["api_key_env"]}', file=sys.stderr)
                return 2
            return 0
        return collect(args, settings)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
