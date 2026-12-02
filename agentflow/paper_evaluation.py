"""Run the current paper variants on unchanged public service questions.

Prepare is offline. Run requires explicit source/output/config paths and an API
key environment variable. Missing comparator prerequisites are never substituted
with a different method. All-off is naive; historical stable is not accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from .core import OpenAICompatClient
from .paper_experiments import PaperRunner, VARIANTS, manifest as matrix
from .recording import Journal, RecordingClient, atomic_json
from .service_baselines.ufold import UFoldRunner
from .service_runtime import PublicServiceTools
from .service_workloads import load_human_resources, reference_table, grade_table


SYSTEM = (
    'Answer the user question using the available read-only data services. Obtain '
    'evidence through tools before answering. Each optional service argument is '
    'a two-item array [value, operator]. Operators are EQUAL, GREATER, GREATER OR '
    'EQUAL, MINOR, MINOR OR EQUAL, and LIKE. Omitted arguments apply no filter. '
    'Return the final answer as a JSON object with columns (column names) and rows '
    '(lists of scalar values). No prose or code fences. Use the requested column '
    'order and no extra columns.'
)


def prepare(source, config):
    cases, _, _ = load_human_resources(source)
    available = {case['id']: case for case in cases}
    ids = config['task_ids']
    if not ids or len(ids) != len(set(ids)) or set(ids) - available.keys():
        raise ValueError('Explicit unique public task IDs are required')
    variants = config['variants']
    if not variants or len(variants) != len(set(variants)):
        raise ValueError('Explicit unique variants are required')
    unsupported = set(variants) - (VARIANTS.keys() | {'u_fold'})
    if unsupported:
        raise ValueError(f'Comparator execution prerequisites unresolved: {sorted(unsupported)}')
    if set(config['row_order']) != set(ids) or any(type(x) is not bool for x in config['row_order'].values()):
        raise ValueError('Freeze an explicit row-order rule for every selected task')
    for field in ('max_output_tokens', 'input_token_ceiling', 'max_requests', 'max_requests_per_task', 'max_context_tokens', 'max_result_chars'):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f'Invalid {field}')
    if config['max_output_tokens'] >= config['input_token_ceiling'] or config['max_cost_usd'] <= 0:
        raise ValueError('Invalid request or spending allowance')
    if config['model'] != config['pricing']['model']:
        raise ValueError('Price/model mismatch')
    trials = []
    for index, task in enumerate(ids):
        order = variants if index % 2 == 0 else list(reversed(variants))
        for variant in order:
            trials.append({'id': f'{task}__{variant}', 'task_id': task, 'variant': variant})
    return {'kind': 'public_service_single_turn_evaluation', 'method_version': 'paper_budgeted_context_v1',
            'system_prompt': SYSTEM, 'config': config, 'trials': trials,
            'user_turns_per_trial': 1, 'planned_task_trials': len(trials),
            'is_30_turn_experiment': False, 'matrix': matrix(),
            'source_task_origin': 'Pinned ICWS author workload; no generated questions.',
            'split_note': 'Author test file overlaps train.json; no training examples used in this run.'}


def run(source, directory, config, *, backend=None):
    prepared = prepare(source, config)
    if (directory / 'events.jsonl').exists():
        raise ValueError('Existing run found; use a new directory, do not overwrite measured records')
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / 'manifest.json', prepared)
    if backend is None:
        backend = OpenAICompatClient(provider=config['provider'], base_url=config['base_url'],
                                     api_key_env=config['api_key_env'], timeout=config['timeout_seconds'])
    journal = Journal(directory, [getattr(backend, 'api_key', '')])
    recorder = RecordingClient(backend, journal, config)
    cases, references, database = load_human_resources(source)
    by_id = {case['id']: case for case in cases}
    results = []
    for trial in prepared['trials']:
        recorder.session_id = trial['id']
        tools = PublicServiceTools(source)
        common = dict(provider=config['provider'], max_output_tokens=config['max_output_tokens'],
                      max_context_tokens=config['max_context_tokens'], max_result_chars=config['max_result_chars'],
                      input_token_limit=config['input_token_ceiling'], pricing=config['pricing'],
                      emit=lambda event: journal.append({'trial': recorder.session_id, 'event': event}))
        if trial['variant'] == 'u_fold':
            runner = UFoldRunner(recorder, tools, SYSTEM, config['model'],
                                 folding_max_tokens=config['max_output_tokens'], **common)
        else:
            runner = PaperRunner(recorder, tools, SYSTEM, config['model'], variant=trial['variant'], **common)
        task = by_id[trial['task_id']]
        calls_before = recorder.calls
        start = time.monotonic()
        result = {**trial, 'actual_user_turns': 1, 'success': False}
        try:
            answer = runner.run_turn(json.dumps({'question': task['question'], 'evidence': task['evidence']},
                                               ensure_ascii=False), 1, config['max_requests_per_task'] - 1)
            result['answer'] = answer
            table = json.loads(answer)
            expected = reference_table(database, references[trial['task_id']])
            result['answer_correct'] = grade_table(table, expected, ordered=config['row_order'][trial['task_id']])
            result['service_used'] = any(c['status'] == 'ok' for c in tools.session.calls)
            result['success'] = result['answer_correct'] and result['service_used']
            result['status'] = 'completed'
        except Exception as exc:
            result.update(status='error', error_type=type(exc).__name__, error=str(exc))
        tools.graded_success = result['success']
        result.update(model_requests=recorder.calls - calls_before,
                      latency_seconds=time.monotonic() - start, service_calls=tools.session.calls,
                      summary=runner.summary())
        results.append(journal.redact(result))
        atomic_json(directory / 'results.json', results)
        journal.append({'type': 'trial_finished', **result})
        print(json.dumps({k: result[k] for k in ('id', 'status', 'success', 'model_requests')}), flush=True)
        if result.get('error_type') in ('BudgetExceeded', 'RuntimeError'):
            break
    report = {'kind': prepared['kind'], 'actual_task_trials': len(results), 'actual_user_turns_per_trial': 1,
              'planned_task_trials': len(prepared['trials']), 'model_requests': recorder.calls,
              'token_price_estimate_usd': recorder.committed_cost, 'cost_complete': not recorder.incomplete_cost,
              'billing_kind': 'token-price estimate, not relay invoice', 'is_30_turn_experiment': False,
              'variants': {name: {'successful': sum(r['success'] for r in results if r['variant'] == name),
                                  'executed': sum(r['variant'] == name for r in results)} for name in config['variants']}}
    atomic_json(directory / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.action == 'prepare':
        atomic_json(args.out / 'manifest.json', prepare(args.source, config))
        print('Prepared offline; no model requests sent.')
    else:
        run(args.source, args.out, config)


if __name__ == '__main__':
    main()
