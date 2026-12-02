"""Common recorded evaluation of naive, AgentFlow and three service methods.

All variants get the same original questions, evidence, catalog information,
three-row public samples, model, per-request output cap and total request cap.
Author algorithms use original prompts and parameters without tuning.
"""
from .service_protocol import question_with_output_contract

import argparse
import hashlib
import json
from pathlib import Path
import time

from .core import OpenAICompatClient
from .paper_evaluation import SYSTEM
from .paper_experiments import PaperRunner, VARIANTS
from .recording import Journal, RecordingClient, atomic_json
from .service_baselines.data_service import DataServiceComposition
from .service_baselines.dhgl import DHGL
from .service_baselines.ufold import UFoldRunner
from .service_execution import DHGLExecutionAdapter, PlanBinder
from .service_protocol import public_inputs, load_corrector, load_vectors
from .service_runtime import PublicServiceTools
from .service_sandbox import IsolatedPipelineExecutor
from .service_workloads import load_human_resources, reference_table, grade_table


class TrialRequestLimit(Exception):
    pass


def retryable_result(row):
    if row.get('error_type') == 'BudgetExceeded':
        return True
    error = row.get('error', '')
    return ('Model endpoint transport failure' in error or
            error in {'Model endpoint returned HTTP ' + str(code) for code in (429, 500, 502, 503, 504)} or
            error.startswith('Endpoint usage is missing') or error == 'Endpoint returned no completion choices')


class TrialClient:
    """Count auxiliary calls and regular calls against one per-task limit."""
    def __init__(self, recorder, limit):
        self.recorder, self.limit, self.before = recorder, limit, recorder.calls

    def chat(self, **kwargs):
        if self.recorder.calls - self.before >= self.limit:
            raise TrialRequestLimit('Common total model-request limit reached')
        return self.recorder.chat(**kwargs)


def prepare(source, config):
    cases, _, _ = load_human_resources(source)
    ids, variants = config['task_ids'], config['variants']
    if not ids or len(set(ids)) != len(ids) or set(ids) - {t['id'] for t in cases}:
        raise ValueError('Explicit unique public task IDs required')
    if not variants or len(set(variants)) != len(variants) or set(variants) - (set(VARIANTS) | {'dhgl', 'data_service_composition', 'u_fold'}):
        raise ValueError('Invalid experiment variants')
    if set(config['row_order']) != set(ids) or any(type(x) is not bool for x in config['row_order'].values()):
        raise ValueError('Explicit row-order rules required')
    if config.get('output_columns') is not None:
        if set(config['output_columns']) != set(ids) or any(
                not isinstance(columns, list) or not columns or
                any(not isinstance(column, str) or not column for column in columns)
                for columns in config['output_columns'].values()):
            raise ValueError('Explicit output columns required for every task')
    for field in ('max_output_tokens', 'input_token_ceiling', 'max_requests', 'max_requests_per_task', 'max_context_tokens', 'max_result_chars'):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f'Invalid {field}')
    if config['model'] != config['pricing']['model'] or config['max_cost_usd'] <= 0:
        raise ValueError('Invalid model/pricing or budget')
    public = public_inputs(source, config.get('dhgl_source') if 'dhgl' in variants else None)
    trials = []
    for index, task_id in enumerate(ids):
        offset = (config.get('order_offset', 0) + index) % len(variants)
        order = variants[offset:] + variants[:offset]
        for variant in order:
            trials.append({'id': f'{task_id}__{variant}', 'task_id': task_id, 'variant': variant})
    if config.get('resume_from'):
        previous = json.loads((Path(config['resume_from']) / 'manifest.json').read_text())['config']
        for field in ('provider', 'model', 'max_output_tokens', 'input_token_ceiling',
                      'max_requests_per_task', 'max_context_tokens', 'max_result_chars',
                      'pricing', 'task_ids', 'variants', 'row_order'):
            if previous[field] != config[field]:
                raise ValueError(f'Resume changes frozen field {field}')
        if previous.get('output_columns') != config.get('output_columns'):
            raise ValueError('Resume changes output schema contract')
    code_root = Path(__file__).resolve().parent
    code_paths = sorted(code_root.glob('*.py')) + sorted((code_root / 'service_baselines').glob('*.py'))
    code_hashes = {str(path.relative_to(code_root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths}
    return {'kind': 'public_service_comparison_v3' if config.get('output_columns') else 'public_service_comparison_v2',
            'config': config, 'trials': trials,
            'implementation_sha256': code_hashes,
            'public_inputs': public, 'actual_user_turns_per_trial': 1,
            'planned_task_trials': len(trials),
            'controls': ['Same public samples and catalog available to every method.',
                         'Same model, output cap, temperature 0, and total request cap including auxiliary calls.',
                         'No reference answers in model inputs; no method tuning.',
                         'Failures retained. Per-request fees are estimates; relay ledger stored separately.'],
            'method_labels': {'dhgl': 'author_code_with_one_shot_execution_adapter',
                              'data_service_composition': 'author_code_with_original_BERT_corrector',
                              'u_fold': 'minimal_paper_reproduction'},
            'split': 'Author-distributed HR tasks; not held-out from author train.json; no HR training examples used.'}


def run(source, directory, config, *, backend=None):
    directory = Path(directory)
    prepared = prepare(source, config)
    if (directory / 'events.jsonl').exists():
        raise ValueError('Existing measured run; use a new output directory')
    atomic_json(directory / 'manifest.json', prepared)
    public = prepared['public_inputs']
    executor, corrector, vectors = None, None, None
    if set(config['variants']) & {'dhgl', 'data_service_composition'}:
        executor = IsolatedPipelineExecutor(source, config['sandbox_runtime'])
        executor.preflight()
    if 'data_service_composition' in config['variants']:
        corrector = load_corrector(source, config['bert_path'])
    if 'dhgl' in config['variants']:
        vectors = load_vectors(config['word_vectors_path'])
    if backend is None:
        backend = OpenAICompatClient(provider=config['provider'], base_url=config['base_url'],
                                     api_key_env=config['api_key_env'], timeout=config['timeout_seconds'])
    journal = Journal(directory, [getattr(backend, 'api_key', '')])
    recorder = RecordingClient(backend, journal, config)
    cases, references, database = load_human_resources(source)
    by_id = {row['id']: row for row in cases}
    results = []
    retained = {}
    if config.get('resume_from'):
        prior = Path(config['resume_from'])
        # Follow the chain so repeated transport interruptions cannot cause
        # earlier completed tasks (including method failures) to be rerun.
        seen = set()
        while prior:
            if str(prior.resolve()) in seen:
                raise ValueError('Cyclic resume chain')
            seen.add(str(prior.resolve()))
            for row in json.loads((prior / 'results.json').read_text()):
                if not retryable_result(row):
                    retained.setdefault(row['id'], row)
            prior_config = json.loads((prior / 'manifest.json').read_text())['config']
            prior = Path(prior_config['resume_from']) if prior_config.get('resume_from') else None
    public_system = SYSTEM + '\nPublic service catalog and sample rows:\n' + json.dumps(
        {'catalog': public['catalog'], 'samples': public['samples']}, ensure_ascii=False)
    for trial in prepared['trials']:
        if trial['id'] in retained:
            continue
        recorder.session_id = trial['id']
        client = TrialClient(recorder, config['max_requests_per_task'])
        task, variant = by_id[trial['task_id']], trial['variant']
        query = question_with_output_contract(task, config)
        result = {**trial, 'actual_user_turns': 1, 'success': False}
        before, start = recorder.calls, time.monotonic()
        runner, service_calls = None, []
        emit = lambda event: journal.append({'trial': recorder.session_id, 'event': event})
        try:
            if variant in VARIANTS or variant == 'u_fold':
                native = PublicServiceTools(source)
                service_calls = native.session.calls
                common = dict(provider=config['provider'], max_output_tokens=config['max_output_tokens'],
                              max_context_tokens=config['max_context_tokens'], max_result_chars=config['max_result_chars'],
                              input_token_limit=config['input_token_ceiling'], pricing=config['pricing'], emit=emit)
                if variant == 'u_fold':
                    runner = UFoldRunner(client, native, public_system, config['model'],
                                         folding_max_tokens=config['max_output_tokens'], **common)
                else:
                    runner = PaperRunner(client, native, public_system, config['model'], variant=variant, **common)
                answer = runner.run_turn(json.dumps({'question': query, 'evidence': task['evidence']}, ensure_ascii=False),
                                         1, config['max_requests_per_task'] - 1)
                result['answer'] = answer
                table = json.loads(answer)
                execution_ok = any(c['status'] == 'ok' for c in service_calls)
            else:
                if variant == 'data_service_composition':
                    method = DataServiceComposition(source, client, config['model'], corrector,
                                                    max_tokens=config['max_output_tokens'], emit=emit)
                    detail = method.run(query, public['catalog'], public['parameters'], executor=executor,
                                        evidence=task['evidence'], samples=public['samples'])
                    execution_ok = detail['execution']['status'] == 'completed'
                else:
                    planner = DHGL(config['dhgl_source'], client, config['model'], vectors,
                                   max_tokens=config['max_output_tokens'], emit=emit)
                    binder = PlanBinder(client, config['model'], max_tokens=config['max_output_tokens'], emit=emit)
                    method = DHGLExecutionAdapter(planner, binder, executor)
                    planner_query = query + '\nEvidence: ' + task['evidence']
                    detail = method.run(planner_query, public['services'], public['graph'], public['training_tasks'],
                                        public['catalog'], evidence=task['evidence'], samples=public['samples'])
                    execution_ok = detail['execution_validated']
                result['method_output'] = detail
                service_calls = detail['execution']['service_calls']
                if detail['execution']['status'] != 'completed':
                    raise ValueError('Generated service pipeline failed: ' + detail['execution'].get('error', 'unknown'))
                table = detail['execution']['table']
            result['table'] = table
            result['answer_correct'] = grade_table(table, reference_table(database, references[trial['task_id']]),
                                                  ordered=config['row_order'][trial['task_id']])
            result['service_used'] = any(c['status'] == 'ok' for c in service_calls)
            result['success'] = bool(result['answer_correct'] and execution_ok and result['service_used'])
            result['status'] = 'completed'
        except Exception as exc:
            result.update(status='error', error_type=type(exc).__name__, error=str(exc))
        if runner is not None:
            native.graded_success = result['success']
            result['summary'] = runner.summary()
        result.update(model_requests=recorder.calls - before, service_calls=service_calls,
                      latency_seconds=time.monotonic() - start)
        results.append(journal.redact(result))
        atomic_json(directory / 'results.json', results)
        journal.append({'type': 'trial_finished', **result})
        report = {'kind': prepared['kind'], 'actual_task_trials': len(results),
                  'planned_task_trials': len(prepared['trials']), 'actual_user_turns_per_trial': 1,
                  'model_requests': recorder.calls, 'token_price_estimate_usd': recorder.committed_cost,
                  'cost_complete': not recorder.incomplete_cost,
                  'retained_prior_trials_without_api': len(retained),
                  'covered_trials_including_prior': len(retained) + len(results),
                  'variants': {name: {'successful': sum(r['success'] for r in results if r['variant'] == name),
                                      'executed': sum(r['variant'] == name for r in results)} for name in config['variants']}}
        atomic_json(directory / 'summary.json', report)
        print(json.dumps({k: result[k] for k in ('id', 'status', 'success', 'model_requests')}), flush=True)
        if result.get('error_type') == 'BudgetExceeded' or recorder.incomplete_cost:
            break
    if not results:
        report = {'kind': prepared['kind'], 'actual_task_trials': 0,
                  'planned_task_trials': len(prepared['trials']), 'model_requests': 0,
                  'token_price_estimate_usd': 0.0, 'cost_complete': True,
                  'retained_prior_trials_without_api': len(retained),
                  'covered_trials_including_prior': len(retained), 'variants': {}}
        atomic_json(directory / 'results.json', [])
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
    else:
        run(args.source, args.out, config)


if __name__ == '__main__':
    main()
