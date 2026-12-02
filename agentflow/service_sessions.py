"""Sequential public service requests with measured, persistent agent history.

These are explicit concatenations of original single-question benchmark tasks,
not author-provided dialogues. Every reported turn is an actual model interaction.
"""
import argparse
import copy
import json
from pathlib import Path
import time

from .core import OpenAICompatClient
from .paper_evaluation import SYSTEM
from .paper_experiments import PaperRunner, VARIANTS
from .recording import Journal, RecordingClient, atomic_json
from .service_baselines.ufold import UFoldRunner
from .service_comparison import TrialClient, prepare as prepare_tasks
from .service_runtime import PublicServiceTools
from .service_protocol import question_with_output_contract
from .service_workloads import load_human_resources, grade_table, reference_table


class ReplayThenLive:
    """Restore exact prior state without paying to regenerate earlier replies."""
    def __init__(self, live, records):
        self.live, self.records, self.index = live, records, 0

    def chat(self, **request):
        if self.index == len(self.records):
            return self.live.chat(**request)
        old = self.records[self.index]
        if request != old['request']:
            raise ValueError('Resume request differs from original; refusing paid continuation')
        self.index += 1
        if isinstance(self.live, TrialClient):
            self.live.limit -= 1  # Historical responses consume this turn's allowance too.
        return copy.deepcopy(old['response'])


def prepare(source, config):
    if set(config['variants']) - (set(VARIANTS) | {'u_fold'}):
        raise ValueError('Persistent-history study supports native agents and U-Fold only')
    sessions = config['sessions']
    if not sessions or any(not ids or len(ids) != len(set(ids)) for ids in sessions):
        raise ValueError('Explicit nonempty sessions of distinct public questions required')
    stop_after = config.get('stop_after_turn')
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError('stop_after_turn must be a positive integer')
    ids = list(dict.fromkeys(task_id for session in sessions for task_id in session))
    # Session continuation may select only unfinished variants. Stateless main
    # comparison resume rules are intentionally stricter and do not apply here.
    task_settings = {k: v for k, v in config.items() if k != 'resume_from'}
    prepared = prepare_tasks(source, {**task_settings, 'task_ids': ids})
    prepared['config'] = config
    prepared.update(kind='sequential_public_service_requests_v1',
                    construction='Original questions and evidence concatenated in frozen order; not original benchmark dialogues.',
                    sessions=sessions, planned_user_turns=sum(map(len, sessions)) * len(config['variants']))
    if stop_after is not None:
        prepared['scheduled_user_turns'] = sum(min(len(ids), stop_after) for ids in sessions) * len(config['variants'])
    prepared.pop('trials')
    prepared.pop('planned_task_trials')
    prepared.pop('actual_user_turns_per_trial')
    if config.get('resume_from'):
        previous = json.loads((Path(config['resume_from']) / 'manifest.json').read_text())['config']
        for field in ('provider', 'model', 'max_output_tokens', 'input_token_ceiling',
                      'max_requests_per_task', 'max_context_tokens', 'max_result_chars',
                      'pricing'):
            if previous[field] != config[field]:
                raise ValueError(f'Resume changes frozen field {field}')
        for task, columns in previous.get('output_columns', {}).items():
            if config.get('output_columns', {}).get(task) != columns:
                raise ValueError('Resume changes an original output-column contract')
        if config.get('extend_sessions', False):
            if len(previous['sessions']) != len(config['sessions']) or any(
                    old != new[:len(old)] for old, new in zip(previous['sessions'], config['sessions'])):
                raise ValueError('Extension must preserve the complete original task prefix')
            if any(config['row_order'].get(task) != rule for task, rule in previous['row_order'].items()):
                raise ValueError('Extension changes an original row-order rule')
        elif previous['sessions'] != config['sessions'] or previous['row_order'] != config['row_order']:
            raise ValueError('Resume changes frozen session tasks or order rules')
        prepared['resume_policy'] = 'Replay exact recorded requests/responses locally; pay only for missing responses; retain original failed attempts.'
    return prepared


def run(source, directory, config, *, backend=None):
    directory = Path(directory)
    prepared = prepare(source, config)
    if (directory / 'events.jsonl').exists():
        raise ValueError('Existing measured run; use a new output directory')
    atomic_json(directory / 'manifest.json', prepared)
    if backend is None:
        backend = OpenAICompatClient(provider=config['provider'], base_url=config['base_url'],
                                     api_key_env=config['api_key_env'], timeout=config['timeout_seconds'])
    journal = Journal(directory, [getattr(backend, 'api_key', '')])
    recorder = RecordingClient(backend, journal, config)
    cases, references, database = load_human_resources(source)
    by_id = {row['id']: row for row in cases}
    public = prepared['public_inputs']
    replay_by_session, finished_turns = {}, set()
    if config.get('resume_from'):
        previous_dir = Path(config['resume_from'])
        chain, seen = [], set()
        while previous_dir:
            resolved = str(previous_dir.resolve())
            if resolved in seen:
                raise ValueError('Cyclic resume chain')
            seen.add(resolved)
            chain.insert(0, previous_dir)
            old_config = json.loads((previous_dir / 'manifest.json').read_text())['config']
            previous_dir = Path(old_config['resume_from']) if old_config.get('resume_from') else None
        events = []
        for previous_dir in chain:
            # IDs are local to each ledger; qualify them before joining chains.
            for line in (previous_dir / 'events.jsonl').read_text().splitlines():
                event = json.loads(line)
                if 'request_id' in event:
                    event['request_id'] = str(previous_dir) + ':' + event['request_id']
                events.append(event)
            finished_turns.update(r['id'] for r in json.loads((previous_dir / 'results.json').read_text())
                                  if r['status'] == 'completed')
        starts = {e['request_id']: e for e in events if e.get('type') == 'request_started'}
        for event in events:
            if event.get('type') == 'request_finished':
                session_id = event['session_id'].rsplit('__turn-', 1)[0]
                replay_by_session.setdefault(session_id, []).append(
                    {'request': starts[event['request_id']]['request'], 'response': event['response']})
    system = SYSTEM + '\nPublic service catalog and sample rows:\n' + json.dumps(
        {'catalog': public['catalog'], 'samples': public['samples']}, ensure_ascii=False)
    results, stopped, replayed_turns = [], False, 0
    for index, ids in enumerate(config['sessions']):
        variants = config['variants']
        offset = index % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            tools = PublicServiceTools(source)
            # The wrapper's counter is reset for each user turn; the agent,
            # context, repair state and tools persist across the whole session.
            client = TrialClient(recorder, config['max_requests_per_task'])
            session_id = f'session-{index:03d}__{variant}'
            transport = ReplayThenLive(client, replay_by_session.get(session_id, []))
            emit = lambda event: journal.append({'trial': recorder.session_id, 'event': event})
            common = dict(provider=config['provider'], max_output_tokens=config['max_output_tokens'],
                          max_context_tokens=config['max_context_tokens'], max_result_chars=config['max_result_chars'],
                          input_token_limit=config['input_token_ceiling'], pricing=config['pricing'], emit=emit)
            if variant == 'u_fold':
                runner = UFoldRunner(transport, tools, system, config['model'],
                                     folding_max_tokens=config['max_output_tokens'], **common)
            else:
                runner = PaperRunner(transport, tools, system, config['model'], variant=variant, **common)
            for turn, task_id in enumerate(ids, 1):
                if config.get('stop_after_turn') is not None and turn > config['stop_after_turn']:
                    break
                trial_id = f'session-{index:03d}__{variant}__turn-{turn:03d}'
                recorder.session_id = trial_id
                client.before = recorder.calls
                client.limit = config['max_requests_per_task']
                before, start = recorder.calls, time.monotonic()
                task = by_id[task_id]
                result = {'id': trial_id, 'session': index, 'variant': variant, 'turn': turn,
                          'task_id': task_id, 'success': False}
                try:
                    answer = runner.run_turn(json.dumps({'question': question_with_output_contract(task, config), 'evidence': task['evidence']},
                                                        ensure_ascii=False), turn, config['max_requests_per_task'] - 1)
                    result['answer'] = answer
                    result['answer_correct'] = grade_table(json.loads(answer), reference_table(database, references[task_id]),
                                                          ordered=config['row_order'][task_id])
                    result['service_used_in_session'] = any(c['status'] == 'ok' for c in tools.session.calls)
                    result['success'] = result['answer_correct'] and result['service_used_in_session']
                    result['status'] = 'completed'
                except Exception as exc:
                    result.update(status='error', error_type=type(exc).__name__, error=str(exc))
                tools.graded_success = result['success']
                result.update(model_requests=recorder.calls - before, latency_seconds=time.monotonic() - start,
                              cumulative_summary=runner.summary(), cumulative_service_calls=list(tools.session.calls))
                if trial_id in finished_turns:
                    if result['status'] != 'completed' or recorder.calls != before:
                        raise ValueError('Historical turn replay did not restore exact state')
                    replayed_turns += 1
                    journal.append({'type': 'replayed_prior_turn', 'id': trial_id, 'new_api_calls': 0})
                    continue
                results.append(journal.redact(result))
                atomic_json(directory / 'results.json', results)
                journal.append({'type': 'turn_finished', **result})
                report = {'kind': prepared['kind'], 'actual_user_turns': len(results),
                          'planned_user_turns': prepared['planned_user_turns'], 'model_requests': recorder.calls,
                          'token_price_estimate_usd': recorder.committed_cost,
                          'cost_complete': not recorder.incomplete_cost,
                          'replayed_prior_turns_without_api': replayed_turns,
                          'variants': {v: {'successful': sum(r['success'] for r in results if r['variant'] == v),
                                           'executed': sum(r['variant'] == v for r in results)} for v in variants}}
                atomic_json(directory / 'summary.json', report)
                print(json.dumps({k: result[k] for k in ('id', 'task_id', 'status', 'success', 'model_requests')}), flush=True)
                if result.get('error_type') == 'BudgetExceeded' or recorder.incomplete_cost:
                    stopped = True
                    break
                if result['status'] == 'error':
                    # Preserve the failed session as such; do not manufacture a
                    # clean context and label subsequent calls as continuation.
                    break
            if stopped:
                break
        if stopped:
            break
    # A staged resume can restore its entire scheduled prefix without a new
    # request. Publish an empty new-results ledger and a valid final summary.
    report = {'kind': prepared['kind'], 'actual_user_turns': len(results),
              'planned_user_turns': prepared['planned_user_turns'], 'model_requests': recorder.calls,
              'token_price_estimate_usd': recorder.committed_cost,
              'cost_complete': not recorder.incomplete_cost,
              'replayed_prior_turns_without_api': replayed_turns,
              'variants': {v: {'successful': sum(r['success'] for r in results if r['variant'] == v),
                               'executed': sum(r['variant'] == v for r in results)} for v in config['variants']}}
    if 'scheduled_user_turns' in prepared:
        report['scheduled_user_turns'] = prepared['scheduled_user_turns']
    atomic_json(directory / 'results.json', results)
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
