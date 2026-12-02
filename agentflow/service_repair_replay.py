"""Controlled local repair replay on tool calls from measured model responses.

These are synthetic protocol corruptions of real recorded calls, not natural
model-error rates, new model runs, or end-to-end task success measurements.
"""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path

from .core import ToolRepair, call_signature
from .recording import atomic_json


def replay(directories):
    observations = []
    for directory in directories:
        for line in (Path(directory) / 'events.jsonl').read_text().splitlines():
            event = json.loads(line)
            if event.get('type') != 'request_finished':
                continue
            message = event['response']['choices'][0]['message']
            for index, call in enumerate(message.get('tool_calls') or []):
                try:
                    args = json.loads(call['function']['arguments'])
                except (TypeError, ValueError, KeyError):
                    continue
                if not isinstance(args, dict):
                    continue
                original = copy.deepcopy(call)
                source = {'directory': str(directory), 'request_id': event['request_id'], 'call_index': index}
                for corruption in ('clean', 'text_leakage', 'missing_final_brace', 'three_duplicate_calls'):
                    calls, text = [copy.deepcopy(original)], ''
                    if corruption == 'text_leakage':
                        text, calls = json.dumps(original), []
                    elif corruption == 'missing_final_brace':
                        original_args = calls[0]['function']['arguments'].rstrip()
                        if not original_args.endswith('}'):
                            continue
                        calls[0]['function']['arguments'] = original_args[:-1]
                    elif corruption == 'three_duplicate_calls':
                        calls = [copy.deepcopy(original) for _ in range(3)]
                    for enabled in (False, True):
                        candidate = copy.deepcopy(calls)
                        stats = None
                        if enabled:
                            repair = ToolRepair({original['function']['name']})
                            candidate, repairs, _ = repair.process(candidate, text, None)
                            stats = asdict(repairs)
                        count_limit = 2 if corruption == 'three_duplicate_calls' else 1
                        restored = bool(candidate) and len(candidate) <= count_limit
                        restored = restored and all(call_signature(c) == call_signature(original) for c in candidate)
                        observations.append({'source': source, 'corruption': corruption, 'L2_enabled': enabled,
                                             'criterion_met': restored, 'returned_calls': len(candidate), 'repair_stats': stats})
    summary = []
    for corruption in ('clean', 'text_leakage', 'missing_final_brace', 'three_duplicate_calls'):
        for enabled in (False, True):
            rows = [r for r in observations if r['corruption'] == corruption and r['L2_enabled'] == enabled]
            summary.append({'corruption': corruption, 'L2_enabled': enabled, 'cases': len(rows),
                            'criterion_met': sum(r['criterion_met'] for r in rows)})
    return {'kind': 'controlled_offline_protocol_replay', 'new_api_calls': 0,
            'scope': 'Local call recovery and repetition suppression; not end-to-end task success or natural model-error frequency.',
            'criteria': {'clean': 'One unchanged semantic call.', 'text_leakage': 'Recover one identical call from text.',
                         'missing_final_brace': 'Restore identical JSON arguments.',
                         'three_duplicate_calls': 'Keep one or two identical calls under the unchanged author-method threshold of three.'},
            'summary': summary, 'observations': observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.run)
    atomic_json(args.out, result)
    print(json.dumps({'kind': result['kind'], 'new_api_calls': 0, 'summary': result['summary']}, indent=2))


if __name__ == '__main__':
    main()
