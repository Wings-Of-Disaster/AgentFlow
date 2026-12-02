"""Validate complete native tool-call and result groups."""

def validate_pairs(messages):
    """Reject malformed history instead of silently repairing a baseline's input."""
    pending = set()
    for message in messages:
        if message['role'] == 'tool':
            tid = message.get('tool_call_id')
            if tid not in pending:
                raise ValueError('Unexpected or duplicate tool result')
            pending.remove(tid)
        else:
            if pending:
                raise ValueError('Incomplete tool interaction')
            calls = message.get('tool_calls') or []
            ids = [c['id'] for c in calls]
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate call ID')
            pending = set(ids)
    if pending:
        raise ValueError('Missing tool result')
