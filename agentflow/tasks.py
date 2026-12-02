"""Versioned, feasible multi-turn service-composition tasks."""
from __future__ import annotations

from dataclasses import asdict

from .workflows import Requirements

VERSION = 'checkout-v3'
SYSTEM_PROMPT = '''You design executable checkout workflows using the supplied service tools.
The artifact is checkout_flow.json with {"workflow":{"name":...,"steps":[service names],
"constraints":{...},"compensation":[...]}}. Use catalog names exactly.
Authenticate before restricted operations; reserve inventory and charge payment before
shipping; notify only after shipping. Each of the five services appears once.
Use compose_workflow to save revisions; validate_workflow checks the saved artifact.
Honor every active user constraint. On shipping failure, compensate in this order:
refund_payment, release_inventory. No external services are executed by these tools.
After processing each user request, give a concise answer. Do not claim validation
without using validate_workflow. Tool errors contain diagnostics you may correct.'''

TASKS = ('checkout', 'order_revision', 'constraints', 'compensation', 'late_revision')


def requirements(task: str, turn: int) -> Requirements:
    if task not in TASKS:
        raise ValueError(f'Unknown task: {task}')
    r = Requirements()
    if task == 'order_revision' and turn >= 12:
        r.inventory_before_payment = True
    elif task == 'constraints' and turn >= 9:
        r.max_cost, r.min_sla, r.region, r.retry_attempts = 0.20, 99.4, 'eu', 3
        r.retry_backoff = 'exponential'
    elif task == 'compensation' and turn >= 18:
        r.failure_at = 'shipping'
    elif task == 'late_revision' and turn >= 24:
        r.region = 'eu'
    return r


def turns(task: str) -> list[str]:
    messages = [
        'Discover all five catalog services for checkout.',
        'Inspect the payment endpoint and its cost.',
        'Inspect the inventory endpoint and its SLA.',
        'Inspect shipping and supported regions.',
        'Inspect authentication and notifications.',
        'Compose and save checkout_flow.json using all five services in a valid dependency order.',
        'Validate checkout_flow.json; correct the artifact if needed.',
        'Explain the saved execution order briefly.',
        'Check total catalog cost and the minimum per-service SLA.',
        'Inspect payment again; keep earlier requirements.',
        'Validate the saved workflow and correct any diagnostics.',
        'Confirm reservation and payment both precede shipping.',
        'Inspect notification and its position in the workflow.',
        'Confirm the artifact remains saved under checkout_flow.json.',
        'Validate all currently active requirements.',
        'Inspect available shipping regions.',
        'Explain how the saved plan handles a payment before shipping.',
        'Review the workflow recovery policy.',
        'Validate the artifact and correct any errors.',
        'Inspect the inventory service again.',
        'Confirm all five capabilities remain in the saved workflow.',
        'Validate dependencies in the saved artifact.',
        'Review every earlier user requirement.',
        'Apply the agreed region to the saved workflow.',
        'Validate the artifact against all active constraints.',
        'Inspect authentication and confirm it precedes restricted actions.',
        'Confirm inventory and payment precede shipping.',
        'Confirm notification follows successful shipping.',
        'Run final validation and correct the saved artifact if necessary.',
        'Save and validate the final checkout_flow.json; summarize the validation result.',
    ]
    if task == 'order_revision':
        messages[11] = 'Revise the workflow: inventory must now occur before payment. Save and validate.'
    elif task == 'constraints':
        messages[8] = ('Revise and save: max_cost=0.20, min_sla=99.4 (each service), region=eu, '
                       'retry attempts=3 with exponential backoff. Validate these constraints.')
    elif task == 'compensation':
        messages[17] = ('Now test shipping failure. Save compensation [refund_payment, release_inventory]. '
                        'The failure terminal state must have no paid balance, no reservation, and no shipment. Validate.')
        messages[27] = 'Confirm notification is skipped on the shipping-failure path.'
    elif task == 'late_revision':
        messages[0] += ' Our agreed deployment region is eu; remember this for the final revision.'
    return messages


def manifest(task: str) -> dict:
    return {'id': task, 'version': VERSION, 'turns': turns(task),
            'requirements_by_turn': [asdict(requirements(task, i)) for i in range(1, 31)]}
