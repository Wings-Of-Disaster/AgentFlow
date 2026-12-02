"""Deterministic service-workflow requirements, validation and execution simulation."""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any

CATALOG = {
    'auth': {'endpoint': '/auth/login', 'sla': 99.9, 'cost': 0.02, 'regions': ['eu', 'us']},
    'payment': {'endpoint': '/pay/charge', 'sla': 99.5, 'cost': 0.08, 'regions': ['eu', 'us']},
    'inventory': {'endpoint': '/inventory/reserve', 'sla': 99.7, 'cost': 0.03, 'regions': ['eu', 'us']},
    'shipping': {'endpoint': '/ship/create', 'sla': 99.4, 'cost': 0.05, 'regions': ['eu', 'us']},
    'notify': {'endpoint': '/notify/send', 'sla': 99.8, 'cost': 0.01, 'regions': ['eu', 'us']},
}


@dataclass
class Requirements:
    max_cost: float | None = None
    min_sla: float | None = None
    region: str | None = None
    inventory_before_payment: bool = False
    failure_at: str | None = None
    retry_attempts: int | None = None
    retry_backoff: str | None = None


@dataclass
class Validation:
    ok: bool
    diagnostics: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    execution: list[str] = field(default_factory=list)
    service_cost: float | None = None


def finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_workflow(content: str, requirements: Requirements | None = None,
                      catalog: dict[str, Any] | None = None) -> Validation:
    requirements = requirements or Requirements()
    catalog = CATALOG if catalog is None else catalog
    errors: list[str] = []
    try:
        artifact = json.loads(content, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError):
        return Validation(False, ['artifact must be valid JSON'])
    if not isinstance(artifact, dict):
        return Validation(False, ['artifact must be an object'])
    workflow = artifact.get('workflow', artifact)
    if not isinstance(workflow, dict):
        return Validation(False, ['workflow must be an object'])
    if not isinstance(workflow.get('name'), str) or not workflow['name'].strip():
        errors.append('workflow.name must be a non-empty string')
    steps = workflow.get('steps')
    if not isinstance(steps, list) or not steps or any(not isinstance(s, str) for s in steps):
        return Validation(False, errors + ['workflow.steps must be a non-empty array of service names'])
    if len(steps) != len(set(steps)):
        errors.append('each service must appear once')
    unknown = set(steps) - set(catalog)
    if unknown:
        errors.append('unknown services: ' + ', '.join(sorted(unknown)))
    missing = set(CATALOG) - set(steps)
    if missing:
        errors.append('missing services: ' + ', '.join(sorted(missing)))
    constraints = workflow.get('constraints', {})
    if not isinstance(constraints, dict):
        return Validation(False, errors + ['workflow.constraints must be an object'])
    for key in ('max_cost', 'min_sla'):
        if key in constraints and (not finite_number(constraints[key]) or constraints[key] < 0):
            errors.append(f'{key} must be a finite non-negative number')
    if 'min_sla' in constraints and finite_number(constraints['min_sla']) and constraints['min_sla'] > 100:
        errors.append('min_sla must be at most 100')
    if 'region' in constraints and constraints['region'] not in ('eu', 'us'):
        errors.append('region must be eu or us')
    retry = constraints.get('retry', {})
    if not isinstance(retry, dict):
        errors.append('retry must be an object')
    elif retry and (type(retry.get('attempts')) is not int or retry['attempts'] < 1 or retry.get('backoff') not in ('fixed', 'exponential')):
        errors.append('retry requires positive integer attempts and fixed/exponential backoff')
    if errors:
        return Validation(False, errors)
    total = sum(catalog[s]['cost'] for s in steps)
    for key, required in [('max_cost', requirements.max_cost), ('min_sla', requirements.min_sla), ('region', requirements.region)]:
        if required is not None and constraints.get(key) != required:
            errors.append(f'{key} must match requested value {required}')
    if 'max_cost' in constraints and total > constraints['max_cost'] + 1e-9:
        errors.append('service cost exceeds max_cost')
    if 'min_sla' in constraints and any(catalog[s]['sla'] < constraints['min_sla'] for s in steps):
        errors.append('a service is below min_sla (minimum per-service SLA)')
    if 'region' in constraints and any(constraints['region'] not in catalog[s]['regions'] for s in steps):
        errors.append('a service does not support the requested region')
    if requirements.retry_attempts is not None and (not isinstance(retry, dict) or retry.get('attempts') != requirements.retry_attempts):
        errors.append('retry attempts do not match requested value')
    if requirements.retry_backoff is not None and (not isinstance(retry, dict) or retry.get('backoff') != requirements.retry_backoff):
        errors.append('retry backoff does not match requested value')
    if requirements.inventory_before_payment and steps.index('inventory') > steps.index('payment'):
        errors.append('inventory must precede payment')
    state = {'authenticated': False, 'reserved': False, 'paid': False, 'shipped': False, 'notified': False}
    executed: list[str] = []
    dependencies = {'auth': [], 'inventory': ['authenticated'], 'payment': ['authenticated'],
                    'shipping': ['authenticated', 'reserved', 'paid'], 'notify': ['shipped']}
    effects = dict(auth='authenticated', inventory='reserved', payment='paid', shipping='shipped', notify='notified')
    for step in steps:
        if any(not state[x] for x in dependencies[step]):
            errors.append(f'unsatisfied dependency before {step}')
            break
        if step == requirements.failure_at:
            executed.append(step + ':failed')
            compensation = workflow.get('compensation')
            if compensation != ['refund_payment', 'release_inventory']:
                errors.append('shipping failure requires compensation [refund_payment, release_inventory]')
                break
            if state['paid']:
                state['paid'] = False
                executed.append('refund_payment')
            if state['reserved']:
                state['reserved'] = False
                executed.append('release_inventory')
            break
        state[effects[step]] = True
        executed.append(step)
    if requirements.failure_at:
        terminal = not state['paid'] and not state['reserved'] and not state['shipped'] and requirements.failure_at + ':failed' in executed
    else:
        terminal = all(state.values())
    if not terminal:
        errors.append('requested terminal state not reached')
    return Validation(not errors, errors, state, executed, round(total, 8))


def valid_fixture(requirements: Requirements | None = None) -> dict[str, Any]:
    """Explicit fixture for offline wiring tests; never used by a live model client."""
    r = requirements or Requirements()
    workflow: dict[str, Any] = {'name': 'checkout_flow', 'steps': ['auth', 'inventory', 'payment', 'shipping', 'notify']}
    constraints = {key: getattr(r, key) for key in ('max_cost', 'min_sla', 'region') if getattr(r, key) is not None}
    if r.retry_attempts is not None:
        constraints['retry'] = {'attempts': r.retry_attempts, 'backoff': r.retry_backoff or 'exponential'}
    if constraints:
        workflow['constraints'] = constraints
    if r.failure_at:
        workflow['compensation'] = ['refund_payment', 'release_inventory']
    return copy.deepcopy(workflow)
