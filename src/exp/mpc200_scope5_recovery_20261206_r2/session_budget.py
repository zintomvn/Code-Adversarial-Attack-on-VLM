"""Operational session winddown is distinct from completing an attack or spending its cap."""
import json
import time
from pathlib import Path


class OperationalWinddown(RuntimeError):pass


def session_budget(start_unix):
    if start_unix<=0:raise ValueError('Actual provider session start is required')
    return dict(session_start_unix=start_unix,compute_deadline_unix=start_unix+10.5*3600,
                handoff_deadline_unix=start_unix+11*3600,provider_limit_unix=start_unix+12*3600,
                cg1_flush_margin_seconds=120)


def effective_timeout(budget,requested_timeout,now):
    remaining=budget['compute_deadline_unix']-now
    if remaining<=0:raise OperationalWinddown('OPERATIONAL_WINDDOWN: compute deadline reached')
    if requested_timeout is not None and remaining<requested_timeout+budget['cg1_flush_margin_seconds']:
        raise OperationalWinddown('OPERATIONAL_WINDDOWN: insufficient complete construction cap plus flush margin')
    return (remaining,True) if requested_timeout is None else (requested_timeout,False)


def current_timeout(root,requested_timeout,now=None):
    budget=json.loads((Path(root)/'SESSION_BUDGET.json').read_text())
    return effective_timeout(budget,requested_timeout,time.time() if now is None else now)
