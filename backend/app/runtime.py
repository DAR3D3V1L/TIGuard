"""Shared local audit and policy configuration for the API and agents."""
from .audit import AuditLog
from .config import get_settings
from .interceptor import Detector, Interceptor
from .policy import Policy


def journal() -> AuditLog:
    s = get_settings()
    return AuditLog(s.audit_path, s.audit_days, s.audit_retain_all)


def make_guard(detector: Detector) -> Interceptor:
    s = get_settings()
    policy = Policy(s.policy_mode, s.policy_review, s.policy_block, s.policy_fail_open)
    return Interceptor(detector, policy, journal(), s.max_input_length, s.explain_spans)
