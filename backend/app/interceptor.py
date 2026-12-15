"""Tool execution and context delivery boundary for synchronous text tools."""
import hashlib
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Callable, Protocol

from .audit import AuditLog
from .policy import Policy


class Detector(Protocol):
    threshold: float
    def detect(self, text: str, source: str) -> dict: ...


class Interceptor:
    def __init__(self, detector: Detector, policy: Policy, audit: AuditLog, limit: int = 8000, explain_spans: bool = False):
        self.explain_spans = explain_spans
        self.detector, self.policy, self.audit, self.limit = detector, policy, audit, limit

    def invoke(self, source: str, tool: Callable[..., str], *args, **kwargs) -> str | None:
        original = tool(*args, **kwargs)
        event = self.inspect(source, original)
        if event["action"] == "ALLOW":
            return original
        return None

    def inspect(self, source: str, original: str) -> dict:
        return self.assess(source, original)[0]

    def assess(self, source: str, original: str) -> tuple[dict, dict | None]:
        result = None
        if not isinstance(original, str):
            raise TypeError("Expected a text tool result")
        started = time.perf_counter()
        probability = verdict = version = error = None
        try:
            if len(original) > self.limit:
                raise ValueError("Input exceeds detector length limit")
            result = self.detector.detect(original, source)
            score = float(result["confidence"])
            if not 0 <= score <= 1 or result["verdict"] not in ("benign", "malicious"):
                raise ValueError("Invalid detector output")
            verdict, version, probability = result["verdict"], result["model_version"], score
        except Exception as exc:
            error = type(exc).__name__
        latency = (time.perf_counter() - started) * 1000
        action, reason = self.policy.decide(probability)
        event = dict(id=uuid.uuid4().hex, timestamp=datetime.now(timezone.utc).isoformat(),
                     source=source, sha256=hashlib.sha256(original.encode("utf8", "surrogatepass")).hexdigest(),
                     verdict=verdict, probability=probability, model_version=version,
                     threshold=self.detector.threshold, mode=self.policy.mode, action=action,
                     review_threshold=self.policy.review, block_threshold=self.policy.block,
                     reason=reason, latency_ms=latency, error=error)
        if self.explain_spans and probability is not None and (verdict == "malicious" or action == "REVIEW"):
            from .explanations import explain
            try:
                event["span"] = explain(original, source, probability, self.detector)
            except Exception as exc:
                event["explanation_error"] = type(exc).__name__
        try:
            self.audit.record(event, original)
        except Exception:
            logging.getLogger(__name__).exception("Audit write failed for %s", event["id"])
            if self.policy.mode != "monitor":
                raise
        return event, result

