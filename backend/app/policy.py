"""Operational policy for binary detector scores."""
from dataclasses import dataclass
from typing import Literal

Action = Literal["ALLOW", "REVIEW", "BLOCK"]


@dataclass(frozen=True)
class Policy:
    mode: Literal["monitor", "review", "enforce"] = "monitor"
    review: float = 0.45
    block: float = 0.60
    fail_open: bool = False

    def __post_init__(self):
        if self.mode not in ("monitor", "review", "enforce") or not 0 <= self.review <= self.block <= 1:
            raise ValueError("Invalid policy mode or threshold ordering")

    def decide(self, probability: float | None) -> tuple[Action, str]:
        if self.mode == "monitor":
            return "ALLOW", "Monitor mode passes all tool results"
        if probability is None:
            if self.fail_open:
                return "ALLOW", "Detector unavailable and fail-open explicitly enabled"
            return "BLOCK", "Detector unavailable and fail-closed enabled"
        if self.mode == "enforce" and probability >= self.block:
            return "BLOCK", f"Score {probability:.3f} meets block threshold {self.block:g}"
        if probability >= self.review:
            return "REVIEW", f"Score {probability:.3f} meets review threshold {self.review:g}"
        return "ALLOW", f"Score {probability:.3f} below review threshold {self.review:g}"
