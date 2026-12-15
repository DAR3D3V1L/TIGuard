"""Bounded leave-one-span-out analysis, returning offsets without storing text."""
import re


def explain(text: str, source: str, score: float, detector) -> dict | None:
    best = None
    for i, match in enumerate(re.finditer(r"[^.!?\n]+[.!?]*", text)):
        if i >= 8:
            break
        remainder = text[:match.start()] + " " + text[match.end():]
        if not remainder.strip():
            continue
        changed = float(detector.detect(remainder, source)["confidence"])
        delta = score - changed
        if delta > 0 and (best is None or delta > best["score_drop"]):
            best = dict(start=match.start(), end=match.end(), score_without=changed,
                        score_drop=delta)
    return best
