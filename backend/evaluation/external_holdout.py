"""Frozen RF E1 evaluation of the publisher's complete held-out partition."""
import hashlib
import json
import numpy as np
import pandas as pd

from app.config import get_settings
from app.detector import TIGuardDetector
from evaluation.reliability import ROOT, summarize

REVISION = "8bd05f17c8acded3af332f7f285a599b454eeb76"
DATA_HASH = "210b1779a7fd830c49bb654c7134ae7b07ddc41edf073c255a9890875399b35b"
MODEL_HASH = "ee712f4b70bdf04f2510c91f734b45655f4c434157e8e07cea9e3fe1493a88e2"


def main():
    config = get_settings()
    path = ROOT / "data/tool_output_held_out.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("Held-out partition checksum mismatch")
    if hashlib.sha256(config.classifier_path.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError("RF E1 checksum mismatch")
    if config.classifier_threshold != .6 or config.embedding_model != "sentence-transformers/all-MiniLM-L6-v2":
        raise ValueError("Use frozen baseline configuration")
    frame = pd.read_parquet(path)
    if len(frame) != 120 or not frame.id.is_unique or frame.is_injection.dtype != bool:
        raise ValueError("Unexpected benchmark schema")
    detector = TIGuardDetector()
    # Only the untrusted tool text enters inference. Labels and metadata are for scoring.
    p = np.array([detector.detect(text, "external")["confidence"] for text in frame.text])
    y = frame.is_injection.astype(int).to_numpy()
    report = dict(dataset="SamJoshua/tool-output-injection-bench", revision=REVISION,
                  partition_sha256=DATA_HASH, model_sha256=MODEL_HASH, overall=summarize(y,p,.6))
    for key in ("channel", "category"):
        report[key] = {str(k): summarize(y[idx], p[idx], .6)
                       for k,idx in frame.reset_index(drop=True).groupby(key).groups.items()}
    report["scores"] = [{"id":str(i), "label":int(label), "probability":float(score)}
                        for i,label,score in zip(frame.id, y, p)]
    output = ROOT / "results/external_holdout.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(report["overall"])


if __name__ == "__main__":
    main()
