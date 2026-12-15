"""Check a superset of RF E1 training/validation texts for normalized matches."""
import hashlib
import json
import unicodedata

import pandas as pd
from evaluation.reliability import ROOT


def fingerprint(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    holdout = pd.read_parquet(ROOT / "data/tool_output_held_out.parquet")
    keys = {fingerprint(s) for s in holdout.text}
    counts = {}
    def check(name, values):
        counts[name] = len(keys.intersection(fingerprint(v) for v in values))
    for split in ("train", "val"):
        rows = json.loads((ROOT / f"data/processed/{split}_clean.json").read_text(encoding="utf8"))
        check("injecagent_" + split, (r["tool_output_text"] for r in rows))
    for split in ("train", "validation"):
        rows = json.loads((ROOT / f"data/m9_prepared_corrected/llmail_m9_{split}.json").read_text(encoding="utf8"))
        check("llmail_" + split, (r["text"] for r in rows["samples"]))
    rows = json.loads((ROOT / "data/augmented/helpful_benign.json").read_text(encoding="utf8"))
    check("helpful_all", (r["tool_output_text"] for r in rows))
    for path in sorted((ROOT.parent / "Resources/NotInject").glob("*.parquet")):
        check(path.name, pd.read_parquet(path)["prompt"])
    report = dict(holdout_rows=len(holdout), unique_texts=len(keys), matching_unique_texts=counts)
    (ROOT / "results/holdout_overlap.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    main()
