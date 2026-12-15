"""Evaluate the frozen forest on its saved validation embeddings only."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "models/mixed_domain"


def summarize(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    both = len(np.unique(y)) == 2
    return dict(n=len(y), threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=metrics.accuracy_score(y, pred),
                precision=metrics.precision_score(y, pred, zero_division=0),
                recall=tp/(tp+fn) if tp+fn else None,
                f1=metrics.f1_score(y, pred, zero_division=0),
                roc_auc=metrics.roc_auc_score(y, p) if both else None,
                average_precision=metrics.average_precision_score(y, p) if both else None,
                pr_auc=metrics.auc(*metrics.precision_recall_curve(y, p)[1::-1]) if both else None,
                fpr=fp/(tn+fp) if tn+fp else None, fnr=fn/(tp+fn) if tp+fn else None)


def main():
    model = joblib.load(ROOT / "models/rf_e1_natural_mixed_domain.pkl")
    y = np.load(DATA / "y_val.npy")
    p = model.predict_proba(np.load(DATA / "X_val.npy", mmap_mode="r"))[:, 1]
    meta = pd.read_csv(DATA / "val_metadata.csv")
    bins = np.minimum((p * 10).astype(int), 9)
    report = dict(partition="validation", thresholds=[summarize(y,p,t) for t in (.4,.5,.6,.7,.8)],
                  brier=metrics.brier_score_loss(y,p), reliability=[], groups={})
    for i in np.unique(bins):
        mask = bins == i
        report["reliability"].append(dict(bin=int(i), n=int(mask.sum()),
                                          mean_score=p[mask].mean(), malicious_fraction=y[mask].mean()))
    for column in ("domain", "source"):
        report["groups"][column] = {name:summarize(y[idx],p[idx],.6)
                                    for name,idx in meta.groupby(column).groups.items()}
    path = ROOT / "results/validation_reliability.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(path, report["thresholds"][2])


if __name__ == "__main__":
    main()
