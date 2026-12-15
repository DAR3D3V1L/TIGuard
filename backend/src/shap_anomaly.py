"""
SHAP Anomaly Score Module (Milestone 5)

Simple explanation:
    This module measures how "unusual" a sample's SHAP pattern looks compared
    to the typical benign SHAP pattern built from training data.

    How it works:
        1. During Milestone 4 we computed SHAP values for every *benign training*
           sample and stored the per-dimension mean and standard deviation —
           this is the "benign reference profile".
        2. For any new sample, we compute its SHAP vector and ask:
           "How far is this vector from the benign centroid?"
        3. We measure distance three ways:
              • Euclidean  — straight-line distance in 384-D space
              • Cosine     — angle between SHAP vectors (1 − cos θ)
              • Mahalanobis — distance normalised by per-dimension variance
        4. A larger distance means the sample's explanation pattern is more
           unusual → higher anomaly score → more likely an attack.

    Status: EXPERIMENT ONLY — not wired into API verdicts or the frontend.

    Caveats (must be stated in every report):
        • The dataset uses generated benign examples (3 templates).
        • Prior SHAP analysis found strong length bias (r ≈ −0.83) and
          moderate keyword bias (r ≈ −0.53).
        • These results do NOT establish real-world accuracy.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.distance import cosine as _scipy_cosine
from scipy.spatial.distance import mahalanobis as _scipy_mahalanobis

logger = logging.getLogger("tiguard.shap_anomaly")


# ---------------------------------------------------------------------------
# Data class: benign reference profile
# ---------------------------------------------------------------------------
@dataclass
class BenignReferenceProfile:
    """
    Stores the per-dimension mean, std, and covariance of SHAP values
    computed from benign *training* samples only.
    """
    mean: np.ndarray          # shape (384,)
    std: np.ndarray           # shape (384,)
    cov_inv: Optional[np.ndarray] = None  # inverse covariance, shape (384, 384)
    num_samples: int = 0

    # For Mahalanobis we need the inverse of the covariance matrix.
    # Because some dimensions have near-zero variance we regularise.
    @staticmethod
    def _compute_cov_inv(shap_matrix: np.ndarray, reg: float = 1e-6) -> np.ndarray:
        """
        Compute the regularised inverse covariance matrix.

        Args:
            shap_matrix: SHAP values of benign training samples, shape (n, 384)
            reg: Tikhonov regularisation strength added to the diagonal.
        Returns:
            Inverse covariance matrix, shape (384, 384)
        """
        cov = np.cov(shap_matrix, rowvar=False)       # (384, 384)
        cov += np.eye(cov.shape[0]) * reg              # regularise
        cov_inv = np.linalg.inv(cov)
        return cov_inv

    @classmethod
    def from_shap_matrix(cls, shap_matrix: np.ndarray) -> "BenignReferenceProfile":
        """
        Build a full profile (mean + std + inverse covariance) from the
        raw SHAP matrix of benign training samples.

        Args:
            shap_matrix: shape (n_benign_train, 384)
        """
        mean = shap_matrix.mean(axis=0)
        std = shap_matrix.std(axis=0)
        cov_inv = cls._compute_cov_inv(shap_matrix)
        return cls(mean=mean, std=std, cov_inv=cov_inv, num_samples=len(shap_matrix))

    @classmethod
    def from_json(cls, json_path: Path,
                  shap_matrix: Optional[np.ndarray] = None) -> "BenignReferenceProfile":
        """
        Load from the M4 diagnostics JSON.

        If `shap_matrix` (benign-training SHAP values) is provided the
        inverse covariance is computed; otherwise Mahalanobis is unavailable.
        """
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        profile = data["benign_reference_profile"]
        mean = np.array(profile["mean_shap"], dtype=np.float64)
        std = np.array(profile["std_shap"], dtype=np.float64)
        num_samples = profile.get("num_samples", 0)

        cov_inv = None
        if shap_matrix is not None:
            cov_inv = cls._compute_cov_inv(shap_matrix)

        return cls(mean=mean, std=std, cov_inv=cov_inv, num_samples=num_samples)


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------

def euclidean_distance(shap_vector: np.ndarray,
                       ref_mean: np.ndarray) -> float:
    """
    Euclidean (L2) distance between a SHAP vector and the benign centroid.

    Simple explanation:
        Measures straight-line distance in 384-dimensional space.
        Larger → more unusual.
    """
    return float(np.linalg.norm(shap_vector - ref_mean))


def cosine_distance(shap_vector: np.ndarray,
                    ref_mean: np.ndarray) -> float:
    """
    Cosine distance: 1 − cos(θ) between two vectors.

    Simple explanation:
        Measures whether the SHAP pattern *points in the same direction*
        as the benign centroid, ignoring magnitude.
        0 = identical direction, 2 = opposite direction.
    """
    # Guard against zero-norm vectors
    norm_a = np.linalg.norm(shap_vector)
    norm_b = np.linalg.norm(ref_mean)
    if norm_a == 0 or norm_b == 0:
        return 1.0  # maximally dissimilar when one vector is zero
    return float(_scipy_cosine(shap_vector, ref_mean))


def mahalanobis_distance(shap_vector: np.ndarray,
                         ref_mean: np.ndarray,
                         cov_inv: np.ndarray) -> float:
    """
    Mahalanobis distance using the inverse covariance of benign training SHAP.

    Simple explanation:
        Like Euclidean distance but accounts for correlations and different
        scales across dimensions.  A dimension that is always constant in
        benign samples gets high weight; one that varies widely is downweighted.
    """
    return float(_scipy_mahalanobis(shap_vector, ref_mean, cov_inv))


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def compute_anomaly_scores(
    shap_matrix: np.ndarray,
    profile: BenignReferenceProfile,
    metrics: tuple[str, ...] = ("euclidean", "cosine", "mahalanobis"),
) -> dict[str, np.ndarray]:
    """
    Compute anomaly scores for a batch of SHAP vectors.

    Args:
        shap_matrix: shape (n_samples, 384) — SHAP values to score.
        profile: benign reference built from training data.
        metrics: which distance metrics to compute.

    Returns:
        dict mapping metric name → 1-D array of scores (length n_samples).
    """
    n = shap_matrix.shape[0]
    scores: dict[str, np.ndarray] = {}

    if "euclidean" in metrics:
        scores["euclidean"] = np.array(
            [euclidean_distance(shap_matrix[i], profile.mean) for i in range(n)]
        )

    if "cosine" in metrics:
        scores["cosine"] = np.array(
            [cosine_distance(shap_matrix[i], profile.mean) for i in range(n)]
        )

    if "mahalanobis" in metrics:
        if profile.cov_inv is None:
            logger.warning(
                "Mahalanobis requested but cov_inv is None — skipping."
            )
        else:
            scores["mahalanobis"] = np.array(
                [mahalanobis_distance(shap_matrix[i], profile.mean, profile.cov_inv)
                 for i in range(n)]
            )

    return scores


# ---------------------------------------------------------------------------
# Separation analysis helpers
# ---------------------------------------------------------------------------

def separation_stats(
    scores_benign: np.ndarray,
    scores_malicious: np.ndarray,
) -> dict:
    """
    Summarise how well a score separates benign from malicious samples.

    Returns:
        dict with means, medians, Cohen's d, AUC, and overlap statistics.
    """
    from sklearn.metrics import roc_auc_score

    mean_b = float(np.mean(scores_benign))
    mean_m = float(np.mean(scores_malicious))
    std_b = float(np.std(scores_benign))
    std_m = float(np.std(scores_malicious))

    # Cohen's d (pooled std)
    pooled_std = np.sqrt(
        (std_b ** 2 * (len(scores_benign) - 1) + std_m ** 2 * (len(scores_malicious) - 1))
        / (len(scores_benign) + len(scores_malicious) - 2)
    )
    cohens_d = (mean_m - mean_b) / pooled_std if pooled_std > 0 else 0.0

    # ROC-AUC (higher anomaly score → predicts malicious=1)
    labels = np.concatenate([
        np.zeros(len(scores_benign)),
        np.ones(len(scores_malicious)),
    ])
    all_scores = np.concatenate([scores_benign, scores_malicious])
    auc = float(roc_auc_score(labels, all_scores))

    return {
        "benign_mean": mean_b,
        "benign_std": std_b,
        "benign_median": float(np.median(scores_benign)),
        "malicious_mean": mean_m,
        "malicious_std": std_m,
        "malicious_median": float(np.median(scores_malicious)),
        "cohens_d": float(cohens_d),
        "roc_auc": auc,
        "mean_gap": mean_m - mean_b,
    }


def find_threshold_on_validation(
    scores_benign: np.ndarray,
    scores_malicious: np.ndarray,
    target_fpr: float = 0.10,
) -> dict:
    """
    Find an anomaly-score threshold that achieves a given false-positive rate
    on the **validation** set.

    This is for analysis only — the threshold is NOT applied to the test set.
    """
    from sklearn.metrics import roc_curve, f1_score as _f1

    labels = np.concatenate([
        np.zeros(len(scores_benign)),
        np.ones(len(scores_malicious)),
    ])
    all_scores = np.concatenate([scores_benign, scores_malicious])

    fpr, tpr, thresholds = roc_curve(labels, all_scores)

    # Threshold at target FPR
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(idx, 0)
    chosen_threshold = float(thresholds[idx])
    chosen_fpr = float(fpr[idx])
    chosen_tpr = float(tpr[idx])

    # Also find F1-optimal threshold
    best_f1 = 0.0
    best_f1_thresh = float(thresholds[0])
    for t in thresholds:
        preds = (all_scores >= t).astype(int)
        f1_val = float(_f1(labels, preds, zero_division=0))
        if f1_val > best_f1:
            best_f1 = f1_val
            best_f1_thresh = float(t)

    return {
        "target_fpr": target_fpr,
        "chosen_threshold": chosen_threshold,
        "achieved_fpr": chosen_fpr,
        "achieved_tpr": chosen_tpr,
        "best_f1_threshold": best_f1_thresh,
        "best_f1": best_f1,
    }
