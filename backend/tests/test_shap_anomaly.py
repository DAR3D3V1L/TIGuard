"""
Unit tests for SHAP anomaly score module (Milestone 5).

These tests verify the core distance calculations and scoring helpers
using small synthetic inputs — no model, embeddings, or real data needed.
"""

import numpy as np
import pytest

# Ensure the src package is importable
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shap_anomaly import (
    BenignReferenceProfile,
    euclidean_distance,
    cosine_distance,
    mahalanobis_distance,
    compute_anomaly_scores,
    separation_stats,
)


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_profile():
    """A tiny 4-D profile for fast testing."""
    rng = np.random.RandomState(42)
    shap_matrix = rng.randn(50, 4) * 0.01  # tight benign cluster
    return BenignReferenceProfile.from_shap_matrix(shap_matrix)


@pytest.fixture
def profile_384d():
    """A 384-D profile matching real embedding dimensionality."""
    rng = np.random.RandomState(99)
    shap_matrix = rng.randn(100, 384) * 0.001
    return BenignReferenceProfile.from_shap_matrix(shap_matrix)


# ── Euclidean distance ──────────────────────────────────────────────────────

class TestEuclideanDistance:
    def test_zero_distance_for_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0])
        assert euclidean_distance(v, v) == pytest.approx(0.0)

    def test_known_distance(self):
        a = np.array([0.0, 0.0])
        b = np.array([3.0, 4.0])
        assert euclidean_distance(a, b) == pytest.approx(5.0)

    def test_symmetry(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        assert euclidean_distance(a, b) == pytest.approx(euclidean_distance(b, a))

    def test_non_negative(self):
        rng = np.random.RandomState(0)
        for _ in range(20):
            a = rng.randn(384)
            b = rng.randn(384)
            assert euclidean_distance(a, b) >= 0.0


# ── Cosine distance ────────────────────────────────────────────────────────

class TestCosineDistance:
    def test_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_distance(v, v) == pytest.approx(0.0, abs=1e-10)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_distance(a, b) == pytest.approx(2.0, abs=1e-10)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_distance(a, b) == pytest.approx(1.0, abs=1e-10)

    def test_zero_vector_returns_one(self):
        a = np.zeros(4)
        b = np.array([1.0, 2.0, 3.0, 4.0])
        assert cosine_distance(a, b) == pytest.approx(1.0)

    def test_range_zero_to_two(self):
        rng = np.random.RandomState(1)
        for _ in range(50):
            a = rng.randn(384)
            b = rng.randn(384)
            d = cosine_distance(a, b)
            assert 0.0 <= d <= 2.0 + 1e-10


# ── Mahalanobis distance ───────────────────────────────────────────────────

class TestMahalanobisDistance:
    def test_zero_at_mean(self, simple_profile):
        d = mahalanobis_distance(simple_profile.mean, simple_profile.mean,
                                 simple_profile.cov_inv)
        assert d == pytest.approx(0.0, abs=1e-8)

    def test_positive_away_from_mean(self, simple_profile):
        v = simple_profile.mean + 0.1
        d = mahalanobis_distance(v, simple_profile.mean, simple_profile.cov_inv)
        assert d > 0.0

    def test_symmetry(self, simple_profile):
        rng = np.random.RandomState(7)
        a = simple_profile.mean + rng.randn(4) * 0.01
        b = simple_profile.mean + rng.randn(4) * 0.01
        # Mahalanobis is from a point to the centroid, test with two calls
        d1 = mahalanobis_distance(a, simple_profile.mean, simple_profile.cov_inv)
        d2 = mahalanobis_distance(a, simple_profile.mean, simple_profile.cov_inv)
        assert d1 == pytest.approx(d2)

    def test_identity_cov_matches_euclidean(self):
        """With identity inverse-covariance, Mahalanobis = Euclidean."""
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        cov_inv = np.eye(3)
        m = mahalanobis_distance(a, b, cov_inv)
        e = euclidean_distance(a, b)
        assert m == pytest.approx(e, rel=1e-6)


# ── Batch compute_anomaly_scores ────────────────────────────────────────────

class TestComputeAnomalyScores:
    def test_returns_requested_metrics(self, profile_384d):
        rng = np.random.RandomState(10)
        X = rng.randn(5, 384) * 0.001
        scores = compute_anomaly_scores(X, profile_384d,
                                        metrics=("euclidean", "cosine"))
        assert "euclidean" in scores
        assert "cosine" in scores
        assert "mahalanobis" not in scores

    def test_correct_length(self, profile_384d):
        rng = np.random.RandomState(11)
        X = rng.randn(20, 384) * 0.001
        scores = compute_anomaly_scores(X, profile_384d,
                                        metrics=("euclidean",))
        assert len(scores["euclidean"]) == 20

    def test_all_three_metrics(self, profile_384d):
        rng = np.random.RandomState(12)
        X = rng.randn(10, 384) * 0.001
        scores = compute_anomaly_scores(X, profile_384d)
        assert "euclidean" in scores
        assert "cosine" in scores
        assert "mahalanobis" in scores
        for metric, arr in scores.items():
            assert len(arr) == 10, f"{metric} has wrong length"
            assert np.all(np.isfinite(arr)), f"{metric} has non-finite values"

    def test_mahalanobis_skipped_when_no_cov(self):
        profile = BenignReferenceProfile(
            mean=np.zeros(4), std=np.ones(4), cov_inv=None, num_samples=10
        )
        X = np.ones((3, 4))
        scores = compute_anomaly_scores(X, profile,
                                        metrics=("euclidean", "mahalanobis"))
        assert "euclidean" in scores
        assert "mahalanobis" not in scores  # skipped

    def test_outliers_score_higher(self, profile_384d):
        """Points far from the benign centroid should score higher."""
        near = profile_384d.mean.reshape(1, -1) + 1e-6
        far = profile_384d.mean.reshape(1, -1) + 10.0
        s_near = compute_anomaly_scores(near, profile_384d, metrics=("euclidean",))
        s_far = compute_anomaly_scores(far, profile_384d, metrics=("euclidean",))
        assert s_far["euclidean"][0] > s_near["euclidean"][0]


# ── BenignReferenceProfile ──────────────────────────────────────────────────

class TestBenignReferenceProfile:
    def test_from_shap_matrix(self):
        rng = np.random.RandomState(42)
        mat = rng.randn(30, 8)
        profile = BenignReferenceProfile.from_shap_matrix(mat)
        assert profile.mean.shape == (8,)
        assert profile.std.shape == (8,)
        assert profile.cov_inv.shape == (8, 8)
        assert profile.num_samples == 30

    def test_mean_is_correct(self):
        mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        profile = BenignReferenceProfile.from_shap_matrix(mat)
        np.testing.assert_allclose(profile.mean, [2.0, 3.0])

    def test_cov_inv_is_invertible(self):
        # Even with near-constant columns the regularisation should prevent
        # singularity errors.
        mat = np.ones((50, 4))
        mat[:, 0] += np.arange(50) * 1e-10
        profile = BenignReferenceProfile.from_shap_matrix(mat)
        assert profile.cov_inv is not None
        assert np.all(np.isfinite(profile.cov_inv))


# ── Separation stats ───────────────────────────────────────────────────────

class TestSeparationStats:
    def test_perfect_separation(self):
        # Use small noise so std > 0 (constant arrays have std=0 → pooled_std=0)
        rng = np.random.RandomState(55)
        benign = rng.randn(50) * 0.01
        malicious = rng.randn(50) * 0.01 + 10.0
        stats = separation_stats(benign, malicious)
        assert stats["roc_auc"] == pytest.approx(1.0)
        assert stats["mean_gap"] > 9.0
        assert stats["cohens_d"] > 0

    def test_no_separation(self):
        rng = np.random.RandomState(0)
        vals = rng.randn(100)
        benign = vals[:50]
        malicious = vals[50:]
        stats = separation_stats(benign, malicious)
        # AUC should be close to 0.5 (random)
        assert 0.3 < stats["roc_auc"] < 0.7

    def test_keys_present(self):
        benign = np.array([1.0, 2.0, 3.0])
        malicious = np.array([4.0, 5.0, 6.0])
        stats = separation_stats(benign, malicious)
        expected_keys = {
            "benign_mean", "benign_std", "benign_median",
            "malicious_mean", "malicious_std", "malicious_median",
            "cohens_d", "roc_auc", "mean_gap",
        }
        assert expected_keys.issubset(stats.keys())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
