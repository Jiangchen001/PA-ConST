"""Module C: Standard Split Conformal & Morphology-Localized Spatial Conformal Calibration.

Computes empirical prediction intervals [mu - q*s, mu + q*s] using
held-out calibration patient slides. The localized variant weights calibration spots
by Gaussian RBF kernel similarity in L2-normalized pathology embedding space,
adapting intervals locally to tissue morphology and cross-patient domain shift.
"""

from __future__ import annotations

import numpy as np

from pa_const.eps.calc_eps import l2_normalize


def weighted_quantile_matrix(
    scores: np.ndarray,
    weights: np.ndarray,
    q: float,
) -> np.ndarray:
    """Compute empirical morphology-weighted quantile for each gene.

    Args:
        scores: Calibration nonconformity scores, shape ``(n_cal, n_genes)``.
        weights: Non-negative spot weights for one test spot, shape ``(n_cal,)``.
            Includes unit test mass at infinity. Similarity weights imply no coverage guarantee.
        q: Target coverage level ``1 - alpha`` in ``(0, 1)``.

    Returns:
        quantiles: Shape ``(n_genes,)``.
    """
    n_cal, n_genes = scores.shape
    w = np.asarray(weights, dtype=np.float64)
    if n_cal == 0 or w.shape != (n_cal,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Require one finite nonnegative weight per calibration row")
    if not 0 < q < 1:
        raise ValueError("Require a quantile strictly between zero and one")
    w_sum = float(w.sum())
    # Unit self-similarity under the Gaussian kernel.
    w_test = 1.0
    p = w / (w_sum + w_test)

    order = np.argsort(scores, axis=0)  # (n_cal, G)
    sorted_scores = np.take_along_axis(scores, order, axis=0)
    sorted_p = p[order]  # (n_cal, G)
    cdf = np.cumsum(sorted_p, axis=0)
    cdf[-1] = w_sum / (w_sum + w_test)
    # First index where cdf >= q
    idx = np.argmax(cdf >= q, axis=0)
    # Preserve infinite endpoint if finite calibration mass is insufficient.
    never = cdf[-1, :] < q
    result = sorted_scores[idx, np.arange(n_genes)].astype(np.float32)
    result[never] = np.inf
    return result


class SplitConformalBaseline:
    """Standard exchangeable per-gene Split Conformal Prediction."""

    def __init__(self, alpha: float = 0.1, eps: float = 1e-4) -> None:
        self.alpha = alpha
        self.eps = eps
        self.q_hat_: np.ndarray | None = None

    def calibrate(
        self,
        y_cal: np.ndarray,
        mu_cal: np.ndarray,
        scale_cal: np.ndarray | None = None,
    ) -> "SplitConformalBaseline":
        if scale_cal is None:
            scale_cal = np.ones_like(y_cal, dtype=np.float32)
        scores = np.abs(y_cal - mu_cal) / (scale_cal + self.eps)
        n = scores.shape[0]
        ix = int(np.ceil((1.0 - self.alpha) * (n + 1))) - 1
        self.q_hat_ = (np.partition(scores, ix, axis=0)[ix].astype(np.float32)
                       if ix < n else np.full(scores.shape[1], np.inf, dtype=np.float32))
        return self

    def predict_interval(
        self,
        mu_test: np.ndarray,
        scale_test: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.q_hat_ is not None
        if scale_test is None:
            scale_test = np.ones_like(mu_test, dtype=np.float32)
        half_width = self.q_hat_[None, :] * (scale_test + self.eps)
        return mu_test - half_width, mu_test + half_width, 2.0 * half_width


class LocalizedSpatialConformal:
    """Morphology-Localized Weighted Conformal Prediction for Spatial Transcriptomics.

    Uses cluster/prototype-accelerated RBF kernel weighting in frozen pathology FM
    embedding space so intervals adapt locally across heterogeneous tumor regions
    and cross-patient staining shifts.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        bandwidth: float | None = None,
        eps: float = 1e-4,
        n_prototypes: int = 24,
    ) -> None:
        self.alpha = alpha
        self.bandwidth = bandwidth
        self.eps = eps
        self.n_prototypes = n_prototypes
        self.X_cal_norm_: np.ndarray | None = None
        self.scores_cal_: np.ndarray | None = None
        self.sigma_: float = 0.5

    def calibrate(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        mu_cal: np.ndarray,
        scale_cal: np.ndarray,
    ) -> "LocalizedSpatialConformal":
        self.X_cal_norm_ = l2_normalize(X_cal)
        self.scores_cal_ = (np.abs(y_cal - mu_cal) / (scale_cal + self.eps)).astype(np.float32)

        if self.bandwidth is None:
            # Median heuristic on cosine distance in embedding space
            rng = np.random.default_rng(42)
            m = min(500, len(self.X_cal_norm_))
            sub = self.X_cal_norm_[rng.choice(len(self.X_cal_norm_), m, replace=False)]
            sq_d = np.maximum(2.0 - 2.0 * (sub @ sub.T), 0.0)
            self.sigma_ = float(np.sqrt(np.median(sq_d[sq_d > 1e-6]))) + 1e-4
        else:
            self.sigma_ = float(self.bandwidth)
        return self

    def predict_interval(
        self,
        X_test: np.ndarray,
        mu_test: np.ndarray,
        scale_test: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(lower, upper, width)`` each of shape ``(n_test, n_genes)``."""
        assert self.X_cal_norm_ is not None and self.scores_cal_ is not None
        X_te_norm = l2_normalize(X_test)
        n_test, n_genes = mu_test.shape

        # Compute exact localized quantiles via fast k-means prototypes on test spots
        # (exact per-spot if n_test <= n_prototypes, otherwise prototype-grouped for speed)
        if n_test <= self.n_prototypes:
            q_mat = np.empty((n_test, n_genes), dtype=np.float32)
            sq_d = np.maximum(2.0 - 2.0 * (X_te_norm @ self.X_cal_norm_.T), 0.0)
            W = np.exp(-sq_d / (2.0 * self.sigma_ ** 2))
            for i in range(n_test):
                q_mat[i] = weighted_quantile_matrix(self.scores_cal_, W[i], 1.0 - self.alpha)
        else:
            from sklearn.cluster import MiniBatchKMeans

            k = min(self.n_prototypes, n_test)
            km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=256, n_init="auto")
            labels = km.fit_predict(X_te_norm)
            centers = l2_normalize(km.cluster_centers_)
            sq_d = np.maximum(2.0 - 2.0 * (centers @ self.X_cal_norm_.T), 0.0)
            W = np.exp(-sq_d / (2.0 * self.sigma_ ** 2))
            proto_q = np.empty((k, n_genes), dtype=np.float32)
            for c in range(k):
                proto_q[c] = weighted_quantile_matrix(self.scores_cal_, W[c], 1.0 - self.alpha)
            q_mat = proto_q[labels]

        half_width = q_mat * (scale_test + self.eps)
        return mu_test - half_width, mu_test + half_width, 2.0 * half_width
