"""Module B: Unified Aleatoric + Epistemic Morphology-OOD + EPS Risk Scorer.

Fuses complementary risk signals for virtual spatial transcriptomics:
  1. Detached heteroscedastic aleatoric spread ``sigma_ale(i, g)`` (fine-grained spot-gene spread)
  2. Spot-level morphology OOD shift in frozen pathology FM space ``d_ood(h_i)``
     (computed without the mean head, potentially correlated with its output)
  3. Local morphological neighbor residual dispersion ``v_morph(i, g)``
  4. Gene-level training-fold predictability prior ``EPS_g``
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from pa_const.eps.calc_eps import l2_normalize


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _zscore_with_stats(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (x - mu) / max(sd, 1e-6)


class OODEPSRiskScorer:
    """Fuses aleatoric spread, morphology OOD shift, local dispersion, and EPS prior."""

    def __init__(
        self,
        k_ood: int = 15,
        pca_dim: int = 32,
        use_eps: bool = True,
        use_ood: bool = True,
        use_local_var: bool = True,
        use_aleatoric: bool = True,
    ) -> None:
        self.k_ood = k_ood
        self.pca_dim = pca_dim
        self.use_eps = use_eps
        self.use_ood = use_ood
        self.use_local_var = use_local_var
        self.use_aleatoric = use_aleatoric

        self.nn_: NearestNeighbors | None = None
        self.pca_: PCA | None = None
        self.lw_: LedoitWolf | None = None
        self.train_res_: np.ndarray | None = None
        self.r_gene_: np.ndarray | None = None
        self.stats_: dict[str, tuple[float, float]] = {}
        self.alpha_: np.ndarray = np.array([0.0, 0.1, 0.3, 0.3, 0.5], dtype=np.float64)

    def fit_reference(
        self,
        X_train: np.ndarray,
        train_abs_residuals: np.ndarray,
        train_eps: np.ndarray,
        train_ale_std: np.ndarray | None = None,
    ) -> "OODEPSRiskScorer":
        """Fit morphological reference manifold strictly on training spots."""
        X_norm = l2_normalize(X_train)
        k_eff = min(self.k_ood, len(X_norm) - 1)
        self.nn_ = NearestNeighbors(n_neighbors=k_eff, metric="cosine", n_jobs=1)
        self.nn_.fit(X_norm)

        d_pca = min(self.pca_dim, X_norm.shape[1], max(2, X_norm.shape[0] - 2))
        self.pca_ = PCA(n_components=d_pca, random_state=42)
        Z = self.pca_.fit_transform(X_norm)
        self.lw_ = LedoitWolf().fit(Z)

        self.train_res_ = np.asarray(train_abs_residuals, dtype=np.float32)

        eps_clean = np.nan_to_num(train_eps, nan=0.0)
        self.r_gene_ = _zscore_with_stats(eps_clean, float(eps_clean.mean()), float(eps_clean.std()))

        ood_tr, loc_tr = self._raw_spot_features(X_train, exclude_self=True)
        self.stats_["ood"] = (float(ood_tr.mean()), float(ood_tr.std()))
        self.stats_["loc"] = (float(loc_tr.mean()), float(loc_tr.std()))
        if train_ale_std is not None:
            log_ale = np.log(np.maximum(train_ale_std, 1e-4))
            self.stats_["ale"] = (float(log_ale.mean()), float(log_ale.std()))
        else:
            self.stats_["ale"] = (0.0, 1.0)
        return self

    def _raw_spot_features(
        self,
        X: np.ndarray,
        exclude_self: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.nn_ is not None and self.pca_ is not None and self.lw_ is not None
        assert self.train_res_ is not None
        X_norm = l2_normalize(X)

        k_query = self.k_ood + 1 if exclude_self else self.k_ood
        k_query = min(k_query, self.train_res_.shape[0])
        dists, indices = self.nn_.kneighbors(X_norm, n_neighbors=k_query)
        if exclude_self and k_query > 1:
            dists = dists[:, 1:]
            indices = indices[:, 1:]

        knn_ood = dists.mean(axis=1)
        Z = self.pca_.transform(X_norm)
        mahal = np.sqrt(np.maximum(self.lw_.mahalanobis(Z), 0.0))
        ood_combined = knn_ood + 0.05 * (mahal / np.sqrt(Z.shape[1]))

        w = np.exp(-dists / (np.median(dists) + 1e-6))
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-8)

        n_spots = X.shape[0]
        n_genes = self.train_res_.shape[1]
        local_var = np.empty((n_spots, n_genes), dtype=np.float32)
        chunk = 512
        for s in range(0, n_spots, chunk):
            e = min(s + chunk, n_spots)
            nbr_res = self.train_res_[indices[s:e]]
            local_var[s:e] = np.einsum("bk,bkg->bg", w[s:e], nbr_res)

        return ood_combined.astype(np.float32), local_var

    def get_components(
        self,
        X: np.ndarray,
        ale_std: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        ood_raw, loc_raw = self._raw_spot_features(X, exclude_self=False)
        ood_z = _zscore_with_stats(ood_raw, *self.stats_["ood"])
        loc_z = _zscore_with_stats(loc_raw, *self.stats_["loc"])
        if ale_std is not None:
            ale_z = _zscore_with_stats(np.log(np.maximum(ale_std, 1e-4)), *self.stats_["ale"])
        else:
            ale_z = np.zeros_like(loc_z, dtype=np.float32)
        return {
            "r_gene": self.r_gene_.astype(np.float32),
            "d_ood": ood_z.astype(np.float32),
            "v_morph": loc_z.astype(np.float32),
            "ale_z": ale_z.astype(np.float32),
            "d_ood_raw": ood_raw.astype(np.float32),
        }

    def fit_weights(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        mu_cal: np.ndarray,
        ale_cal: np.ndarray | None = None,
    ) -> "OODEPSRiskScorer":
        """Fit scale fusion weights on inner validation data only. Never reuse these labels for interval quantiles."""
        comps = self.get_components(X_cal, ale_std=ale_cal)
        err = np.abs(y_cal - mu_cal).astype(np.float64)

        f1 = np.broadcast_to(comps["r_gene"][None, :], err.shape) if self.use_eps else np.zeros_like(err)
        f2 = np.broadcast_to(comps["d_ood"][:, None], err.shape) if self.use_ood else np.zeros_like(err)
        f3 = comps["v_morph"] if self.use_local_var else np.zeros_like(err)
        f4 = comps["ale_z"] if (self.use_aleatoric and ale_cal is not None) else np.zeros_like(err)

        n_total = err.size
        rng = np.random.default_rng(42)
        if n_total > 200_000:
            idx = rng.choice(n_total, size=200_000, replace=False)
            e_sub = err.ravel()[idx]
            x1, x2, x3, x4 = f1.ravel()[idx], f2.ravel()[idx], f3.ravel()[idx], f4.ravel()[idx]
        else:
            e_sub = err.ravel()
            x1, x2, x3, x4 = f1.ravel(), f2.ravel(), f3.ravel(), f4.ravel()

        def obj(params: np.ndarray) -> float:
            a0, a1, a2, a3, a4 = params
            lin = a0 + a1 * x1 + a2 * x2 + a3 * x3 + a4 * x4
            s = _softplus(lin) + 1e-4
            nll = np.mean(np.log(s) + e_sub / s)
            reg = 5e-3 * (a1 ** 2 + a2 ** 2 + a3 ** 2 + a4 ** 2)
            return float(nll + reg)

        # Allow signed EPS slope (high-EPS genes have higher biological dynamic range)
        # while enforcing non-negative slopes for OOD shift, local variance, and aleatoric spread.
        bounds = [
            (-4.0, 4.0),
            (-2.0, 2.0) if self.use_eps else (0.0, 0.0),
            (0.05, 3.0) if self.use_ood else (0.0, 0.0),
            (0.0, 3.0) if self.use_local_var else (0.0, 0.0),
            (0.0, 3.0) if (self.use_aleatoric and ale_cal is not None) else (0.0, 0.0),
        ]
        init = np.array(
            [
                0.0,
                0.1 if self.use_eps else 0.0,
                0.25 if self.use_ood else 0.0,
                0.25 if self.use_local_var else 0.0,
                0.5 if (self.use_aleatoric and ale_cal is not None) else 0.0,
            ],
            dtype=np.float64,
        )
        res = minimize(obj, init, method="L-BFGS-B", bounds=bounds)
        self.alpha_ = res.x
        return self

    def predict_scale(
        self,
        X: np.ndarray,
        ale_std: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        comps = self.get_components(X, ale_std=ale_std)
        n = X.shape[0]
        g = len(comps["r_gene"])
        a0, a1, a2, a3, a4 = self.alpha_
        lin = (
            a0
            + (a1 * comps["r_gene"][None, :] if self.use_eps else 0.0)
            + (a2 * comps["d_ood"][:, None] if self.use_ood else 0.0)
            + (a3 * comps["v_morph"] if self.use_local_var else 0.0)
            + (a4 * comps["ale_z"] if (self.use_aleatoric and ale_std is not None) else 0.0)
        )
        if np.ndim(lin) == 0:
            lin = np.full((n, g), float(lin), dtype=np.float64)
        scale = (_softplus(lin) + 1e-4).astype(np.float32)
        return scale, comps
