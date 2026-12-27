"""Comprehensive evaluation metrics for PA-ConST.

Includes:
  1. Per-gene & EPS-quantile stratified prediction accuracy (PCC, SCC, RMSE, R^2).
  2. Rätsch Lab (2026) mean-redundancy stress tests:
     - Raw Spearman(u, |y - mu|)
     - Mean-controlled partial Spearman(u, |y - mu| | mu) via rank-residualization
     - Mean-uncertainty coupling |Spearman(u, mu)| (lower = less redundant!)
     - Unexpected-Error AUROC: detecting top-10% positive residual errors after controlling mu
  3. Conformal interval metrics: Empirical Coverage, MPIW, Size-Stratified Coverage (SSC).
  4. Downstream spatial biology metrics: Leiden/KMeans clustering ARI & NMI against
     pathologist ground-truth tissue regions, plus empirical differential expression disagreement.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from statsmodels.stats.multitest import multipletests


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(pearsonr(a, b)[0])


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(spearmanr(a, b)[0])


def compute_prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps_bins: np.ndarray | None = None,
) -> dict[str, float]:
    """Legacy summary. pcc_top50 is an oracle, not the training-defined EPS panel."""
    n_genes = y_true.shape[1]
    pccs = np.array([safe_pearson(y_true[:, g], y_pred[:, g]) for g in range(n_genes)])
    sccs = np.array([safe_spearman(y_true[:, g], y_pred[:, g]) for g in range(n_genes)])
    rmses = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))

    out: dict[str, float] = {
        "pcc_all": float(np.nanmean(pccs)),
        "scc_all": float(np.nanmean(sccs)),
        "rmse_all": float(np.nanmean(rmses)),
        "pcc_top50": float(np.nanmean(np.sort(pccs[~np.isnan(pccs)])[-min(50, n_genes) :])),
    }
    if eps_bins is not None:
        for q in sorted(np.unique(eps_bins)):
            m = eps_bins == q
            out[f"pcc_Q{q+1}"] = float(np.nanmean(pccs[m]))
            out[f"scc_Q{q+1}"] = float(np.nanmean(sccs[m]))
            out[f"rmse_Q{q+1}"] = float(np.nanmean(rmses[m]))
    return out


def _residualize_against_mean(
    values: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Regress ``values`` on polynomial basis of ``mu`` (1, mu, mu^2) to remove mean coupling."""
    X = np.column_stack([mu, mu ** 2])
    reg = LinearRegression().fit(X, values)
    return values - reg.predict(X)


def compute_uncertainty_metrics(
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    uncertainty: np.ndarray,
    max_samples: int = 150_000,
) -> dict[str, float]:
    """Evaluate both raw and mean-decorrelated uncertainty informativeness (Rätsch Lab 2026)."""
    err = np.abs(y_true - mu_pred).ravel().astype(np.float64)
    mu = mu_pred.ravel().astype(np.float64)
    u = uncertainty.ravel().astype(np.float64)

    mask = np.isfinite(err) & np.isfinite(mu) & np.isfinite(u)
    err, mu, u = err[mask], mu[mask], u[mask]

    if len(err) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(err), size=max_samples, replace=False)
        err, mu, u = err[idx], mu[idx], u[idx]

    raw_scc = safe_spearman(u, err)
    mean_u_coupling = abs(safe_spearman(u, mu))

    # Rank-based partial Spearman correlation controlling for nonlinear effect of predicted mean
    r_err = rankdata(err)
    r_u = rankdata(u)
    r_mu = rankdata(mu) / len(mu)
    res_err = _residualize_against_mean(r_err, r_mu)
    res_u = _residualize_against_mean(r_u, r_mu)
    partial_scc = safe_pearson(res_u, res_err)

    # Unexpected large error detection AUROC (top 10% positive error after regressing out mu)
    raw_err_res = _residualize_against_mean(err, mu)
    thresh = np.quantile(raw_err_res, 0.90)
    y_unexp = (raw_err_res >= thresh).astype(int)
    if y_unexp.sum() > 0 and y_unexp.sum() < len(y_unexp):
        unexp_auroc = float(roc_auc_score(y_unexp, res_u))
        raw_unexp_auroc = float(roc_auc_score(y_unexp, u))
    else:
        unexp_auroc = np.nan
        raw_unexp_auroc = np.nan

    # Also compute per-spot error detection (mean error across genes per spot vs spot-mean u)
    spot_err = np.abs(y_true - mu_pred).mean(axis=1)
    spot_u = uncertainty.mean(axis=1)
    spot_mu = mu_pred.mean(axis=1)
    spot_raw_scc = safe_spearman(spot_u, spot_err)
    if len(spot_err) > 10 and np.std(spot_u) > 1e-12:
        sr_err = _residualize_against_mean(rankdata(spot_err), rankdata(spot_mu) / len(spot_mu))
        sr_u = _residualize_against_mean(rankdata(spot_u), rankdata(spot_mu) / len(spot_mu))
        spot_partial_scc = safe_pearson(sr_u, sr_err)
    else:
        spot_partial_scc = np.nan

    return {
        "raw_err_scc": raw_scc,
        "mean_u_coupling": mean_u_coupling,
        "partial_err_scc": partial_scc,
        "unexp_err_auroc_resid": unexp_auroc,
        "unexp_err_auroc_raw": raw_unexp_auroc,
        "spot_raw_err_scc": spot_raw_scc,
        "spot_partial_err_scc": spot_partial_scc,
    }


def compute_conformal_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1,
) -> dict[str, float]:
    """Evaluate empirical coverage, interval sharpness (MPIW), and size-stratified coverage."""
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower

    cov = float(np.mean(covered))
    mpiw = float(np.mean(width))
    # Winkler interval score (lower is better; rewards both coverage and sharpness)
    winkler = float(
        np.mean(
            width
            + (2.0 / alpha) * np.maximum(lower - y_true, 0.0)
            + (2.0 / alpha) * np.maximum(y_true - upper, 0.0)
        )
    )

    # Worst-quartile size-stratified coverage (SSC) — tests local adaptivity
    w_flat = width.ravel()
    c_flat = covered.ravel()
    qs = np.quantile(w_flat, [0.25, 0.5, 0.75])
    bins = np.digitize(w_flat, qs)
    bin_covs = [float(c_flat[bins == b].mean()) for b in range(4) if np.any(bins == b)]
    worst_ssc = float(min(bin_covs)) if bin_covs else cov

    return {
        "coverage": cov,
        "coverage_gap": abs(cov - (1.0 - alpha)),
        "mpiw": mpiw,
        "winkler_score": winkler,
        "worst_quartile_ssc": worst_ssc,
    }


def evaluate_downstream_spatial_clustering(
    expr_matrix: np.ndarray,
    true_labels: np.ndarray,
    gene_mask: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate spatial domain clustering (ARI, NMI) against pathologist ground-truth labels."""
    valid = np.array([str(x) not in ("", "nan", "None", "undetermined") for x in true_labels])
    if valid.sum() < 20:
        return {"ari": np.nan, "nmi": np.nan}

    X = expr_matrix[valid]
    if gene_mask is not None and gene_mask.sum() >= 10:
        X = X[:, gene_mask]

    y = np.asarray(true_labels[valid])
    uniq = np.unique(y)
    n_clusters = len(uniq)
    if n_clusters < 2:
        return {"ari": np.nan, "nmi": np.nan}

    # PCA to 20 dims + KMeans (deterministic & comparable across gene subset sizes)
    from sklearn.decomposition import PCA

    X_std = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-6)
    n_comp = min(20, X_std.shape[1], X_std.shape[0] - 1)
    Z = PCA(n_components=n_comp, random_state=seed).fit_transform(X_std)
    pred = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(Z)

    return {
        "ari": float(adjusted_rand_score(y, pred)),
        "nmi": float(normalized_mutual_info_score(y, pred)),
    }


def evaluate_downstream_de_fdr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_labels: np.ndarray,
    gene_mask: np.ndarray | None = None,
    fdr_alpha: float = 0.05,
) -> dict[str, float]:
    """Directional comparison with measured ST using a fixed reference family.

    de_fdr is retained as a legacy key for empirical disagreement (de_fdp).
    """
    g1 = group_labels == 1
    g0 = group_labels == 0
    if g1.sum() < 10 or g0.sum() < 10:
        return {"de_precision": np.nan, "de_fdr": np.nan, "de_f1": np.nan, "n_called": 0}

    n_genes = y_true.shape[1]
    idx = np.arange(n_genes)
    if len(idx) < 5:
        return {"de_precision": np.nan, "de_fdr": np.nan, "de_f1": np.nan, "n_called": 0}

    _, p_true = ttest_ind(y_true[g1][:, idx], y_true[g0][:, idx], axis=0, equal_var=False)
    _, p_pred = ttest_ind(y_pred[g1][:, idx], y_pred[g0][:, idx], axis=0, equal_var=False)
    p_true = np.nan_to_num(p_true, nan=1.0)
    p_pred = np.nan_to_num(p_pred, nan=1.0)

    sig_true = multipletests(p_true, alpha=fdr_alpha, method="fdr_bh")[0]
    sig_pred = multipletests(p_pred, alpha=fdr_alpha, method="fdr_bh")[0]

    # Also require direction consistency for a true positive
    dir_true = np.sign(y_true[g1][:, idx].mean(axis=0) - y_true[g0][:, idx].mean(axis=0))
    dir_pred = np.sign(y_pred[g1][:, idx].mean(axis=0) - y_pred[g0][:, idx].mean(axis=0))

    if gene_mask is not None:
        sig_pred &= np.asarray(gene_mask, dtype=bool)
    tp = int(np.sum(sig_pred & sig_true & (dir_true == dir_pred)))
    n_pred = int(np.sum(sig_pred))
    n_true = int(np.sum(sig_true))

    precision = tp / n_pred if n_pred > 0 else np.nan
    recall = tp / n_true if n_true > 0 else np.nan
    fdr = 1.0 - precision if np.isfinite(precision) else np.nan
    f1 = (2 * precision * recall / (precision + recall)) if (np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0) else np.nan

    return {
        "de_precision": float(precision) if np.isfinite(precision) else np.nan,
        "de_fdr": float(fdr),
        "de_fdp": float(fdr),
        "de_recall": float(recall),
        "n_reference": n_true,
        "de_f1": float(f1) if np.isfinite(f1) else np.nan,
        "n_called": n_pred,
    }
