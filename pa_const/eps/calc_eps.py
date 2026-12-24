"""Exact vectorized implementation of Expression Predictability Score (EPS).

Mathematically identical to ``gao-lab/EPS`` (Xia, Yao & Gao, bioRxiv 2025.11):
Given L2-normalized image embeddings X, construct a k-NN graph W_ij (binary weights=1
for the k nearest neighbors excluding self). For each gene expression signal x in R^n:

    C(x) = ((n - 1) * sum_{i,j} W_ij (x_i - x_j)^2) / (2 * W * sum_i (x_i - x_bar)^2)
    EPS(x) = -log(C(x))

Under a Gaussian Markov Random Field (GMRF) prior on the image-embedding graph,
EPS(x) is monotonically tied to the image-expression mutual information.
All functions here operate strictly on training-fold slices to guarantee zero leakage.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def build_image_knn_graph(
    embeddings: np.ndarray,
    k: int = 10,
    metric: str = "euclidean",
) -> csr_matrix:
    """Build directed k-NN adjacency CSR matrix on L2-normalized image embeddings.

    Matches ``gao-lab/EPS`` ``utils.knn_faiss`` + ``utils.knn_to_csr``:
    vectors are L2-normalized before k-NN search, self is excluded, edge weights = 1.0.
    """
    n = embeddings.shape[0]
    k_eff = min(k, n - 1)
    if k_eff < 1:
        raise ValueError(f"Need at least 2 samples to build k-NN graph, got {n}")

    emb_norm = l2_normalize(embeddings)
    nn_metric = "cosine" if metric == "cosine" else "euclidean"
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=nn_metric, n_jobs=-1)
    nn.fit(emb_norm)
    _, indices = nn.kneighbors(emb_norm)

    # Exclude self (column 0). Guard against duplicate points by checking self index.
    nbr_idx = np.empty((n, k_eff), dtype=np.int32)
    for i in range(n):
        row = indices[i]
        mask = row != i
        if mask.sum() >= k_eff:
            nbr_idx[i] = row[mask][:k_eff]
        else:
            nbr_idx[i] = row[1 : k_eff + 1]

    rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
    cols = nbr_idx.ravel()
    data = np.ones_like(cols, dtype=np.float64)
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def calc_eps(
    embeddings: np.ndarray,
    expression: np.ndarray,
    k: int = 10,
    metric: str = "euclidean",
    zscore: bool = True,
) -> np.ndarray:
    """Calculate per-gene Expression Predictability Score (EPS).

    Args:
        embeddings: Image embeddings of shape ``(n_spots, d)``.
        expression: Gene expression matrix of shape ``(n_spots, n_genes)``.
        k: Number of nearest neighbors in image embedding space.
        metric: ``"euclidean"`` (default in gao-lab/EPS on L2-normalized vectors) or ``"cosine"``.
        zscore: Whether to z-score each gene across spots before computing EPS (default True).

    Returns:
        eps: Array of shape ``(n_genes,)``. Constant genes receive ``np.nan``.
    """
    X_emb = np.asarray(embeddings, dtype=np.float32)
    Y = np.asarray(expression, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n, n_genes = Y.shape
    if X_emb.shape[0] != n:
        raise ValueError(f"Mismatched spot counts: emb={X_emb.shape[0]}, expr={n}")

    g = build_image_knn_graph(X_emb, k=k, metric=metric)
    W = float(g.sum())
    out_deg = np.asarray(g.sum(axis=1)).ravel()  # (n,)
    in_deg = np.asarray(g.sum(axis=0)).ravel()   # (n,)

    mean = Y.mean(axis=0, keepdims=True)
    Y_centered = Y - mean
    ss = np.sum(Y_centered ** 2, axis=0)  # (n_genes,)
    valid = ss > 1e-12

    eps_scores = np.full(n_genes, np.nan, dtype=np.float64)
    if not np.any(valid):
        return eps_scores

    Yv = Y_centered[:, valid]
    if zscore:
        std = np.sqrt(ss[valid] / n)
        Yv = Yv / std[None, :]
        denom_ss = np.full(Yv.shape[1], float(n), dtype=np.float64)
    else:
        denom_ss = ss[valid]

    # Exact identity:
    # sum_{i,j} W_ij (x_i - x_j)^2 = sum_i out_deg[i] x_i^2 + sum_j in_deg[j] x_j^2 - 2 sum_i x_i (W x)_i
    Yv_sq = Yv ** 2
    Wx = g.dot(Yv)  # (n, n_valid)
    total = (
        np.einsum("i,ig->g", out_deg + in_deg, Yv_sq)
        - 2.0 * np.sum(Yv * Wx, axis=0)
    )
    total = np.maximum(total, 1e-12)

    laplacian = ((n - 1.0) * total) / (2.0 * W * denom_ss)
    eps_scores[valid] = -np.log(np.maximum(laplacian, 1e-12))
    return eps_scores


def compute_train_fold_eps(
    embeddings_by_slide: dict[str, np.ndarray],
    expression_by_slide: dict[str, np.ndarray],
    train_slides: list[str],
    k: int = 10,
    metric: str = "euclidean",
    mode: str = "slide_mean",
) -> np.ndarray:
    """Compute leak-free EPS strictly from training slides.

    Args:
        embeddings_by_slide: Mapping ``slide_id -> (n_i, d)``.
        expression_by_slide: Mapping ``slide_id -> (n_i, n_genes)``.
        train_slides: List of training slide IDs (must exclude val/cal/test slides).
        k: k-NN neighborhood size.
        metric: Distance metric.
        mode:
            - ``"slide_mean"`` (recommended): compute EPS within each training slide
              and average across slides (robust to inter-slide batch effects).
            - ``"pooled"``: concatenate all training slides and compute global EPS.
            - ``"hybrid"``: 0.5 * slide_mean + 0.5 * pooled.

    Returns:
        eps: Array of shape ``(n_genes,)`` with NaNs replaced by 0.0.
    """
    if len(train_slides) == 0:
        raise ValueError("train_slides must be non-empty")

    if mode in ("slide_mean", "hybrid"):
        per_slide = []
        for sid in train_slides:
            e = calc_eps(
                embeddings_by_slide[sid],
                expression_by_slide[sid],
                k=k,
                metric=metric,
                zscore=True,
            )
            per_slide.append(e)
        slide_mean = np.nanmean(np.stack(per_slide, axis=0), axis=0)
        slide_mean = np.nan_to_num(slide_mean, nan=0.0)

    if mode in ("pooled", "hybrid"):
        X_all = np.concatenate([embeddings_by_slide[s] for s in train_slides], axis=0)
        Y_all = np.concatenate([expression_by_slide[s] for s in train_slides], axis=0)
        pooled = calc_eps(X_all, Y_all, k=k, metric=metric, zscore=True)
        pooled = np.nan_to_num(pooled, nan=0.0)

    if mode == "slide_mean":
        return slide_mean
    if mode == "pooled":
        return pooled
    if mode == "hybrid":
        return 0.5 * slide_mean + 0.5 * pooled
    raise ValueError(f"Unknown mode: {mode}")


def stratify_genes_by_eps(
    eps_scores: np.ndarray,
    n_quantiles: int = 4,
) -> np.ndarray:
    """Assign each gene to an EPS quantile bin ``0 .. n_quantiles-1`` (0=lowest, -1=highest)."""
    eps_clean = np.nan_to_num(np.asarray(eps_scores, dtype=np.float64), nan=-np.inf)
    order = np.argsort(eps_clean, kind="mergesort")
    bins = np.zeros(len(eps_clean), dtype=np.int64)
    chunks = np.array_split(order, n_quantiles)
    for q, idx in enumerate(chunks):
        bins[idx] = q
    return bins
