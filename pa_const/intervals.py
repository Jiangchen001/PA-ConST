"""Empirical prediction intervals. No across-patient coverage theorem is assumed."""

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from pa_const.eps.calc_eps import l2_normalize


def scales(z, idx="gola"):
    b = z["coef"]
    v = np.full_like(z["a"], b[0])
    for j, k in enumerate("gola", 1):
        if k in idx:
            v += b[j] * (z[k][:, None] if k == "o" else z[k])
    return np.logaddexp(0, v) + 1e-4


def safe_scales(z, n_cal, beta_ood=0.18):
    """In-distribution risk scale modulated by one-sided excess OOD over unlabeled X_cal.

    Prevents spurious interval shrinkage when a calibration donor lies farther from the
    training manifold than a target specimen, while expanding intervals under genuine
    out-of-distribution shift. Uses zero calibration labels.
    """
    b = z["coef"]
    v_base = b[0] + b[1] * z["g"] + b[3] * z["l"] + b[4] * z["a"]
    s_base = np.logaddexp(0.0, v_base) + 1e-4
    ood = z["o"]
    ood_ref = float(np.median(ood[:n_cal]))
    ood_excess = np.maximum(0.0, ood - ood_ref)
    ood_mult = 1.0 + beta_ood * np.log1p(ood_excess)
    return s_base * ood_mult[:, None]


def soft_rbf_halfwidths(xcal, xt, ycal, p, s, levels, k_max=16, bw=1.5):
    """Smooth soft-RBF prototype-weighted local conformal halfwidths."""
    nc = len(ycal)
    s = np.maximum(s, 1e-4)
    scores = np.abs(ycal - p[:nc]) / s[:nc]
    idx = np.argsort(scores, axis=0)
    sorted_scores = np.take_along_axis(scores, idx, axis=0)

    a, b = l2_normalize(xcal), l2_normalize(xt)
    k = min(k_max, max(4, nc // 150))
    km = KMeans(k, random_state=42, n_init=5).fit(a)
    centers = l2_normalize(km.cluster_centers_)
    dist_c = np.maximum(0.0, 2.0 - 2.0 * (centers @ a.T))
    sig2 = max(float(np.median(dist_c)) * (bw ** 2), 1e-6)
    w_proto = np.exp(-dist_c / (2.0 * sig2))

    dist_t = np.maximum(0.0, 2.0 - 2.0 * (b @ centers.T))
    wt = np.exp(-dist_t / (2.0 * sig2))
    wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-12)

    cols = np.arange(p.shape[1])
    for lev in levels:
        q_proto = np.empty((k, p.shape[1]), dtype="f")
        for j in range(k):
            wj = w_proto[j]
            cdf = np.cumsum(wj[idx], axis=0, dtype="d") / (wj.sum(dtype="d") + 1.0)
            qi = (cdf >= lev).argmax(0)
            q_proto[j] = np.where(cdf[-1] >= lev, sorted_scores[qi, cols], sorted_scores[-1])
        yield (wt @ q_proto) * s[nc:]


def local_weights(xcal, xt, k=8, bw=1.0):
    a, b = l2_normalize(xcal), l2_normalize(xt)
    km = KMeans(k, random_state=42, n_init=1).fit(a)
    centers = l2_normalize(km.cluster_centers_)
    dist = np.maximum(0, 2 - 2 * centers @ a.T)
    weights = np.exp(-dist / (2 * max(np.median(dist) * bw**2, 1e-6)))
    return weights, (b @ centers.T).argmax(1)


def halfwidths(ycal, p, s, levels, local=None):
    n = len(ycal)
    s = np.maximum(s, 1e-4)
    scores = np.abs(ycal - p[:n]) / s[:n]
    if local is None:
        ix = np.ceil((n + 1) * np.array(levels)).astype(int) - 1
        vals = np.partition(scores, np.unique(ix[ix < n]), axis=0)
        for i in ix:
            yield (vals[i] if i < n else np.inf) * s[n:]
        return
    w, lab = local
    idx = np.argsort(scores, axis=0)
    sorted_scores = np.take_along_axis(scores, idx, axis=0)
    q = np.full((len(levels), len(w), p.shape[1]), np.inf, dtype="f")
    for j, t in enumerate(w):
        cdf = np.cumsum(t[idx], axis=0, dtype="d") / (t.sum(dtype="d") + 1)
        for l, lev in enumerate(levels):
            i = (cdf >= lev).argmax(0)
            q[l, j] = np.where(
                cdf[-1] >= lev, sorted_scores[i, np.arange(p.shape[1])], np.inf
            )
    for v in q:
        yield v[lab] * s[n:]


def diagnostics(y, p, h, level):
    err = np.abs(y - p)
    out = dict(
        level=level,
        coverage=(err <= h).mean(),
        width=2 * h.mean(),
        winkler=2 * (h.mean() + np.maximum(err - h, 0).mean() / (1 - level)),
    )
    if level != 0.9:
        return out
    # Descriptive test-set matching only. Never used to set issued intervals.
    out["width90"] = np.quantile(err / h, 0.9) * 2 * h.mean()
    out["coverage3"] = (err <= h * (1.5 / h.mean())).mean()
    rng = np.random.default_rng(42)
    ix = rng.choice(err.size, min(30000, err.size), replace=False)
    a, b, c = [v.ravel()[ix] for v in (err, p, h)]
    bins = np.searchsorted(np.quantile(b, np.arange(1, 10) / 10), b)
    auc = []
    for i in range(10):
        g = bins == i
        if g.sum() > 20:
            pos = a[g] > np.quantile(a[g], 0.9)
            if pos.any():
                auc.append(roc_auc_score(pos, c[g]))
    out["auc"] = np.mean(auc)
    out["coupling"] = abs(spearmanr(b, c).statistic)
    x = rankdata(p.mean(1))
    design = np.column_stack([np.ones(len(x)), x])

    def residual(v):
        r = rankdata(v.mean(1))
        return r - design @ np.linalg.lstsq(design, r, rcond=None)[0]

    out["partial"] = (
        np.corrcoef(residual(err), residual(h))[0, 1]
        if h.mean(1).std() > 1e-6
        else np.nan
    )
    return out
