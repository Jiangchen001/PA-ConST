"""Unit tests for EPS accuracy, anti-leakage, published baselines, and conformal coverage."""

import numpy as np

from pa_const.conformal import LocalizedSpatialConformal, SplitConformalBaseline
from pa_const.data.splits import make_patient_lopo_splits
from pa_const.eps import calc_eps
from pa_const.models.baselines_published import (
    BLEEPPredictor,
    SpatialTransformerPredictor,
    TISSUELocalConformal,
)
from pa_const.uncertainty import OODEPSRiskScorer


def test_patient_lopo_no_leakage():
    s2p = {f"{p}{i}": p for p in ["A", "B", "C", "D", "E"] for i in range(1, 4)}
    folds = make_patient_lopo_splits(s2p, n_cal_patients=1)
    assert len(folds) == 5
    for f in folds:
        f.verify_no_leakage()


def test_eps_ranks_smooth_above_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 16)).astype(np.float32)
    g_smooth = X[:, 0] + 0.5 * X[:, 1]
    g_noise = rng.normal(size=200)
    Y = np.column_stack([g_smooth, g_noise])
    eps = calc_eps(X, Y, k=10)
    assert eps[0] > eps[1] + 0.3, f"Expected smooth gene EPS > noise EPS, got {eps}"


def test_conformal_coverage_synthetic():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(200, 12)).astype(np.float32)
    X_ca = rng.normal(size=(150, 12)).astype(np.float32)
    X_te = rng.normal(size=(150, 12)).astype(np.float32)

    W = rng.normal(size=(12, 20)).astype(np.float32)
    y_tr = X_tr @ W + rng.normal(scale=0.5, size=(200, 20))
    y_ca = X_ca @ W + rng.normal(scale=0.5, size=(150, 20))
    y_te = X_te @ W + rng.normal(scale=0.5, size=(150, 20))
    mu_tr = X_tr @ W
    mu_ca = X_ca @ W
    mu_te = X_te @ W

    eps = calc_eps(X_tr, y_tr, k=10)
    scorer = OODEPSRiskScorer(k_ood=10, pca_dim=8, use_aleatoric=False).fit_reference(
        X_tr, np.abs(y_tr - mu_tr), eps
    )
    scorer.fit_weights(X_ca, y_ca, mu_ca)
    s_ca, _ = scorer.predict_scale(X_ca)
    s_te, _ = scorer.predict_scale(X_te)

    cp = LocalizedSpatialConformal(alpha=0.1).calibrate(X_ca, y_ca, mu_ca, s_ca)
    lo, hi, _ = cp.predict_interval(X_te, mu_te, s_te)
    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    assert 0.84 <= cov <= 0.96, f"Unexpected empirical coverage: {cov}"


def test_published_baselines_smoke():
    rng = np.random.default_rng(11)
    slide_tr = {
        "X": rng.normal(size=(64, 16)).astype(np.float32),
        "Y": rng.normal(size=(64, 12)).astype(np.float32),
        "coords": rng.uniform(0, 10, size=(64, 2)).astype(np.float32),
    }
    slide_te = {
        "X": rng.normal(size=(32, 16)).astype(np.float32),
        "Y": rng.normal(size=(32, 12)).astype(np.float32),
        "coords": rng.uniform(0, 10, size=(32, 2)).astype(np.float32),
    }
    eps = calc_eps(slide_tr["X"], slide_tr["Y"], k=5)

    bleep = BLEEPPredictor(16, 12, proj_dim=16, k_retrieve=8, epochs=3, use_eps_weight=True, device="cpu").fit([slide_tr], eps)
    p_b = bleep.predict(slide_te)
    assert p_b.shape == (32, 12)

    st_tr = SpatialTransformerPredictor(16, 12, d_model=16, n_heads=2, n_layers=1, gate_mode="hybrid_stop", epochs=3, device="cpu").fit([slide_tr], eps)
    p_t = st_tr.predict(slide_te)
    assert p_t.shape == (32, 12)

    tis = TISSUELocalConformal(alpha=0.1, k_graph=5, n_bins=2).calibrate([slide_tr], [bleep.predict(slide_tr)])
    lo, hi, w, u = tis.predict_interval([slide_te], [p_b])
    assert lo.shape == (32, 12) and np.all(hi >= lo)
