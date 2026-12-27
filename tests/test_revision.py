import numpy as np
import pandas as pd
import torch
from pa_const.revision import rank_genes, metrics
from pa_const.intervals import halfwidths, local_weights
from pa_const.models.pa_predictor import PAConSTNet
from pa_const.conformal.spatial_conformal import weighted_quantile_matrix


def test_outer_labels_not_used_for_ranking():
    df = pd.DataFrame(
        {"mean": [1, 2], "var": [1, 3], "present": [1, 1]}, index=["A", "B"]
    )
    data = {"train": df, "cal": df * 50, "test": df * 100}
    assert list(rank_genes(data, ["train"]).index) == ["B", "A"]
    data["test"].loc["A", "var"] = 1e6
    assert list(rank_genes(data, ["train"]).index) == ["B", "A"]


def test_preselected_panel_differs_from_oracle():
    y = np.random.default_rng(9).normal(size=(30, 100))
    p = y.copy()
    p[:, 50:] *= -1
    out = metrics(y, p, np.arange(100))
    assert np.isclose(out["oracle50"], 1) and np.isclose(out["eps50"], -1)


def test_known_rank_and_no_finite_endpoint():
    y = np.arange(1, 10).reshape(-1, 1)
    p = np.zeros((11, 1))
    a, b = halfwidths(y, p, np.ones_like(p), [0.9, 0.95])
    assert (a == 9).all() and np.isinf(b).all()
    assert np.isinf(weighted_quantile_matrix(y, np.ones(9), 0.95)).all()


def test_test_batch_invariance():
    x = np.random.default_rng(8).normal(size=(48, 5))
    w, i = local_weights(x[:40], x[40:])
    v, j = local_weights(x[:40], x[40:41])
    assert np.allclose(w, v) and i[0] == j[0]


def test_straight_through_head():
    net = PAConSTNet(6, 2, hidden_dim=8, dropout=0, use_spatial=False)
    x = torch.randn(6, 6)
    p, z = net(x, None, torch.tensor([1.0, 0.0]))
    assert torch.allclose(p, net.head(z))
    z.retain_grad()
    p[:, 1].sum().backward()
    assert z.grad.abs().sum() == 0 and net.head.weight.grad[1].norm() > 0


def test_fixed_discovery_denominator():
    from pa_const.evaluation.metrics import evaluate_downstream_de_fdr

    g = np.repeat([0, 1], 30)
    y = np.random.default_rng(1).normal(size=(60, 10)) + g[:, None] * 5
    a = evaluate_downstream_de_fdr(y, y, g)
    b = evaluate_downstream_de_fdr(y, y, g, np.arange(10) < 5)
    assert a["n_reference"] == b["n_reference"] == 10
    assert a["de_recall"] == 1 and b["de_recall"] == 0.5


def test_legacy_quantile_respects_infinite_mass():
    from pa_const.conformal.spatial_conformal import SplitConformalBaseline

    y = np.arange(1, 10)[:, None]
    assert np.isinf(SplitConformalBaseline(0.05).calibrate(y, y * 0).q_hat_).all()
    np.testing.assert_allclose(weighted_quantile_matrix(y, np.ones(9), 0.9), [9])


def test_safe_scales_no_shrinkage_and_soft_rbf_invariance():
    from pa_const.intervals import safe_scales, soft_rbf_halfwidths

    rng = np.random.default_rng(7)
    nc, nt, g = 40, 12, 5
    z = dict(
        coef=np.array([0.0, 0.1, 0.2, 0.1, 0.2]),
        g=np.zeros((nc + nt, g)),
        l=np.zeros((nc + nt, g)),
        a=np.zeros((nc + nt, g)),
        o=np.concatenate([np.full(nc, 5.0), np.full(nt // 2, 1.0), np.full(nt // 2, 9.0)]),
    )
    sc = safe_scales(z, n_cal=nc, beta_ood=0.2)
    # Closer target spots (o=1 < median_cal=5) never shrink below baseline
    assert np.allclose(sc[nc : nc + nt // 2], sc[:nc][0])
    # Farther OOD target spots (o=9 > median_cal=5) strictly expand
    assert (sc[nc + nt // 2 :] > sc[:nc][0]).all()

    x = rng.normal(size=(nc + nt, 6))
    ycal = rng.normal(size=(nc, g))
    p = rng.normal(size=(nc + nt, g))
    h_full = next(soft_rbf_halfwidths(x[:nc], x[nc:], ycal, p, sc, [0.9]))
    h_one = next(soft_rbf_halfwidths(x[:nc], x[nc : nc + 1], ycal, p[: nc + 1], sc[: nc + 1], [0.9]))
    assert np.allclose(h_full[:1], h_one, atol=1e-5)
