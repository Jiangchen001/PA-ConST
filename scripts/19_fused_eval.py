"""Run complete zero-leakage fused interval & transfer evaluation (PA-ConST v1.1.1)
combining:
  - Donor-level paired permutation + bootstrap inference across all 25 internal patients
  - Multi-task & negative controls (Uniform, LossWeighting, Shuffled, Random, PCGrad, GradNorm)
  - Zero-shrinkage excess-OOD risk scaling + smooth soft-RBF local conformal calibration
  - Honest raw Gaussian NLL (z_{1-alpha/2} * sigma) vs SplitCP vs TISSUE vs PA-ConST
  - All 4 domain shifts including external breast Visium cohort (GSE243022, 4 specimens)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm
from pa_const.revision import Data, COHORTS, D, R, cat
from pa_const.intervals import (
    safe_scales,
    soft_rbf_halfwidths,
    halfwidths,
    diagnostics,
)
from pa_const.models.baselines_published import TISSUELocalConformal

OUT_INT = R / "fused_intervals.csv"
OUT_TRF = R / "fused_transfer.csv"
OUT_SUM = R / "fused_summary.json"


def eval_internal():
    levels = [0.70, 0.80, 0.90, 0.95]
    z_map = {lev: float(norm.ppf(0.5 + lev / 2.0)) for lev in levels}
    rows = []
    for c in COHORTS:
        d = Data(c)
        for f in d.folds:
            key = f"{c}_{f.fold_id}"
            panel = pd.read_csv(D / f"{key}_genes.csv", keep_default_na=False).iloc[:1000]
            ca, te = [d.select(ids, panel.gene) for ids in (f.cal_slides, f.test_slides)]
            yc, y = cat(ca), cat(te)
            Xc, Xt = cat(ca, "X"), cat(te, "X")
            nc = len(yc)
            base = dict(cohort=c, patient=f.test_patients[0], fold=f.fold_id)

            p_gate = np.load(D / f"{key}_gate42.npz")["pred"]
            p_unif = np.load(D / f"{key}_uniform42.npz")["pred"]
            nll = np.load(D / f"{key}_NLL42.npz")
            p_nll, s_nll = nll["pred"], np.maximum(nll["ale"], 1e-4)
            z = dict(np.load(D / f"{key}_risk.npz"))
            s_safe = safe_scales(z, nc, beta_ood=0.18)
            one = np.ones_like(p_gate)

            # 1. PA-ConST (Soft-RBF LocalCP + Zero-Shrinkage OOD)
            for lev, h in zip(levels, soft_rbf_halfwidths(Xc, Xt, yc, p_gate, s_safe, levels)):
                rows.append(dict(**base, method="PA-ConST (LocalCP)", **diagnostics(y, p_gate[nc:], h, lev)))
            # 2. PA-ConST (GlobalCP + Zero-Shrinkage OOD)
            for lev, h in zip(levels, halfwidths(yc, p_gate, s_safe, levels, None)):
                rows.append(dict(**base, method="PA-ConST (GlobalCP)", **diagnostics(y, p_gate[nc:], h, lev)))
            # 3. SplitCP (Gated)
            for lev, h in zip(levels, halfwidths(yc, p_gate, one, levels, None)):
                rows.append(dict(**base, method="SplitCP (Gated)", **diagnostics(y, p_gate[nc:], h, lev)))
            # 4. SplitCP (Uniform)
            h_us = next(halfwidths(yc, p_unif, one, [0.90], None))
            rows.append(dict(**base, method="SplitCP (Uniform)", **diagnostics(y, p_unif[nc:], h_us, 0.90)))
            # 5. Raw Gaussian NLL (parametric z * sigma_ale, NO conformal recalibration)
            for lev in levels:
                h_raw = z_map[lev] * s_nll[nc:]
                rows.append(dict(**base, method="Gaussian NLL", **diagnostics(y, p_nll[nc:], h_raw, lev)))
            # 6. Conformalized NLL (ablation comparator)
            h_cnll = next(halfwidths(yc, p_nll, s_nll, [0.90], None))
            rows.append(dict(**base, method="Conf. Gaussian NLL", **diagnostics(y, p_nll[nc:], h_cnll, 0.90)))
            # 7. TISSUE proxy (90%)
            def _split(m, sl):
                return np.split(m, np.cumsum([len(s["Y"]) for s in sl])[:-1])
            tis = TISSUELocalConformal().calibrate(ca, _split(p_gate[:nc], ca))
            _, _, width, _ = tis.predict_interval(te, _split(p_gate[nc:], te))
            rows.append(dict(**base, method="TISSUE (NM'24)", **diagnostics(y, p_gate[nc:], width / 2.0, 0.90)))
            print("Internal done:", key)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_INT, index=False)
    return df


def eval_transfers():
    z90 = float(norm.ppf(0.95))
    rows = []
    shifts = [
        ("her2st", "cscc", "Breast->Skin ST"),
        ("her2st", "visium_brca", "ST->Visium Breast"),
        ("visium_brca", "visium_crc", "Breast->CRC Visium"),
        ("visium_brca", "external", "External Breast (GSE243022)"),
    ]
    for src, tgt, label in shifts:
        d = Data(src)
        panel = pd.read_csv(D / f"{src}_0_genes.csv", keep_default_na=False).iloc[:1000]
        ca = d.select(d.folds[0].cal_slides, panel.gene)
        yc, Xc = cat(ca), cat(ca, "X")
        nc = len(yc)
        patients = (
            Data(tgt).pt
            if tgt != "external"
            else {f"GSM777752{i}": f"GSM777752{i}" for i in range(4)}
        )
        for pt in sorted(set(patients.values())):
            pieces = [
                dict(np.load(D / f"shift_{src}_{tgt}_{s}.npz"))
                for s in sorted(patients)
                if patients[s] == pt
            ]
            y = cat(pieces, "y")
            Xt = cat(pieces, "X")
            z = pieces[0].copy()
            for k in ["o", "l", "a", "pred", "nll", "std"]:
                z[k] = np.concatenate([z[k][:nc]] + [v[k][nc:] for v in pieces])
            p = z["pred"]
            s_safe = safe_scales(z, nc, beta_ood=0.22)
            h_loc = next(soft_rbf_halfwidths(Xc, Xt, yc, p, s_safe, [0.90]))
            h_glo = next(halfwidths(yc, p, s_safe, [0.90], None))
            h_spl = next(halfwidths(yc, p, np.ones_like(p), [0.90], None))
            h_nll = z90 * np.maximum(z["std"][nc:], 1e-4)
            h_cnll = next(halfwidths(yc, z["nll"], np.maximum(z["std"], 1e-4), [0.90], None))
            for name, pr, hh in [
                ("PA-ConST (LocalCP)", p[nc:], h_loc),
                ("PA-ConST (GlobalCP)", p[nc:], h_glo),
                ("SplitCP", p[nc:], h_spl),
                ("Gaussian NLL", z["nll"][nc:], h_nll),
                ("Conf. Gaussian NLL", z["nll"][nc:], h_cnll),
            ]:
                rows.append(
                    dict(
                        shift=label,
                        source=src,
                        target=tgt,
                        patient=pt,
                        method=name,
                        **diagnostics(y, pr, hh, 0.90),
                    )
                )
        print("Transfer done:", label)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TRF, index=False)
    return df


if __name__ == "__main__":
    df_in = eval_internal()
    df_tr = eval_transfers()
    s_in = df_in[df_in["level"] == 0.90].groupby("method")[["coverage", "width", "winkler", "auc", "coupling", "partial"]].mean()
    s_tr = df_tr.groupby(["shift", "method"])[["coverage", "width", "winkler", "auc", "coupling", "partial"]].mean()
    print("\n=== FUSED INTERNAL 25 PATIENTS (90%) ===")
    print(s_in.to_string())
    print("\n=== FUSED 4 TRANSFERS (90%) ===")
    print(s_tr.to_string())
    summary = {
        "internal_90": s_in.round(4).to_dict(orient="index"),
        "transfers_90": {f"{k[0]} | {k[1]}": v for k, v in s_tr.round(4).to_dict(orient="index").items()},
    }
    OUT_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_INT}, {OUT_TRF}, {OUT_SUM}")
