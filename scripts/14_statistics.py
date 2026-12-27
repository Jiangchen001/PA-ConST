"""Patient-level paired contrasts. Seed means are formed before any inference."""

import itertools
from statsmodels.stats.multitest import multipletests
from pa_const.revision import *


def contrast(x, rng):
    x = np.asarray(x, float)
    n = len(x)
    if n <= 10:
        null = np.array(list(itertools.product((-1, 1), repeat=n))) @ x / n
        prob = np.mean(abs(null) >= abs(x.mean()) - 1e-12)
    else:
        null = rng.choice([-1.0, 1.0], size=(100000, n)) @ x / n
        prob = (1 + np.count_nonzero(abs(null) >= abs(x.mean()) - 1e-12)) / (
            1 + len(null)
        )
    ci = np.quantile(rng.choice(x, (20000, n)).mean(1), [0.025, 0.975])
    return dict(
        difference=x.mean(),
        positive=(x > 0).sum(),
        patients=n,
        lo=ci[0],
        hi=ci[1],
        p=prob,
    )


def main():
    rng = np.random.default_rng(42)
    a = pd.read_csv(R / "scores.csv")
    cols = ["all", "Q4", "Q1", "eps50", "cv50", "oracle50", "rmse"]
    means = (
        a[a.method.isin(["uniform", "gate"])]
        .groupby(["n", "cohort", "patient", "method"])[cols]
        .mean()
    )
    dif = means.xs("gate", level="method") - means.xs("uniform", level="method")
    dif.to_csv(R / "patient_deltas.csv")
    out = []
    for n, g in dif.groupby(level="n"):
        assert len(g) == 25
        for c, v in [("pooled", g), *g.groupby(level="cohort")]:
            for k in cols:
                out.append(dict(n=n, cohort=c, metric=k, **contrast(v[k], rng)))
    res = pd.DataFrame(out)
    res["holm"] = multipletests(res.p, method="holm")[1]
    res.to_csv(R / "inference.csv", index=False)
    print(
        res[(res.cohort == "pooled") | (res.metric == "Q4")]
        .round(5)
        .to_string(index=False)
    )
    meta = []
    panels = []
    weights = []
    for c in COHORTS:
        d = Data(c)
        for f in d.folds:
            key = f"{c}_{f.fold_id}"
            base = dict(cohort=c, fold=f.fold_id, patient=f.test_patients[0])
            for role, ids in [
                ("train", f.train_slides),
                ("calibration", f.cal_slides),
                ("test", f.test_slides),
            ]:
                for s in ids:
                    meta.append(
                        dict(
                            **base,
                            role=role,
                            slide=s,
                            donor=d.pt[s],
                            spots=len(d.raw[s]),
                            risk_validation=d.pt[s] == min(f.train_patients),
                        )
                    )
            info = pd.read_csv(D / f"{key}_genes.csv", keep_default_na=False)
            assert (
                info.gene.tolist()
                == rank_genes(d.stats, f.train_slides).index[:3000].tolist()
            )
            info["variance_rank"] = np.arange(1, 3001)
            for n in [1000, 3000]:
                info[f"eps_rank_{n}"] = info.eps[:n].rank(
                    ascending=False, method="first"
                )
            panels.append(info.assign(**base))
            z = np.load(D / f"{key}_risk.npz")
            weights.append(
                dict(
                    **base,
                    seconds=float(z["seconds"]),
                    **dict(zip(["intercept", "eps", "ood", "local", "ale"], z["coef"])),
                )
            )
    pd.DataFrame(meta).to_csv(R / "splits.csv", index=False)
    pd.concat(panels).to_csv(R / "panels.csv", index=False)
    pd.DataFrame(weights).to_csv(R / "risk.csv", index=False)
    grad = pd.read_csv(R / "grad.csv")
    grad["negative"] = grad.cosine < 0
    grad.groupby(["cohort", "n", "step"]).agg(
        mean=("cosine", "mean"), sd=("cosine", "std"), negative=("negative", "mean")
    ).to_csv(R / "trajectory.csv")


if __name__ == "__main__":
    main()
