"""Interval comparisons, including negative controls and patient-specific data."""

import time
from pa_const.revision import *
from pa_const.intervals import *
from pa_const.models.baselines_published import TISSUELocalConformal


def evaluate(c, f, d):
    key = f"{c}_{f.fold_id}"
    file = D / f"{key}_intervals.csv"
    if file.exists():
        return
    while (
        not (D / f"{key}_risk.npz").exists() or not (D / f"{key}_ridge1.npy").exists()
    ):
        time.sleep(5)
    time.sleep(0.2)
    start = time.perf_counter()
    base = dict(cohort=c, patient=f.test_patients[0], fold=f.fold_id)
    panel = pd.read_csv(D / f"{key}_genes.csv", keep_default_na=False).iloc[:1000]
    ca, te = [d.select(ids, panel.gene) for ids in (f.cal_slides, f.test_slides)]
    yc, y = cat(ca), cat(te)
    Xc, Xt = cat(ca, "X"), cat(te, "X")
    loc = local_weights(Xc, Xt)
    gate = np.load(D / f"{key}_gate42.npz")
    p = gate["pred"]
    z = dict(np.load(D / f"{key}_risk.npz"))
    scale = scales(z)
    nll = np.load(D / f"{key}_NLL42.npz")
    u = np.load(D / f"{key}_uniform42.npz")["pred"]
    ridge = np.load(D / f"{key}_ridge0.npy")
    one = np.ones_like(p)
    levels = [0.7, 0.8, 0.9, 0.95]
    rows = []

    def record(name, m, s, local=None, grid=[0.9]):
        for a, h in zip(grid, halfwidths(yc, m, s, grid, local)):
            rows.append(dict(**base, method=name, **diagnostics(y, m[len(yc) :], h, a)))
            if name == "Local" and a == 0.9:
                np.save(D / f"{key}_half.npy", h)
                pd.DataFrame(
                    dict(
                        gene=panel.gene,
                        eps=panel.eps,
                        coverage=(np.abs(y - m[len(yc) :]) <= h).mean(0),
                        width=2 * h.mean(0),
                    )
                ).assign(**base).to_csv(D / f"{key}_bygene.csv", index=False)

    record("Local", p, scale, loc, levels)
    record("Global", p, scale, None, levels)
    record("Split", p, one, None, levels)
    record("NLL", nll["pred"], nll["ale"], None, levels)
    record("Uniform", u, one)
    record("UniformRisk", u, scale, loc)
    record("Ridge", ridge, one)
    record("RidgeRisk", ridge, scale, loc)
    record("Ale", p, gate["ale"])
    record("AleOOD", p, scales(z, "ao"))
    record("AleOODLocal", p, scales(z, "aol"))
    record("Dropout", p, np.load(D / f"{key}_drop.npy"))
    ens = np.stack([np.load(D / f"{key}_gate{i}.npz")["pred"] for i in [42, 123, 2026]])
    record("Ensemble", ens.mean(0), ens.std(0))
    for k, bw in [(4, 1.0), (16, 1.0), (8, 0.5), (8, 2.0)]:
        record(f"K{k}_bw{bw}", p, scale, local_weights(Xc, Xt, k, bw))

    def split(m, sl):
        return np.split(m, np.cumsum([len(s["Y"]) for s in sl])[:-1])

    tis = TISSUELocalConformal().calibrate(ca, split(p[: len(yc)], ca))
    _, _, width, _ = tis.predict_interval(te, split(p[len(yc) :], te))
    rows.append(
        dict(
            **base, method="TissueProxy", **diagnostics(y, p[len(yc) :], width / 2, 0.9)
        )
    )
    cal = d.folds[f.fold_id - 1].test_slides
    train = sorted(set(d.ids) - set(cal) - set(f.test_slides))
    genes = rank_genes(d.stats, train).index[:1000]
    yc, y = [cat(d.select(ids, genes)) for ids in (cal, f.test_slides)]
    r = np.load(D / f"{key}_ridge1.npy")
    record("RidgeReverse", r, np.ones_like(r))
    pd.DataFrame(rows).to_csv(file, index=False)
    print(key, time.perf_counter() - start)


def shifts():
    rows = []
    for c, t in [
        ("her2st", "cscc"),
        ("her2st", "visium_brca"),
        ("visium_brca", "visium_crc"),
        ("visium_brca", "external"),
    ]:
        d = Data(c)
        panel = pd.read_csv(D / f"{c}_0_genes.csv", keep_default_na=False).iloc[:1000]
        ca = d.select(d.folds[0].cal_slides, panel.gene)
        yc = cat(ca)
        patients = (
            Data(t).pt
            if t != "external"
            else {f"GSM777752{i}": f"GSM777752{i}" for i in range(4)}
        )
        for pt in sorted(set(patients.values())):
            pieces = []
            for s in sorted(patients):
                if patients[s] != pt:
                    continue
                path = D / f"shift_{c}_{t}_{s}.npz"
                while not path.exists():
                    time.sleep(3)
                pieces.append(dict(np.load(path)))
            y = cat(pieces, "y")
            z = pieces[0].copy()
            for k in ["o", "l", "a", "pred", "nll", "std"]:
                z[k] = np.concatenate(
                    [z[k][: len(yc)]] + [v[k][len(yc) :] for v in pieces]
                )
            p = z["pred"]
            loc = local_weights(cat(ca, "X"), cat(pieces, "X"))
            for name, m, s, local in [
                ("Split", p, np.ones_like(p), None),
                ("Global", p, scales(z), None),
                ("Local", p, scales(z), loc),
                ("NLL", z["nll"], z["std"], None),
            ]:
                h = next(halfwidths(yc, m, s, [0.9], local))
                rows.append(
                    dict(
                        source=c,
                        target=t,
                        patient=pt,
                        method=name,
                        **metrics(y, m[len(yc) :], panel.eps.values),
                        ridge_all=np.nanmean(corr(y, cat(pieces, "ridge"))),
                        **diagnostics(y, m[len(yc) :], h, 0.9),
                    )
                )
            print(c, t, pt)
    pd.DataFrame(rows).to_csv(R / "transfer.csv", index=False)


if __name__ == "__main__":
    for c in COHORTS:
        d = Data(c)
        for f in d.folds:
            evaluate(c, f, d)
    for k in ("intervals", "bygene"):
        pd.concat(
            [
                pd.read_csv(p, keep_default_na=False)
                for p in sorted(D.glob("*_" + k + ".csv"))
            ]
        ).to_csv(R / (k + ".csv"), index=False)
    shifts()
