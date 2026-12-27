"""Fit a scale proxy inside outer training only. Calibration labels are never passed here."""

from pa_const.revision import *
from pa_const.matched import learn, infer, pack, torch
from pa_const.uncertainty import OODEPSRiskScorer
from pa_const.models import RidgePredictor
import time


def fit_inner(tr, patients):
    inner = [s for s in tr if patients[s["slide_id"]] != min(patients.values())]
    val = [s for s in tr if patients[s["slide_id"]] == min(patients.values())]
    assert inner and val
    e = eps(inner)
    model, _ = learn(pack(inner), e, "gate", 42)
    p, a = infer(model, pack(inner))
    v, b = infer(model, pack(val))
    idx = np.random.default_rng(42).permutation(len(p))[:2000]
    risk = OODEPSRiskScorer().fit_reference(
        cat(inner, "X")[idx], np.abs(cat(inner)[idx] - p[idx]), e, a[idx]
    )
    risk.fit_weights(cat(val, "X"), cat(val), v, ale_cal=b)
    return risk


def features(risk, sl, ale):
    c = risk.get_components(cat(sl, "X"), ale)
    return dict(
        g=c["r_gene"], o=c["d_ood"], l=c["v_morph"], a=c["ale_z"], coef=risk.alpha_
    )


def external(genes):
    out = []
    for path in sorted(D.glob("GSM*.npz")):
        z = np.load(path)
        idx = pd.Index(z["genes"]).get_indexer(genes)
        y = z["Y"][:, idx]
        y[:, idx < 0] = 0
        out.append(dict(X=z["X"], Y=y, coords=z["coords"], slide_id=path.stem))
    assert len(out) == 4
    return out


SHIFTS = {"her2st": ["cscc", "visium_brca"], "visium_brca": ["visium_crc", "external"]}


def go():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for c in COHORTS:
        d = Data(c)
        for f in d.folds:
            key = f"{c}_{f.fold_id}"
            while not (D / f"{key}_scores.csv").exists():
                time.sleep(4)
            genes = pd.read_csv(
                D / f"{key}_genes.csv", keep_default_na=False
            ).gene.values[:1000]
            assert list(genes) == list(rank_genes(d.stats, f.train_slides).index[:1000])
            tr, ca, te = [
                d.select(g, genes)
                for g in (f.train_slides, f.cal_slides, f.test_slides)
            ]
            t = time.perf_counter()
            risk = fit_inner(tr, {s: d.pt[s] for s in f.train_slides})
            a = np.load(D / f"{key}_gate42.npz")["ale"]
            comp = features(risk, ca + te, a)
            np.savez(D / f"{key}_risk.npz", **comp, seconds=time.perf_counter() - t)
            print(key, comp["coef"])
            if f.fold_id == 0 and c in SHIFTS:
                e = eps(tr)
                model, _ = learn(pack(tr), e, "gate", 42)
                nll, _ = learn(pack(tr), e, "NLL", 42)
                ridge = RidgePredictor().fit(tr)
                for dest in SHIFTS[c]:
                    if dest == "external":
                        sl = external(genes)
                    else:
                        target = Data(dest)
                        sl = target.select(target.ids, genes)
                    for s in sl:
                        pack_s = pack(ca + [s])
                        pred, ale = infer(model, pack_s)
                        u, v = infer(nll, pack_s)
                        out = features(risk, ca + [s], ale)
                        np.savez(
                            D / f"shift_{c}_{dest}_{s['slide_id']}.npz",
                            **out,
                            pred=pred,
                            nll=u,
                            std=v,
                            ridge=ridge.predict(s),
                            y=s["Y"],
                            X=s["X"],
                        )
                    print("shift", c, dest)


if __name__ == "__main__":
    go()
