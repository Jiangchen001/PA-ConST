"""Train-only feature panels and Ridge controls. Reverse cyclic calibration is a sensitivity check."""

from pa_const.revision import *
from pa_const.models import RidgePredictor
from pa_const.models.baselines_published import (
    BLEEPPredictor,
    SpatialTransformerPredictor,
)
import sys, time


def predict(model, sl):
    return np.concatenate([model.predict(s) for s in sl])


def main(arch):
    results = []
    fixed = []
    for c in COHORTS:
        for encoder in (
            ["phikon_v2"]
            if arch
            else ["phikon_v2", "phikon", "dinov2_base", "resnet50"]
        ):
            d = Data(c, encoder)
            for f in d.folds:
                base = dict(
                    cohort=c,
                    patient=f.test_patients[0],
                    fold=f.fold_id,
                    encoder=encoder,
                )
                print(base)
                for rev in (
                    [False, True] if not arch and encoder == "phikon_v2" else [False]
                ):
                    cal = d.folds[f.fold_id - 1].test_slides if rev else f.cal_slides
                    train = sorted(set(d.ids) - set(cal) - set(f.test_slides))
                    n = (
                        3000
                        if not arch and not rev and encoder == "phikon_v2"
                        else 1000
                    )
                    genes = rank_genes(d.stats, train).index[:n]
                    tr, ca, te = [
                        d.select(g, genes) for g in (train, cal, f.test_slides)
                    ]
                    y = cat(te)
                    e = eps(tr)
                    if arch:
                        for name, model in [
                            ("BLEEP", BLEEPPredictor(1024, n, epochs=10)),
                            (
                                "Transformer",
                                SpatialTransformerPredictor(
                                    1024, n, d_model=128, epochs=20
                                ),
                            ),
                            (
                                "BLEEP_EPS",
                                BLEEPPredictor(1024, n, epochs=10, use_eps_weight=True),
                            ),
                            (
                                "Transformer_gate",
                                SpatialTransformerPredictor(
                                    1024,
                                    n,
                                    d_model=128,
                                    epochs=20,
                                    gate_mode="hybrid_stop",
                                    quantile_cutoff=0.5,
                                ),
                            ),
                        ]:
                            p = predict(model.fit(tr, e), te)
                            results.append(
                                dict(**base, method=name, n=n, **metrics(y, p, e))
                            )
                        continue
                    m = RidgePredictor().fit(tr)
                    p = predict(m, ca + te)
                    for k in sorted(set([1000, n])):
                        results.append(
                            dict(
                                **base,
                                method="reverse" if rev else "Ridge",
                                n=k,
                                mean_eps=e[:k].mean(),
                                **metrics(y[:, :k], p[-len(y) :, :k], e[:k]),
                            )
                        )
                    if encoder == "phikon_v2":
                        key = f"{c}_{f.fold_id}"
                        np.save(D / f"{key}_ridge{int(rev)}.npy", p[:, :1000])
                        if not rev:
                            aa, bb = [
                                d.select(ids, PANEL) for ids in (train, f.test_slides)
                            ]
                            fp = predict(RidgePredictor().fit(aa), bb)
                            for gene, r in zip(PANEL, corr(cat(bb), fp)):
                                fixed.append(dict(**base, gene=gene, pcc=r))
            pd.DataFrame(results).to_csv(
                R / ("architectures.csv" if arch else "encoders.csv"), index=False
            )
            if fixed:
                pd.DataFrame(fixed).to_csv(R / "fixed_panel.csv", index=False)


if __name__ == "__main__":
    main("arch" in sys.argv)
