"""Historical architecture/training budget with corrected outer-fold gene selection."""

from pa_const.revision import *
from pa_const.models import PAConSTPredictor

rows = []
for c in COHORTS:
    d = Data(c)
    for f in d.folds:
        key = f"{c}_{f.fold_id}"
        info = pd.read_csv(D / f"{key}_genes.csv", keep_default_na=False)
        tr, te = [d.select(ids, info.gene) for ids in (f.train_slides, f.test_slides)]
        for mode in ("uniform", "hybrid_stop"):
            model = PAConSTPredictor(
                1024, 3000, gate_mode=mode, quantile_cutoff=0.5, epochs=65, seed=42
            ).fit(tr, info.eps.values)
            p = np.concatenate([model.predict(s) for s in te])
            rows.append(
                dict(
                    cohort=c,
                    patient=f.test_patients[0],
                    method=mode,
                    **metrics(cat(te), p, info.eps.values),
                )
            )
            print(key, mode, rows[-1]["Q4"])
        pd.DataFrame(rows).to_csv(R / "budget.csv", index=False)
