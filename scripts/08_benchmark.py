"""Primary repeated-seed benchmark, diagnostics and prediction caches."""

import time
from pa_const.revision import *
from pa_const.matched import learn, infer, pack, torch
from pa_const.models import RidgePredictor


def run(d, f):
    c = d.c
    key = f"{c}_{f.fold_id}"
    target = D / f"{key}_scores.csv"
    if target.exists():
        return
    start = time.perf_counter()
    genes = rank_genes(d.stats, f.train_slides).index[:3000]
    assert len(genes) == 3000
    tr, ca, te = [
        d.select(g, genes) for g in (f.train_slides, f.cal_slides, f.test_slides)
    ]
    e = eps(tr)
    pd.DataFrame(dict(gene=genes, eps=e)).to_csv(D / f"{key}_genes.csv", index=False)
    train, other = pack(tr), pack(ca + te)
    y = cat(te)
    cv = []
    for patient in f.train_patients:
        valid = [s for s in tr if d.pt[s["slide_id"]] == patient]
        m = RidgePredictor().fit([s for s in tr if d.pt[s["slide_id"]] != patient])
        cv.append(corr(cat(valid), np.concatenate([m.predict(s) for s in valid])))
    count = np.isfinite(cv).sum(0)
    cv = np.divide(
        np.nansum(cv, axis=0), count, out=np.full(len(genes), -2.0), where=count > 0
    )
    rows = []
    base = dict(cohort=c, patient=f.test_patients[0], fold=f.fold_id)
    for n in (1000, 3000):
        for seed in (42, 123, 2026):
            modes = ["uniform", "gate"]
            if seed == 42 and n == 1000:
                modes += [
                    "NLL",
                    "weighted",
                    "shuffle",
                    "random",
                    "Q4",
                    "Q4low",
                    "Q4random",
                    "PCGrad",
                    "GradNorm",
                    "gate25",
                    "gate75",
                ]
            for mode in modes:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                net, diag = learn(train, e[:n], mode, seed)
                pred, ale = infer(net, other)
                sec = time.perf_counter() - t
                mb = (
                    torch.cuda.max_memory_allocated() / 1e6
                    if torch.cuda.is_available()
                    else 0
                )
                if n == 1000 and (
                    mode == "gate" or (seed == 42 and mode in ("uniform", "NLL"))
                ):
                    np.savez(D / f"{key}_{mode}{seed}.npz", pred=pred, ale=ale)
                    if mode == "gate" and seed == 42:
                        np.save(
                            D / f"{key}_drop.npy",
                            np.std(
                                [infer(net, other, True)[0] for _ in range(10)], axis=0
                            ),
                        )
                if diag:
                    pd.DataFrame(
                        diag, columns=["step", "slide_index", "cosine"]
                    ).assign(**base, n=n, seed=seed).to_csv(
                        D / f"{key}_{n}_{seed}_grad.csv", index=False
                    )
                rows.append(
                    dict(
                        **base,
                        n=n,
                        method=mode,
                        seed=seed,
                        seconds=sec,
                        peak_MB=mb,
                        **metrics(y[:, :n], pred[-len(y) :], e[:n], cv[:n]),
                    )
                )
                print(key, n, seed, mode, round(sec, 2), round(rows[-1]["Q4"], 4))
    pd.DataFrame(rows).to_csv(target, index=False)
    print(key, "done", time.perf_counter() - start)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for c in COHORTS:
        d = Data(c)
        for f in d.folds:
            run(d, f)
    for k in ("scores", "grad"):
        pd.concat([pd.read_csv(p) for p in sorted(D.glob("*_" + k + ".csv"))]).to_csv(
            R / (k + ".csv"), index=False
        )
