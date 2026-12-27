"""Fixed-family directional discovery agreement and tissue-level sensitivity analyses."""

import time
from scipy.stats import ttest_ind, rankdata, spearmanr
from statsmodels.stats.multitest import multipletests
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from pa_const.revision import *


def calls(y, group):
    a, b = y[group == 1], y[group == 0]
    p = ttest_ind(a, b, equal_var=False, axis=0).pvalue
    return multipletests(np.nan_to_num(p, nan=1.0), 0.05, method="fdr_bh")[0] * np.sign(
        a.mean(0) - b.mean(0)
    )


def agreement(ref, pred, mask):
    called = (pred != 0) & mask
    tp = ((pred == ref) & called).sum()
    nr, nc = (ref != 0).sum(), called.sum()
    return dict(
        reference=nr,
        called=nc,
        tp=tp,
        precision=tp / nc if nc else np.nan,
        fdp=1 - tp / nc if nc else np.nan,
        recall=tp / nr if nr else np.nan,
        f1=2 * tp / (nr + nc) if nr + nc else np.nan,
    )


def annotation(labels):
    x = np.char.lower(np.array(labels, str))
    return np.array(
        [
            (
                -1
                if a in ("undetermined", "artefact", "uncertain", "exclude", "nan", "")
                else int(any(t in a for t in ("cancer", "tumor", "dcis")))
            )
            for a in x
        ]
    )


def blocks(xy, g, y, p, size):
    # Exclude mixed blocks from neither arm: use the dominant annotated label and its spots.
    ij = np.floor((xy - xy.min(0)) / size).astype(int)
    _, ids = np.unique(ij, return_inverse=True, axis=0)
    vals = []
    for i in np.unique(ids):
        ix = (ids == i) & (g >= 0)
        if ix.sum() < 3:
            continue
        label = int(g[ix].mean() >= 0.5)
        ix &= g == label
        vals.append((label, y[ix].mean(0), p[ix].mean(0)))
    if not vals:
        return
    gg, yy, pp = map(np.array, zip(*vals))
    if min(gg.sum(), len(gg) - gg.sum()) >= 3:
        return calls(yy, gg), calls(pp, gg)


def main():
    out, regions, markers = [], [], []
    for c in COHORTS[1:]:
        d = Data(c)
        for f in d.folds:
            key = f"{c}_{f.fold_id}"
            while not (D / f"{key}_intervals.csv").exists():
                time.sleep(4)
            info = pd.read_csv(D / f"{key}_genes.csv", keep_default_na=False).iloc[
                :1000
            ]
            avg = rank_genes(d.stats, f.train_slides).loc[info.gene]
            sl = d.select(f.test_slides, info.gene)
            n = len(cat(sl))
            p = np.load(D / f"{key}_gate42.npz")["pred"][-n:]
            h = np.load(D / f"{key}_half.npy")
            j = 0
            for s in sl:
                y = s["Y"]
                a, b = p[j : j + len(y)], h[j : j + len(y)]
                j += len(y)
                if s["labels"] is None:
                    continue
                lab = s["labels"].astype(str)
                g = annotation(lab)
                base = dict(cohort=c, patient=f.test_patients[0], slide=s["slide_id"])
                print(base, np.unique(g, return_counts=True)[1])
                for region in np.unique(lab):
                    ix = lab == region
                    regions.append(
                        dict(
                            **base,
                            region=region,
                            spots=ix.sum(),
                            coverage=(np.abs(a[ix] - y[ix]) <= b[ix]).mean(),
                            width=2 * b[ix].mean(),
                        )
                    )
                for gene, r in zip(info.gene, corr(y, a)):
                    if gene in PANEL:
                        k = info.index[info.gene == gene][0]
                        markers.append(
                            dict(
                                **base,
                                gene=gene,
                                pcc=r,
                                coverage=(abs(a[:, k] - y[:, k]) <= b[:, k]).mean(),
                                mae=abs(a[:, k] - y[:, k]).mean(),
                            )
                        )
                if min(sum(g == 0), sum(g == 1)) < 10:
                    continue
                families = {"spot": (calls(y, g), calls(a, g))}
                for size in [5, 10]:
                    pair = blocks(s["coords"], g, y, a, size)
                    if pair:
                        families["block" + str(size)] = pair
                e = info.eps.values
                confidence = -b.mean(0) / (abs(a).mean(0) + 0.1)
                scores = {
                    "EPS": e,
                    "Joint": rankdata(e) + rankdata(confidence),
                    "Width": confidence,
                    "Mean": avg["mean"].values,
                    "Variance": avg["var"].values,
                }
                rng = np.random.default_rng(42)
                scores.update({f"Random{i}": rng.random(1000) for i in range(20)})
                for name, score in dict(All=e, **scores).items():
                    for keep in [1000] if name == "All" else [250, 500]:
                        mask = np.zeros(len(e), bool)
                        mask[np.argsort(-score)[:keep]] = 1
                        cluster = {}
                        if not name.startswith("Random"):
                            ids = g >= 0
                            k = len(np.unique(lab[ids]))
                            pred = KMeans(k, n_init=5, random_state=42).fit_predict(
                                a[ids][:, mask]
                            )
                            cluster = dict(
                                ari=adjusted_rand_score(lab[ids], pred),
                                nmi=normalized_mutual_info_score(lab[ids], pred),
                            )
                        for fam, (ref, pr) in families.items():
                            out.append(
                                dict(
                                    **base,
                                    family=fam,
                                    filter=name,
                                    keep=keep,
                                    **agreement(ref, pr, mask),
                                    **cluster,
                                )
                            )
        for rows, k in [(out, "discovery"), (regions, "regions"), (markers, "markers")]:
            pd.DataFrame(rows).to_csv(R / f"{k}.csv", index=False)


if __name__ == "__main__":
    main()
