"""Fold-local data and evaluation primitives for the revised experiments."""

from pathlib import Path
import numpy as np
import pandas as pd
from pa_const.data.splits import make_patient_lopo_splits
from pa_const.eps.calc_eps import calc_eps

D = Path("data/revision")
R = Path("results/revision")
R.mkdir(parents=True, exist_ok=True)
COHORTS = ["cscc", "visium_crc", "her2st", "visium_brca"]
PANEL = "EPCAM KRT8 KRT18 KRT19 COL1A1 COL1A2 DCN PTPRC CD3D CD68 MKI67 TOP2A".split()


def rank_genes(stats, train):
    frame = pd.concat([stats[s] for s in train])
    avg = frame.groupby(level=0).sum() / len(train)
    ok = (avg["mean"] > 0.05) & (avg["present"] >= 0.75)
    return avg[ok].sort_values("var", ascending=False, kind="stable")


def corr(y, p):
    a = y - y.mean(0)
    b = p - p.mean(0)
    norm = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.divide(
        (a * b).sum(0), norm, out=np.full_like(norm, np.nan), where=norm > 1e-8
    )


def metrics(y, p, e, cv=None):
    r = corr(y, p)
    i = np.argsort(-e, kind="stable")
    out = dict(
        all=np.nanmean(r),
        valid=np.isfinite(r).sum(),
        eps50=np.nanmean(r[i[:50]]),
        oracle50=np.sort(r[np.isfinite(r)])[-50:].mean(),
        rmse=np.sqrt(((y - p) ** 2).mean()),
    )
    if cv is not None:
        out["cv50"] = np.nanmean(r[np.argsort(-cv)[:50]])
    for j, ix in enumerate(np.array_split(i[::-1], 4)):
        out["Q" + str(j + 1)] = np.nanmean(r[ix])
    return out


class Data:
    def __init__(self, c, encoder="phikon_v2"):
        self.c = c
        z = np.load(f"data/processed/{c}_cohort.npz", allow_pickle=True)
        feat = np.load(f"data/features/{c}_{encoder}.npz")
        self.ids = list(map(str, z["slide_ids"]))
        self.pt = dict(zip(self.ids, map(str, z["patient_ids"])))
        self.folds = make_patient_lopo_splits(self.pt)
        self.stats, self.raw, self.slides = {}, {}, {}
        for i, s in enumerate(self.ids):
            info = np.load(D / f"{c}_{s}.npz")
            self.stats[s] = pd.DataFrame(
                dict(mean=info["mean"], var=info["var"], present=1), index=info["genes"]
            )
            self.raw[s] = np.load(D / f"{c}_{s}.npy", mmap_mode="r")
            self.slides[s] = dict(
                X=feat[s].astype("f"),
                coords=z["array_coords__" + s].astype("f"),
                pixel=z["pixel_coords__" + s],
                labels=z.get("labels__" + s),
                image=str(z["image_paths"][i]),
                slide_id=s,
            )
            assert len(self.raw[s]) == len(self.slides[s]["X"])

    def select(self, ids, genes):
        ret = []
        for s in ids:
            idx = self.stats[s].index.get_indexer(genes)
            y = self.raw[s][:, idx].copy(order="C")
            y[:, idx < 0] = 0
            ret.append(dict(self.slides[s], Y=y))
        return ret


def eps(tr):
    a = np.array([calc_eps(t["X"], t["Y"]) for t in tr])
    return np.nansum(a, 0) / np.maximum(np.isfinite(a).sum(0), 1)


def cat(sl, key="Y"):
    return np.concatenate([s[key] for s in sl])
