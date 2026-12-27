"""One uncached image-to-interval timing from aligned cSCC raw input."""

import time, importlib
import numpy as np
import torch
from pa_const.revision import Data, rank_genes, eps, cat, R, pd
from pa_const.intervals import local_weights, halfwidths, scales, diagnostics
from pa_const.matched import learn, infer, pack
from pa_const.encoders.extract import load_encoder, extract_slide_embeddings
from pa_const.data import load_cscc_cohort
from pa_const.data.splits import make_patient_lopo_splits
from pathlib import Path

risk = importlib.import_module("11_risk")
torch.set_num_threads(2)
torch.cuda.reset_peak_memory_stats()
times = {}


def tick(name):
    global start
    torch.cuda.synchronize()
    now = time.perf_counter()
    times[name] = now - start
    print(name, times[name])
    start = now


start = time.perf_counter()
records = load_cscc_cohort("data/raw/cscc")
d = Data.__new__(Data)
d.pt = {r.slide_id: r.patient_id for r in records}
d.raw, d.stats, d.slides = {}, {}, {}
f = make_patient_lopo_splits(d.pt)[0]
for r in records:
    x = r.counts_df.to_numpy(dtype="f", copy=True)
    y = np.asfortranarray(np.log1p(x * (1e4 / np.maximum(1, x.sum(1, keepdims=True)))))
    d.raw[r.slide_id] = y
    d.stats[r.slide_id] = pd.DataFrame(
        dict(mean=y.mean(0), var=y.var(0), present=1), index=r.counts_df.columns
    )
genes = rank_genes(d.stats, f.train_slides).index[:1000]
tick("counts")
bundle = load_encoder("phikon_v2")
for r in records:
    h = extract_slide_embeddings(
        r.image_path,
        r.pixel_coords,
        "phikon_v2",
        patch_size=224,
        batch_size=32,
        model_bundle=bundle,
    )
    d.slides[r.slide_id] = dict(X=h, coords=r.array_coords, slide_id=r.slide_id)
    print(r.slide_id, len(h))
del bundle
tick("images")
torch.set_float32_matmul_precision("high")
tr, ca, te = [
    d.select(ids, genes) for ids in (f.train_slides, f.cal_slides, f.test_slides)
]
e = eps(tr)
tick("panel_eps")
net, _ = learn(pack(tr), e, "gate", 42)
p, a = infer(net, pack(ca + te))
tick("mean")
aux = risk.fit_inner(tr, {s: d.pt[s] for s in f.train_slides})
s = scales(risk.features(aux, ca + te, a))
tick("risk")
loc = local_weights(cat(ca, "X"), cat(te, "X"))
h = next(halfwidths(cat(ca), p, s, [0.9], loc))
tick("interval")
times["total"] = sum(times.values())
times["peak_MB"] = torch.cuda.max_memory_allocated() / 1e6
times["coverage"] = (abs(cat(te) - p[-len(h) :]) <= h).mean()
pd.DataFrame([times]).to_csv(R / "profile.csv", index=False)
print(times)
