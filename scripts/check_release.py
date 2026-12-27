"""Check the published tables without access to restricted or raw inputs."""

from pathlib import Path
import pandas as pd
import numpy as np

R = Path("results/revision")


def load(name):
    return pd.read_csv(R / (name + ".csv"))


s = load("splits")
t = s[s.role == "test"]
assert t.spots.sum() == 48436 and len(t) == 61 and t.patient.nunique() == 25
assert (t.patient == t.donor).all()
assert s.groupby(["cohort", "fold", "donor"]).role.nunique().max() == 1
assert s.groupby(["cohort", "fold"]).role.nunique().min() == 3
assert set(s.loc[s.risk_validation, "role"]) == {"train"}
assert (
    s[s.risk_validation].groupby(["cohort", "fold"]).donor.nunique().eq(1).sum() == 25
)
a = load("scores")
assert len(a) == 575
keys = ["patient", "n", "method"]
x = a[a.method.isin(["uniform", "gate"])]
assert x.groupby(keys).seed.nunique().eq(3).sum() == 100
b = x.groupby(keys)[["Q4", "Q1", "all", "eps50", "cv50", "oracle50", "rmse"]].mean()
d = b.xs("gate", level="method") - b.xs("uniform", level="method")
delta = load("patient_deltas").set_index(["patient", "n"]).sort_index()
np.testing.assert_allclose(d.sort_index().values, delta[d.columns].values, atol=1e-7)
res = load("inference")
assert len(res) == 70
for row in res[res.cohort == "pooled"].itertuples():
    z = d.xs(row.n, level="n")[row.metric]
    assert abs(z.mean() - row.difference) < 1e-7 and (z > 0).sum() == row.positive
p = pd.read_csv(R / "panels.csv", keep_default_na=False)
assert p.groupby("patient").gene.nunique().eq(3000).sum() == 25
i = load("intervals")
loc = i[(i.method == "Local") & (i.level == 0.9)].set_index("patient")
assert len(loc) == 25
g = load("bygene").groupby("patient").coverage.mean()
np.testing.assert_allclose(loc.coverage.sort_index(), g.sort_index())
dev = load("discovery")
assert dev[dev.family == "spot"].slide.nunique() == 20
assert dev.groupby(["family", "slide"]).reference.nunique().eq(1).all()
assert (
    load("transfer")
    .groupby(["source", "target", "patient"])
    .method.nunique()
    .eq(4)
    .sum()
    == 21
)
assert len(load("budget")) == 50 and len(load("architectures")) == 100
assert len(load("grad")) == 2700
print(
    "Passed: fold separation, 61 slides, 25 donors, 70 contrasts, intervals, transfer and fixed DE references."
)
