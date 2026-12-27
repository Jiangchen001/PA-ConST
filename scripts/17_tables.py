"""Recreate the supplementary LaTeX tables directly from patient-level outputs."""

from pa_const.revision import R, pd, np


def read(name):
    return pd.read_csv(R / (name + ".csv"))


txt = []


def table(title, df, headers, note):
    assert len(headers) == len(df.columns)
    txt.append(
        r"\begin{table}[!ht]\centering\small\caption{"
        + title
        + r"}\begin{tabular}{l"
        + "r" * len(headers)
        + r"}\toprule"
    )
    txt.append(" & ".join(["Group"] + headers) + r"\\\midrule")
    for label, row in df.iterrows():
        values = [str(label).replace("_", " ")]
        for v in row:
            values.append("--" if pd.isna(v) else f"{v:.4f}")
        txt.append(" & ".join(values) + r"\\")
    txt.append(r"\bottomrule\end{tabular}\par\footnotesize " + note + r"\end{table}")


a = read("scores")
s = read("inference")
s = s[s.cohort == "pooled"].copy()
s.index = s.n.astype(str) + " " + s.metric
table(
    "Pooled paired changes after seed averaging.",
    s[["difference", "lo", "hi", "p", "holm"]],
    ["Change", "Lower", "Upper", "Raw $P$", "Holm $P$"],
    "Gated minus uniform. The intervals are pointwise 95\\% patient bootstrap intervals. The last column adjusts over 70 tests. Rounding can mask small differences.",
)
cols = ["all", "Q1", "Q4", "eps50"]
names = ["All", "Q1", "Q4", "EPS-50"]
b = a[(a.n == 1000) & (a.seed == 42)]
table(
    "Shared-gradient and loss controls for 1,000 genes.",
    b.groupby("method")[cols].mean(),
    names,
    "Seed 42. Gate25 and gate75 block the bottom 25\\% and 75\\%, respectively. Q4low adds Q1. Weighted applies the hybrid coefficients to the whole loss.",
)
txt.append(r"\clearpage")
z = read("encoders").query("method=='Ridge' and n==1000")
table(
    "Ridge encoder comparisons.",
    z.groupby("encoder")[cols].mean(),
    names,
    "Each encoder has its own training EPS ranking. Only the all-gene column uses identical gene sets across encoders within a fold.",
)
table(
    "Retrieval and transformer adaptations.",
    read("architectures").groupby("method")[cols].mean(),
    names,
    "Both use the same training-defined 1,000 genes and Phikon-v2 embeddings as the spatial adapter.",
)
g = read("budget").groupby("method")[cols].mean()
table(
    "Original training budget on corrected 3,000-gene panels.",
    g,
    names,
    "One paired seed per patient. The wider network is trained for 65 epochs.",
)
f = read("fixed_panel").groupby("gene").pcc.agg(["mean", "median", "min", "max"])
table(
    "Fixed-panel Ridge correlations across patients.",
    f,
    ["Mean", "Median", "Minimum", "Maximum"],
    "CD68 was evaluable in 21 patients. All other markers were evaluable in 25. This panel was chosen for sensitivity analysis.",
)
txt.append(r"\clearpage")
i = read("intervals").query("level==.90")
table(
    "Intervals and post hoc comparisons at matched coverage or width.",
    i.groupby("method")[
        ["coverage", "width", "winkler", "width90", "coverage3", "auc"]
    ].mean(),
    ["Coverage", "Width", "Score", "Width90", "Coverage3", "AUC"],
    r"Patient averages. Ale uses the raw detached standard deviation. AleOOD and AleOODLocal add OOD and neighbor magnitude using the fitted fusion coefficients. Global includes EPS. Local adds prototype weighting. RidgeReverse reverses cyclic calibration assignment and changes the training panel. Ensemble uses three gated fits. Dropout uses ten stochastic draws around the deterministic center. TissueProxy bins predicted 15-neighbor spatial spread into four calibration strata with pooled standardized residuals. K and bw denote center count and bandwidth multiplier.",
)
t = read("transfer")
t["group"] = t.target.str.replace("visium_", "") + " " + t.method
table(
    "Transfer from a fixed source fold.",
    t.groupby("group")[["all", "coverage", "width", "winkler", "auc"]].mean(),
    ["PCC", "Coverage", "Width", "Score", "AUC"],
    "HER2ST is the source for cSCC and BRCA. BRCA is the source for CRC and external breast specimens. PCC is the mean over evaluable source genes. No target outcome enters the predictor or calibrator.",
)
txt.append(r"\clearpage")
d = read("discovery").query("family=='spot'").copy()
d["group"] = (
    d["filter"].str.replace(r"Random\d+", "Random", regex=True)
    + " "
    + d.keep.astype(str)
)
table(
    "Section-level agreement with measured expression.",
    d.groupby("group")[["precision", "fdp", "recall", "f1", "ari", "nmi"]].mean(),
    ["Precision", "FDP", "Recall", "F1", "ARI", "NMI"],
    "Means across 20 eligible sections. Random rows also average over 20 draws per section. A dash denotes an unevaluated metric. Width uses confidence based on relative interval half-width.",
)
g = d[(d.keep != 500) & d["filter"].isin(["All", "EPS", "Joint"])].copy()
g["key"] = g.cohort.str.replace("visium_", "") + " " + g["filter"]
table(
    "Trade-offs by cohort at a fixed reference size.",
    g.groupby("key")[["reference", "called", "fdp", "recall", "f1"]].mean(),
    ["Reference", "Calls", "FDP", "Recall", "F1"],
    "Reference and calls are mean counts per eligible section. EPS and Joint retain one quarter of the genes.",
)
txt.append(
    r"""\clearpage
\section*{Machine-readable file index}
\begin{tabular}{ll}\toprule
File & Unit or interpretation\\\midrule
\texttt{splits.csv} & Section, fold, donor and role\\
\texttt{panels.csv} & Training variance rank, EPS and panel-specific ranks\\
\texttt{scores.csv} & Patient, panel, spatial model, seed and timing\\
\texttt{patient\_deltas.csv} & Patient contrasts after seed averaging\\
\texttt{inference.csv} & Pooled and cohort comparisons, including unfavorable estimates\\
\texttt{budget.csv} & Wider spatial model, 65 epochs\\
\texttt{grad.csv} & Individual sampled training updates\\
\texttt{trajectory.csv} & Update means, dispersion and sign frequency\\
\texttt{encoders.csv} & Encoder-specific Ridge fits and reverse split\\
\texttt{architectures.csv} & Retrieval and transformer controls\\
\texttt{fixed\_panel.csv} & Individual marker correlations under Ridge\\
\texttt{profile.csv} & Single cSCC image-to-interval timing and allocated memory\\
\texttt{risk.csv} & Inner scale coefficients and elapsed time\\
\texttt{intervals.csv} & Patient, method and target coverage\\
\texttt{bygene.csv} & Test gene coverage and full width for local intervals\\
\texttt{transfer.csv} & Target patient or specimen and source model\\
\texttt{discovery.csv} & Section, testing unit, filter and retained gene count\\
\texttt{regions.csv} & Annotated region size, coverage and width\\
\texttt{markers.csv} & Measured versus gated marker outcomes when in the panel\\
\bottomrule\end{tabular}
\paragraph{Reading the files.} The columns cohort and fold identify an outer split. Within a split, the gene identifier links panel and coverage rows. Spatial model names distinguish the uniform and gated networks from the Ridge, NLL and adapted baselines. Gene-level EPS is a training feature. Neither the observed per-gene test coverage nor the oracle ranking should be used to choose a panel for a new specimen. The gradient slide index is zero-based in the ordered training list. Timing fields are seconds and peak allocated GPU memory is in decimal MB.
\end{document}"""
)
(R / "tables.tex").write_text("\n".join(txt), encoding="utf8")

