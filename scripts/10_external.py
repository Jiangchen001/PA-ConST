"""Independent breast slides from public NCBI GEO GSE243022_RAW.tar."""

import tarfile, json, os
from pa_const.revision import *
from pa_const.encoders.extract import load_encoder, extract_slide_embeddings
from pa_const.data.visium_loader import _read_10x_mtx
from PIL import Image

root = Path("data/raw/external")
with tarfile.open(root / "GSE243022_RAW.tar") as tar:
    for m in tar:
        if m.name.endswith(".tar.gz"):
            folder = root / m.name.split("_")[0]
            with tarfile.open(fileobj=tar.extractfile(m)) as sub:
                for x in sub:
                    if (
                        x.isfile()
                        and not Path(x.name).name.startswith(".")
                        and Path(x.name).name
                        in {
                            "features.tsv.gz",
                            "barcodes.tsv.gz",
                            "matrix.mtx.gz",
                            "tissue_hires_image.png",
                            "tissue_positions_list.csv",
                            "scalefactors_json.json",
                        }
                    ):
                        folder.mkdir(exist_ok=True)
                        (folder / Path(x.name).name).write_bytes(
                            sub.extractfile(x).read()
                        )
bundle = load_encoder("phikon_v2")
for folder in sorted(root.glob("GSM*")):
    s = folder.name
    mat = _read_10x_mtx(folder)
    pos = pd.read_csv(folder / "tissue_positions_list.csv", header=None, index_col=0)
    pos = pos[pos[1] == 1]
    ids = mat.index.intersection(pos.index)
    mat = mat.loc[ids]
    y = mat.to_numpy(dtype="f", copy=True)
    y = np.log1p(y * (1e4 / np.maximum(1, y.sum(1, keepdims=True))))
    meta = json.loads((folder / "scalefactors_json.json").read_text())
    px = pos.loc[ids, [5, 4]].values * meta["tissue_hires_scalef"]
    coords = pos.loc[ids, [3, 2]].values
    image = folder / "tissue_hires_image.png"
    assert (px >= 0).all() and (px < np.array(Image.open(image).size)).all()
    size = max(
        48,
        min(
            160,
            round(meta["spot_diameter_fullres"] * meta["tissue_hires_scalef"] * 2.5),
        ),
    )
    print(s, y.shape, size)
    X = extract_slide_embeddings(
        image, px, "phikon_v2", patch_size=size, batch_size=16, model_bundle=bundle
    )
    assert np.isfinite(X).all() and np.unique(X, axis=0).shape[0] > 0.95 * len(X)
    np.savez(D / f"{s}.npz", X=X, coords=coords, genes=np.array(mat.columns, str), Y=y)
    del mat, y
