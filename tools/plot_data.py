"""Deterministic coordinates for the MATLAB figures. All input data are local."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import itertools

import contrasts as c
import landscape as land
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

RESULTS = ROOT / "results"


def save(frame, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        folder / (name + ".csv"), float_format="%.14g", index=False, lineterminator="\n"
    )


def contrast(folder):
    df = pd.read_csv(RESULTS / "contrasts.csv")
    assert df.shape[0] == 5000
    eq = df[df.profile == "isotropic"].groupby("ratio").mean(numeric_only=True)
    z = pd.DataFrame(
        {
            "ratio": eq.index,
            "assignment": eq.true_b / eq.true_a,
            "edge": eq.true_bb / eq.true_aa,
        }
    )
    save(z, folder, "angular")
    # Include the exact experimental abscissae when drawing the theory
    # lines. In particular, the labels at 75.75 use the model at 75.75.
    ratios = np.union1d(np.geomspace(1.0, 300.0, 121), z.ratio.to_numpy())
    one = np.array([c.beta(0.1 * r) for r in ratios]) / c.beta(0.1)
    save(
        pd.DataFrame({"ratio": ratios, "assignment": one, "edge": one * one}),
        folder,
        "angular_exact",
    )
    d = df[(df.profile == "diagonal") & (df.ratio > 1)]
    b = pd.DataFrame({"ratio": np.unique(d.ratio)})
    for name in ("unscaled", "estimated"):
        vals = d.groupby(["ratio", "count"])[name + "_bb"]
        assert (vals.count() == 100).all()
        b[name] = vals.mean().groupby(level=0).mean().to_numpy()
        b[name + "_se"] = (
            np.sqrt((vals.var() / 100).groupby(level=0).sum()).to_numpy() / 5
        )
    save(b, folder, "angular_diagonal")


def framework(folder):
    # First run of the first unequal-power cell with 6 observations per group.
    # No class information enters the data shown in the diagram.
    seed, arrays, _, _, _, _ = land.design(1, 0, 0)
    x = arrays[1]
    stats = land.model.orthogonal_scores(x, land.K, land.R)
    pred, _, prior, report = land.cdsl.fit(x, land.K, land.R, seed, stats=stats)
    # Label the cluster of the first input row as 1 for display. K-means
    # can exchange labels across numerical libraries without changing a fit.
    pred = np.bitwise_xor(pred, pred[0])
    sel = report["idx"]
    assert len(sel) == 12 and len(x) == 24 and not report["smooth"]
    order = np.argsort(stats[0])
    s = stats[0][order]
    assert np.array_equal(np.sort(sel), np.sort(order[: len(sel)]))
    save(
        pd.DataFrame({"observation": order + 1, "score": s, "label": pred[order] + 1}),
        folder,
        "reference",
    )
    save(
        pd.DataFrame({"feature": np.arange(1, 101), "profile": prior.d}),
        folder,
        "profile",
    )
    # Re-evaluate the formula on the actual graph nodes, then sort only for display.
    v = land.model.unit(x[sel] / np.sqrt(prior.d))
    val, vec = eigh(v.T @ v)
    transform = vec / np.sqrt(1 + np.maximum(val, 0) * (4 * land.K / len(sel)))
    b = v @ transform
    b /= np.sqrt(np.sum(b * b) / len(b))
    W, _, error = land.model.balance(
        np.abs(b @ b.T), max(0.5, 2 * land.K * land.R / len(sel))
    )
    assert error < 1e-4
    ind = np.argsort(pred[sel], kind="stable")
    w = W.toarray()[np.ix_(ind, ind)]
    save(
        pd.DataFrame(
            np.c_[sel[ind] + 1, pred[sel[ind]] + 1, w],
            columns=["observation", "label"] + [f"w{i + 1}" for i in range(len(sel))],
        ),
        folder,
        "graph",
    )
    if (RESULTS / "landscape.csv").is_file():
        labels = pd.read_csv(RESULTS / "landscape.csv")
        keep = labels[
            (labels.seed == seed)
            & (labels.profile == "diagonal")
            & (labels.method == "CDSL")
        ]
        v = np.array(list(map(int, keep.labels.item()[1:])))
        assert np.array_equal(v, pred) or np.array_equal(1 - v, pred)


def landscape(folder):
    """Three direct ALPCAHUS/CDSL comparisons. One mean per 100 trials."""
    trials = pd.read_csv(RESULTS / "landscape_cases.csv")
    methods = pd.read_csv(
        RESULTS / "landscape.csv", usecols=["profile", "seed", "method", "error"]
    )
    methods = methods.loc[methods.method == "CDSL"]
    native = pd.read_csv(
        RESULTS / "matched.csv",
        usecols=["profile", "seed", "method", "error", "input_sha"],
    )
    native = native.loc[native.method == "ALP20"].merge(
        trials[["profile", "seed", "input_sha"]],
        on=["profile", "seed", "input_sha"],
        validate="one_to_one",
    )
    assert len(native) == len(methods) == 5000
    score = pd.concat([methods, native]).merge(
        trials[["profile", "seed", "ratio", "count"]],
        on=["profile", "seed"],
        validate="many_to_one",
    )
    quantity = pd.read_csv(
        RESULTS / "quantity.csv", usecols=["seed", "ratio", "quiet", "method", "error"]
    )
    rows = []
    for j, tab in enumerate(
        [score[score.profile == p] for p in land.PROFILES] + [quantity], 1
    ):
        field = "count" if j < 3 else "quiet"
        sub = tab[tab.method.isin(["CDSL", "ALP20"])]
        paired = sub.pivot(
            index=["ratio", field, "seed"], columns="method", values="error"
        )
        assert not paired.isna().any().any()
        for (power, num), f in paired.groupby(level=[0, 1]):
            assert len(f) == 100
            rows.append(
                {
                    "experiment": j,
                    "ratio": power,
                    "count": num,
                    "ALPCAHUS": f.ALP20.mean(),
                    "CDSL": f.CDSL.mean(),
                }
            )
    assert len(rows) == 80
    save(pd.DataFrame(rows), folder, "heatmap")


def quasars(folder):
    """Compare the same two groups with and without recentering the cutout."""
    import summarize

    score = summarize.field_data(RESULTS)
    score = score[(score["case"] == "qso") & (score.scope == "all")]
    methods = [
        "KSS",
        "TSC",
        "TSC_spherical",
        "ADSSC",
        "ADSSC_spherical",
        "EKSS16",
        "EKSS64",
        "ALP1",
        "ALP16",
        "ALP64",
        "ALP64_scale",
        "CDSL",
    ]
    rows = []
    for i, method in enumerate(methods, 1):
        tab = score.loc[score.method == method].pivot(
            index="seed", columns="source", values="error"
        )
        assert np.array_equal(tab.index.to_numpy(), 1842200 + np.arange(50))
        assert not tab.isna().any().any()
        for row in tab.itertuples():
            rows.append(
                {
                    "id": i,
                    "seed": row.Index,
                    "supplied": row.supplied,
                    "centered": row.centered,
                }
            )
    save(pd.DataFrame(rows), folder, "quasar")


def pines(folder, cache):
    """Align labels for display only, then invert the first scene permutation."""
    import spectra as sp
    from fetch import DATA, verify
    from scipy.io import loadmat

    seed = 1842100
    verify(
        cache,
        {
            name: sha
            for name, sha in DATA.items()
            if name.startswith("indian_pines/") and not name.endswith(".jld")
        },
    )
    source = cache / "public"
    x, y, order = sp.ip(source, seed)
    truth = loadmat(source / "truth.mat")["indian_pines_gt"].astype(int)
    assert truth.shape == (145, 145)
    ref = truth.ravel(order="F")
    assert np.array_equal(ref[ref > 0][order], y + 1)

    def subset(a):
        return a[
            (a["case"] == "pines") & (a.source == "training_mean") & (a.seed == seed)
        ]

    labels = pd.concat(
        [
            subset(pd.read_csv(RESULTS / file))
            for file in ("partitions.csv", "field_labels.csv")
        ]
    )
    stats = pd.concat(
        [
            subset(pd.read_csv(RESULTS / file))
            for file in ("spectra.csv", "field_checks.csv")
        ]
    )
    stats = stats[stats.scope == "all"]
    names = ["EKSS64q", "ALP", "CDSL"]
    maps = [truth]
    scores = []
    for j, name in enumerate(names, 1):
        f = labels[labels.method == name]
        z = sp.decode(f.labels.item())
        assert f.input_sha.item() == land.digest(x)
        metrics, (i, h) = sp.match(y, z, 16)
        aligned = np.zeros_like(ref)
        aligned[np.flatnonzero(ref)[order]] = i[np.argsort(h)][z] + 1
        assert (ref != aligned).sum() == metrics["wrong"]
        for stat in ["error", "miou", "ari", "macro"]:
            assert np.isclose(metrics[stat], stats[stats.method == name][stat].item())
        maps.append(aligned.reshape(truth.shape, order="F"))
        scores.append({"method": j, "error": metrics["error"], "miou": metrics["miou"]})
    runs = []
    for j, matrix in enumerate(maps, 1):
        for line, data in enumerate(matrix, 1):
            indices = np.r_[0, np.flatnonzero(np.diff(data)) + 1, len(data)]
            for lo, hi in itertools.pairwise(indices):
                if data[lo] > 0:
                    runs.append((j, line, lo + 1, hi, int(data[lo])))
    save(
        pd.DataFrame(runs, columns=["panel", "row", "start", "end", "class"]),
        folder,
        "pines_runs",
    )
    save(pd.DataFrame(scores), folder, "pines_scores")


def recovery(folder):
    """Paired reductions from the two one-factor pooling controls in Table 5."""
    trials = pd.read_csv(RESULTS / "compression.csv", float_precision="round_trip")
    rows = []
    for profile, source in enumerate(("isotropic", "diagonal"), 1):
        for design, sensor in enumerate(("dense", "bands"), 1):
            for m in (16, 32, 64):
                g = trials[
                    (trials.source == source)
                    & (trials.sensor == sensor)
                    & (trials.m == m)
                ]
                if len(g) != 2000 or g.seed.nunique() != len(g):
                    raise ValueError(
                        f"Incomplete or duplicate rows in {source}, {sensor}, m={m}"
                    )
                # Seeds form consecutive blocks of 100 draws per design cell.
                for contrast, key in enumerate(("single_class", "one_power"), 1):
                    difference = g[key] - g["CDSL"]
                    cells = difference.groupby(g.seed // 100)
                    if cells.ngroups != 20 or not cells.count().eq(100).all():
                        raise ValueError("Need 20 complete cells of 100 paired trials")
                    gain = cells.mean().mean()
                    radius = 1.96 * np.sqrt(cells.var().sum() / 100) / 20
                    rows.append(
                        (
                            profile,
                            design,
                            m,
                            contrast,
                            gain,
                            gain - radius,
                            gain + radius,
                        )
                    )
    columns = ["profile", "sensor", "m", "contrast", "gain", "lo", "hi"]
    save(pd.DataFrame(rows, columns=columns), folder, "recovery")


def main():
    global RESULTS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--dest", type=Path, default=ROOT / "outputs" / "matlab" / "data")
    p.add_argument(
        "--only",
        nargs="+",
        choices=["contrast", "framework", "landscape", "quasars", "pines", "recovery"],
    )
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    a = p.parse_args()
    RESULTS = a.results
    with threadpool_limits(limits=1):
        for fn in (contrast, framework, landscape, quasars, pines, recovery):
            if a.only and fn.__name__ not in a.only:
                continue
            if fn is pines:
                fn(a.dest, a.cache)
            else:
                fn(a.dest)
            print(fn.__name__, "complete")


if __name__ == "__main__":
    main()
