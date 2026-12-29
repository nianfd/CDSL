"""Reconstruct the paired error reductions for the held-out quasar panel.

Rows of the loss matrix represent independently drawn training partitions.
Columns are test spectra, each scored by all partitions. The paired bootstrap
resamples both dimensions, keeping 200 test spectra from each group.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 31842001
REPS = 20_000
ARMS = ("ALP64_refit", "CDSL_refit", "CDSL")


def decode(text):
    assert text[0] == "p"
    return np.array([int(c, 16) for c in text[1:]], dtype=int)


def lookup(y, z, classes):
    counts = np.bincount(classes * y + z, minlength=classes**2).reshape(
        classes, classes
    )
    a, b = linear_sum_assignment(-counts)
    return b, a[b.argsort()]


def resample(loss):
    """20,000 paired replicates for all methods, using integer counts."""
    rng = np.random.default_rng(SEED)
    draws = []
    batch = 500

    def weights(n):
        ix = rng.integers(0, n, size=(batch, n)) + n * np.arange(batch)[:, None]
        return np.bincount(ix.ravel(), minlength=batch * n).reshape(batch, n)

    while len(draws) * batch < REPS:
        a = weights(50)
        b = np.hstack((weights(200), weights(200)))
        draws.append(np.stack([np.sum((a @ l) * b, axis=1) for l in loss]))
    return np.hstack(draws)[:, :REPS] * (100 / (50 * 400))


def quasar(results, analysis):
    f = pd.read_csv(analysis / "heldout_qso.csv")
    records = pd.read_csv(results / "partitions.csv")
    fits = records.loc[records.case == "qso"].set_index(["source", "seed", "method"])
    obj = pd.read_csv(results / "selection_qso.csv")
    idx_sha = obj[obj.case == "original"].set_index(["source", "seed"])
    legacy = pd.read_csv(results / "spectra.csv")
    distances = legacy[legacy.case == "qso"].set_index(["source", "seed", "method"])
    assert len(f) == 300 and set(f.method) == set(ARMS)
    assert (f.n_train == 800).all() and (f.n_test == 400).all()
    assert f.groupby("source").panel_sha.nunique().eq(1).all()
    assert f.panel_sha.nunique() == 2
    truth = np.repeat([0, 1], 200)
    summary = []
    for mode in ["supplied", "centered"]:
        arr = np.empty((len(ARMS), 50, 400))
        for k, name in enumerate(ARMS):
            panel = f[(f.source == mode) & (f.method == name)].sort_values("seed")
            assert panel.seed.to_list() == list(range(1842200, 1842250))
            for i, r in enumerate(panel.itertuples()):
                rng = np.random.default_rng(r.seed)
                ids = np.concatenate(
                    [j * 2500 + rng.choice(2500, 400, replace=False) for j in range(2)]
                )[rng.permutation(800)]
                assert (
                    sha256(ids.astype("<i8").tobytes()).hexdigest()
                    == idx_sha.loc[mode, r.seed].index_sha
                )
                targets = ids // 2500
                z, h = decode(r.train_labels), decode(r.test_labels)
                assert set(z) <= {0, 1} and set(h) <= {0, 1}
                if name == "CDSL":
                    z0 = decode(fits.loc[mode, r.seed, "CDSL"].labels)
                    assert np.array_equal(z, z0) or np.array_equal(z, 1 - z0)
                else:
                    prior = distances.loc[mode, r.seed, name.split("_")[0]].span_error
                    assert abs(prior - r.span_error) < 1e-9
                order, mapping = lookup(targets, z, 2)
                np.testing.assert_array_equal(order, decode(r.train_map))
                assert abs(100 * np.mean(mapping[z] != targets) - r.train_ce) < 1e-9
                err = mapping[h] != truth
                assert int(err.sum()) == r.test_wrong
                assert abs(100 * err.mean() - r.test_ce) < 1e-9
                assert abs(adjusted_rand_score(truth, h) - r.test_ari) < 1e-9
                arr[k, i] = err
        boot = resample(arr)
        ce = arr.mean(axis=2) * 100
        for k, name in enumerate(ARMS):
            lo, hi = np.quantile(boot[0] - boot[k], [0.025, 0.975])
            diff = ce[0] - ce[k]
            summary.append(
                {
                    "source": mode,
                    "method": name,
                    "error": ce[k].mean(),
                    "sd": ce[k].std(ddof=1),
                    "gain": diff.mean(),
                    "lower": lo,
                    "upper": hi,
                    "wins": int((diff > 0).sum()),
                }
            )
    return pd.DataFrame(summary)


def residuals(results, analysis):
    a = pd.read_csv(results / "ablation.csv")
    cases = pd.read_csv(results / "landscape_cases.csv")
    paired = a.merge(cases, on=["seed", "profile", "input_sha"], validate="1:1")
    assert len(paired) == 5000 and (paired.CDSL == paired.corrected).all()
    data = paired[paired.profile == "diagonal"].copy()
    data["ordinary"] = 100 * data.residual / data.n
    data["ce"] = 100 * data.CDSL / data.n
    data["diff"] = data.ordinary - data.ce
    cells = data[data.ratio > 1]
    assert len(cells) == 2000
    summary = []
    for source, sel in [
        ("all_powers", data),
        ("unequal", cells),
        ("N2=6", cells[cells["count"] == 6]),
        ("N2>6", cells[cells["count"] > 6]),
    ]:
        g = sel.groupby(["ratio", "count"])["diff"]
        assert g.size().eq(100).all()
        reduction = float(g.mean().mean())
        se = float(np.sqrt((g.var() / g.size()).sum()) / g.ngroups)
        summary.append(
            {
                "source": source,
                "cells": g.ngroups,
                "reduced": int((g.mean() > 0).sum()),
                "ordinary": sel.ordinary.mean(),
                "cdsl": sel.ce.mean(),
                "reduction": reduction,
                "lo": reduction - 1.96 * se,
                "hi": reduction + 1.96 * se,
                "profile_ordinary": sel.residual_rmse.mean(),
                "profile_cdsl": sel.corrected_rmse.mean(),
            }
        )
    # The ordinary score variant preserves the corrected feature scale.
    old = pd.read_csv(results / "score_checks.csv")
    ini = pd.read_csv(results / "initialization.csv")
    s0 = old[old.case == "init"].merge(
        ini[["seed", "ratio"]].drop_duplicates(), on="seed"
    )
    s1 = old[old.case == "grid"].merge(
        cases[["profile", "seed", "ratio"]].rename(columns={"profile": "source"}),
        on=["source", "seed"],
        validate="1:1",
    )
    both = pd.concat([s0[s0.ratio > 1], s1[s1.ratio > 1]], ignore_index=True)
    assert len(both) == 4900
    # Compare complete partitions after canonicalizing the two label names.
    joined = []
    for area, records in (
        ("grid", pd.read_csv(results / "landscape.csv")),
        ("init", ini),
    ):
        records = records[records.method.isin(["CDSL", "ordinary_score"])].copy()
        if area == "init":
            records["profile"] = "isotropic"
        w = records.pivot(index=["seed", "profile"], columns="method", values="labels")
        for r in both[both.case == area].itertuples():
            item = w.loc[r.seed, r.source]
            z0, z1 = (
                np.array(list(item.CDSL[1:])),
                np.array(list(item.ordinary_score[1:])),
            )
            joined.append(bool((z0 == z1).all() or (z0 != z1).all()))
    print(
        "Same partition after changing the ranking rule:",
        sum(joined),
        "of",
        len(joined),
    )
    certificates = pd.read_csv(analysis / "score_stability.csv")
    matched = certificates.merge(
        both[["case", "source", "seed"]], on=["case", "source", "seed"], validate="1:1"
    )
    assert len(matched) == 4900
    low = matched.distortion < matched[["corrected_radius", "ordinary_radius"]].max(
        axis=1
    )
    assert np.array_equal(low, matched.certified.astype(bool))
    assert matched[low].identical.all()
    print(
        "Certified selections:", low.sum(), "Observed matches:", matched.identical.sum()
    )
    return pd.DataFrame(summary)


def pixels(results):
    # Panel 1 is an exact run-length encoding of the public ground truth.
    img = np.zeros((145, 145), dtype=int)
    runs = pd.read_csv(ROOT / "figures/matlab/data/pines_runs.csv")
    for p, i, start, end, k in runs.itertuples(index=False, name=None):
        if p == 1:
            img[i - 1, start - 1 : end] = k
    flat = img.ravel(order="F")
    fg = np.flatnonzero(flat)
    assert len(fg) == 10249
    base = pd.read_csv(results / "spectra.csv")
    base = base[base.source == "training_mean"].set_index(["seed", "method", "scope"])
    raw = pd.read_csv(results / "partitions.csv")
    raw = raw[
        (raw.source == "training_mean") & raw.method.isin(["CDSL", "CDSL_span", "ALP"])
    ]
    stats = []
    for r in raw.itertuples():
        order = fg[np.random.default_rng(r.seed).permutation(len(fg))]
        y = flat[order] - 1
        x1, x2 = np.unravel_index(order, img.shape, order="F")
        indicator = np.zeros((147, 147), dtype=bool)
        indicator[1 + x1[:2500], 1 + x2[:2500]] = True
        touching = np.logical_or.reduce(
            [indicator[x1 + i, x2 + j] for i in range(3) for j in range(3)]
        )
        hold = np.arange(len(y)) >= 2500
        assert hold[~touching].all()
        z = decode(r.labels)
        _, perm = lookup(y[:2500], z[:2500], 16)
        wrong = perm[z] != y
        for case, mask in [
            ("training", ~hold),
            ("fixed", hold),
            ("no_adjacent", ~touching),
        ]:
            ari = adjusted_rand_score(y[mask], z[mask])
            if case != "no_adjacent":
                row = base.loc[r.seed, r.method, case]
                assert int(wrong[mask].sum()) == int(row.wrong)
                assert abs(ari - row.ari) < 1e-10
            stats.append(
                {
                    "seed": r.seed,
                    "scope": case,
                    "method": r.method,
                    "n": mask.sum(),
                    "error": wrong[mask].mean() * 100,
                    "ari": ari,
                }
            )
    part = pd.DataFrame(stats)
    paired = []
    for case, group in part.groupby("scope"):
        for metric in ["error", "ari"]:
            frame = group.pivot(index="seed", columns="method", values=metric)
            for name in ("CDSL", "CDSL_span"):
                diff = (frame.ALP - frame[name]) * (1 if metric == "error" else -1)
                assert len(diff) == 10
                w = student.ppf(0.975, 9) * diff.std(ddof=1) / np.sqrt(10)
                paired.append(
                    {
                        "scope": case,
                        "metric": metric,
                        "method": name,
                        "baseline": frame.ALP.mean(),
                        "cdsl": frame[name].mean(),
                        "gain": diff.mean(),
                        "lo": diff.mean() - w,
                        "hi": diff.mean() + w,
                        "wins": int((diff > 0).sum()),
                    }
                )
    return pd.DataFrame(paired), part.sort_values(["seed", "scope", "method"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--dest", type=Path, default=ROOT / "outputs" / "tables")
    parser.add_argument(
        "--analysis", type=Path, help="Directory with the two replay records"
    )
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled")
    results = opts.results.resolve()
    analysis = opts.analysis or results.parent / "analysis"
    manifest = analysis / "SHA256SUMS"
    if manifest.is_file():
        hashes = {
            name: val
            for val, name in (
                l.split() for l in manifest.read_text(encoding="utf8").splitlines()
            )
        }
        for source in ("heldout_qso.csv", "score_stability.csv"):
            assert (
                sha256((analysis / source).read_bytes()).hexdigest() == hashes[source]
            ), source
    if opts.dest.resolve().is_relative_to(results):
        parser.error("Use a separate output directory")
    stats, splits = pixels(results)
    queries = quasar(results, analysis)
    estimates = residuals(results, analysis)
    opts.dest.mkdir(exist_ok=True, parents=True)
    for tag, values in [
        ("quasar_transfer", queries),
        ("pines_transfer", stats),
        ("pines_heldout_splits", splits),
        ("residual_pairs", estimates),
    ]:
        values.to_csv(
            opts.dest / (tag + ".csv"),
            index=False,
            float_format="%.12g",
            lineterminator="\n",
        )
        if tag != "pines_heldout_splits":
            print(values.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
