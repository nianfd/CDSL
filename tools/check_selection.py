"""Check reported labels, membership, repeated draws and sensor pairings offline.

The default check rebuilds planted classes, test draws, sensors and measured
sample identities. --strict-inputs also checks platform-dependent floating
point digests. --replay-mse evaluates the three decoders from the recorded
partitions and new observations, with no refitting of the Julia ensembles.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import compression as cp
import landscape as g
import selection as design
import spectra as sp
from selection_score import digest_indices


def close(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def score(row, y, low, methods):
    ids = np.fromstring(row.ids, dtype=np.int64, sep=" ")
    assert digest_indices(ids) == row.ref_sha
    assert (
        len(ids) == row.nref == len(np.unique(ids))
        and min(ids) >= 0
        and max(ids) < len(y)
    )
    assert len(y) == row.n and row.split == int(row.gap >= 1.5) == int(row.nref < row.n)
    assert np.array_equal(np.bincount(y[ids], minlength=2), [row.class1, row.class2])
    assert low.sum() == row.low_total and low[ids].sum() == row.low_selected
    assert row.dual < 1e-4
    labels = {}
    for name in methods:
        z = sp.decode(getattr(row, name + "_labels"))
        labels[name] = z
        assert len(z) == len(y) and np.isin(z, [0, 1]).all()
        # One optimum on all samples, then the same permutation in both groups.
        miss = z != y
        if miss.sum() > len(y) // 2:
            miss = ~miss
        for suffix, values in (("", miss), ("_low", miss[low]), ("_other", miss[~low])):
            assert abs(100 * values.mean() - getattr(row, name + suffix)) < 1e-9
    if not row.split:
        for name in ("all", "random", "energy"):
            if name in methods:
                assert np.array_equal(labels["CDSL"], labels[name])
    if min(row.class1, row.class2):
        e = np.mean(y[ids] != labels["CDSL"][ids])
        assert abs(100 * min(e, 1 - e) - row.graph_error) < 1e-8
    return ids, labels


def measured(a):
    q = pd.read_csv(a.results / "selection_qso.csv")
    p = pd.read_csv(a.results / "permutation.csv")
    old = pd.read_csv(a.results / "selection_order.csv").set_index("seed")
    geo = pd.read_csv(a.results / "geometry.csv")
    assert len(q) == 200 and len(old) == 10 and len(geo) == 550 and len(p) == 1260
    assert q.groupby(["case", "source"]).seed.nunique().eq(50).all()
    assert q.groupby(["case", "seed"]).index_sha.nunique().eq(1).all()
    assert p.groupby(["case", "source", "seed"]).rep.nunique().eq(6).all()
    keys = ["case", "source", "seed", "input_sha"]
    runs = {k: v.sort_values("rep") for k, v in p.groupby(keys)}
    graphs = {k: v for k, v in geo.groupby(keys)}
    assert len(runs) == 210 and len(graphs) == 110
    methods = ("CDSL", "all", "random", "energy", "ALP_raw", "ALP_scaledunit")
    for row in q.itertuples(index=False):
        x, y, low, proxy, which = design.load(
            (row.case, row.seed, row.source, -1), a.cache
        )
        assert row.index_sha == digest_indices(which) and len(np.unique(which)) == 800
        if a.strict_inputs:
            assert row.input_sha == g.digest(x)
        if row.case == "quartiles":
            assert low.sum() == 400 and np.all(np.bincount(y[low]) == 200)
        ids, _labels = score(row, y, low, methods)
        assert abs(np.median(proxy[ids]) - row.var_med_1) < 1e-10
        key = (row.case, row.source, row.seed, row.input_sha)
        d = runs[key]
        close(d.iloc[0].ce, row.CDSL)
        close(
            d.iloc[1][["ce", "nref", "d_change", "count_changes"]].to_numpy(
                dtype=float
            ),
            [row.order_error, row.order_size, row.order_d, row.order_changed],
        )
        if row.case == "original":
            check_graphs(graphs[key], y, 2, row.CDSL)
    for seed in old.index:
        x, y, n, k, _, _ = sp.arrays(a.cache / "public", "pines", seed, "training_mean")
        obs = old.loc[seed]
        key = ("pines", "training_mean", seed, obs.input_sha)
        if a.strict_inputs:
            assert sp.digest(x) == obs.input_sha
        d = runs[key]
        close(d.iloc[0].ce, obs.original_error)
        close(d.iloc[1].ce, obs.permuted_error)
        assert d.iloc[0].class_counts == " ".join(
            map(str, np.bincount(y[:n], minlength=16))
        )
        check_graphs(graphs[key], y, k, obs.original_error)
    print(
        "Measured data checked: 200 quasar inputs, ten scenes, 550 graphs and 1,050 permutations.",
        flush=True,
    )


def check_graphs(rows, y, k, base):
    assert len(rows) == rows.method.nunique() == 5
    close(rows[rows.method == "CDSL_check"].ce.to_numpy(), base)
    assert rows.omega.between(0, 1.0001).all() and rows.dual.lt(1.0e-4).all()
    for row in rows.itertuples(index=False):
        z = sp.decode(row.labels)
        assert len(z) == len(y)
        close(sp.match(y, z, k)[0]["error"], row.ce)


def grid(a):
    raw = pd.read_csv(a.results / "selection_grid.csv")
    tests = pd.read_csv(a.results / "selection_mse.csv", float_precision="round_trip")
    keys = ["source", "ratio", "seed"]
    assert len(raw) == 7000 and len(tests) == 42000
    assert not raw.duplicated(keys).any()
    assert not tests.duplicated(keys + ["sensor", "m"]).any()
    assert tests.groupby(keys).size().eq(6).all()
    assert tests.groupby(["seed", "sensor", "m"]).sensor_sha.nunique().eq(1).all()
    assert tests.groupby(keys).test_sha.nunique().eq(1).all()
    matched = tests.set_index(keys + ["sensor", "m"]).sort_index()
    methods = ["CDSL", "all", "ALP_scaledunit"]
    assert np.isfinite(tests[methods]).all().all() and tests[methods].gt(0).all().all()
    for count, row in enumerate(raw.itertuples(index=False), 1):
        job = ("grid", row.seed, row.source, design.RATIOS.index(row.ratio))
        x, y, low, _power, d, bases = design.load(job, a.cache)
        ids, labels = score(row, y, low, methods + ["random", "ALP_raw"])
        assert len(x) == 2 * (row.size2 + 6)
        if a.strict_inputs:
            assert g.digest(x) == row.input_sha
        if row.ratio == 1:
            assert np.isnan(row.exact)
        else:
            assert int(np.array_equal(np.sort(ids), np.flatnonzero(low))) == row.exact
        if row.cert_selection:
            assert row.exact and row.gap > row.kappa
        key = (row.source, row.ratio, row.seed)
        clean, noisy = cp.fresh(row.seed, bases, d, row.ratio, row.size2)
        assert clean.shape == noisy.shape == x.shape
        if a.replay_mse:
            scores = g.model.orthogonal_scores(x, 2, 3)
            chosen, metric, _, _ = g.model.parameters(x, 2, 3, scores, "full")
            assert np.array_equal(chosen, ids)
            if a.strict_inputs:
                assert g.digest(metric) == row.scale_sha
            models = {}
            for method in methods:
                at = np.arange(len(y)) if method == "all" else ids
                models[method] = g.model.moments(
                    x, at, labels[method][at], metric, 2, 3
                )[0]
        test_sha = g.digest(noisy)
        for sensor, P in cp.sensors(row.seed):
            entry = matched.loc[(*key, sensor, len(P))]
            assert entry.size2 == row.size2
            if a.strict_inputs:
                assert entry.sensor_sha == g.digest(P) and entry.test_sha == test_sha
            if not row.split:
                assert abs(entry.CDSL - entry["all"]) < 1e-12
            if a.replay_mse:
                z = noisy @ P.T
                for name, prior in models.items():
                    err = np.mean((prior.decode(z, P) - clean) ** 2)
                    assert abs(err - entry[name]) < 5e-8, (
                        key,
                        sensor,
                        name,
                        err,
                        entry[name],
                    )
        if count % 500 == 0:
            print("sweep", count, "of", len(raw), flush=True)
    print("Checked 35,000 partitions and 42,000 paired sensing results.", flush=True)


def smoke(a):
    sizes = {
        "selection_qso": 4,
        "selection_order": 1,
        "selection_grid": 6,
        "selection_mse": 36,
        "selection_stability": 20,
        "geometry": 15,
        "permutation": 30,
    }
    for name, expected in sizes.items():
        d = pd.read_csv(a.results / (name + "_demo.csv"))
        assert len(d) == expected
        if name in ("selection_qso", "selection_grid"):
            for row in d.itertuples(index=False):
                ri = -1 if name == "selection_qso" else design.RATIOS.index(row.ratio)
                data = design.load((row.case, row.seed, row.source, ri), a.cache)
                x, y, low = data[:3]
                assert g.digest(x) == row.input_sha
                controls = ["CDSL", "all", "random", "ALP_raw", "ALP_scaledunit"]
                if ri < 0:
                    controls.append("energy")
                score(row, y, low, controls)
        if name == "selection_mse":
            assert (d[["CDSL", "all", "ALP_scaledunit"]] > 0).all().all()
        if name == "selection_stability":
            assert (d.order_match >= d.order_stable).all()
    print("Selection smoke test passed on seven result files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--only", choices=["measured", "grid"])
    parser.add_argument("--strict-inputs", action="store_true")
    parser.add_argument("--replay-mse", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        raise ValueError("Assertions must be enabled")
    with threadpool_limits(limits=1):
        if a.smoke:
            return smoke(a)
        for fn in (measured, grid):
            if not a.only or a.only == fn.__name__:
                fn(a)


if __name__ == "__main__":
    main()
