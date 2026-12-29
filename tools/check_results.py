"""Check archived assignments, data joins, observable contrasts and split isolation.

No cloud or network access. The synthetic checks regenerate planted labels from
the trial seeds. Field checks use the five public files verified by fetch.py.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import contrasts as theory
import landscape as g
import matched
import spectra as sp
import summarize as sm


def binary_check(rows, y, quiet):
    chars = "".join(rows.labels)
    n = len(y)
    raw = np.frombuffer(chars.encode("ascii"), dtype=np.uint8).reshape(len(rows), n + 1)
    assert np.all(raw[:, 0] == ord("b"))
    z = raw[:, 1:] - ord("0")
    assert np.all(z <= 1)
    wrong = z != y
    flip = wrong.sum(1) * 2 > n
    wrong[flip] = ~wrong[flip]
    np.testing.assert_array_equal(rows.wrong, wrong.sum(1))
    np.testing.assert_array_equal(rows.quiet_wrong, wrong[:, quiet].sum(1))
    np.testing.assert_allclose(rows.error, 100 * wrong.mean(1), atol=1e-11)
    assert rows.method.nunique() == len(rows)


def grid(a):
    res = a.results
    info = sm.read(res, "landscape_cases").set_index(sm.AXES)
    assert len(info) == 5000 and info.index.is_unique
    cols = sm.AXES + ["labels", "method", "wrong", "quiet_wrong", "error"]
    df = pd.concat(
        [
            pd.read_csv(res / (f + ".csv"), usecols=cols)
            for f in ("landscape", "matched", "threshold")
        ],
        ignore_index=True,
    )
    assert len(df) == 135000
    records = df.groupby(sm.AXES).indices
    cutoff = sm.read(res, "cutoff")
    assert len(cutoff) == 3000 and set(cutoff.method) == {
        "ALP_q06",
        "ALP_q12",
        "ALP_q24",
    }
    short = cutoff.groupby(sm.AXES).indices
    assert len(short) == 1000
    tested = 0
    mismatches = 0
    for row, col, t, _ in g.all_jobs(False, None):
        seed, x, y, quiet, _, _ = g.design(row, col, t)
        for p in range(2):
            key = (seed, g.PROFILES[p])
            entry = info.loc[key]
            assert entry.ratio == g.RATIOS[row] and entry["count"] == g.COUNTS[col]
            assert entry.n == len(y)
            if g.digest(x[p]) != entry.input_sha:
                mismatches += 1
            rows = df.iloc[records[key]]
            assert len(rows) == 27
            binary_check(rows, y, quiet)
            if len(y) == 24:
                sensitivity = cutoff.iloc[short[key]]
                assert (sensitivity.input_sha == entry.input_sha).all()
                assert (sensitivity.ratio == entry.ratio).all()
                assert len(sensitivity) == 3
                binary_check(sensitivity, y, quiet)
                rerun = sensitivity.loc[
                    sensitivity.method == "ALP_q24", "labels"
                ].item()[1:]
                main = rows.loc[rows.method == "ALP20", "labels"].item()[1:]
                assert rerun == main or rerun == main.translate(
                    str.maketrans("01", "10")
                )
                tested += len(sensitivity)
            tested += len(rows)
    print(
        "Grid labels checked:",
        tested,
        "local input byte differences:",
        mismatches,
        flush=True,
    )
    if a.strict_inputs:
        assert mismatches == 0
    tab = sm.read(res, "theory")
    assert np.allclose(tab.ratio, g.RATIOS)
    one = theory.beta(0.1)
    for row in tab.itertuples():
        b = theory.beta(0.1 * row.ratio)
        np.testing.assert_allclose(
            [row.beta_a, row.beta_b, row.point_ratio, row.pair_ratio],
            [one, b, b / one, (b / one) ** 2],
            rtol=1e-11,
            atol=1e-13,
        )
    sm.simulation_data(res)
    import initialization

    init = sm.read(res, "initialization")
    assert len(init) == 4000 and init.seed.nunique() == 1000
    mismatch = 0
    ordering = {tag: 0 for tag in ("raw_energy", "ordinary_score", "CDSL")}
    matches = dict(ordering)
    for seed, rows in init.groupby("seed"):
        row, t = divmod(int(seed) - initialization.START, 100)
        sid, x, y, quiet = initialization.design(row, t)
        assert sid == seed and np.allclose(rows.ratio, initialization.RATIOS[row])
        assert len(rows) == 4 and rows.input_sha.nunique() == 1
        if g.digest(x) != rows.input_sha.iloc[0]:
            mismatch += 1
        binary_check(rows, y, quiet)
        if row == 0:
            continue
        # Audit the score ordering independently of the split decision.
        # Only the evaluator knows which 12 rows have lower noise.
        corrected, ordinary, *_ = g.model.orthogonal_scores(x, 2, 3)
        scores = {
            "raw_energy": np.sum(x * x, axis=1),
            "ordinary_score": ordinary,
            "CDSL": corrected,
        }
        saved = rows.set_index("method")
        for tag, values in scores.items():
            idx, _ = g.model.select(values, x, 2, 3)
            assert len(idx) == saved.loc[tag, "nref"]
            assert quiet[idx].sum() == saved.loc[tag, "nquiet"]
            ordering[tag] += int(values[quiet].max() < values[~quiet].min())
            matches[tag] += int(len(idx) == quiet.sum() and quiet[idx].all())
    print(
        "All lower-power scores below all higher-power scores (out of 900):", ordering
    )
    print("Exact reference sets with the estimated size (out of 900):", matches)
    print(
        "Initialization labels checked:",
        len(init),
        "local input byte differences:",
        mismatch,
        flush=True,
    )
    if a.strict_inputs:
        assert mismatch == 0
    print("Simulation joins and attenuation law verified.", flush=True)


def quantity(a):
    df = sm.read(a.results, "quantity")
    assert len(df) == 9000 and (df.groupby("seed").size() == 3).all()
    records = df.groupby("seed").indices
    mismatches = 0
    for i, j, t in matched.size_cases(False):
        seed, x, y, quiet = matched.size_design(i, j, t)
        sub = df.iloc[records[seed]]
        assert (sub.quiet == matched.N1[j]).all() and (sub.ratio == g.RATIOS[i]).all()
        assert (sub.n == len(y)).all() and sub.input_sha.nunique() == 1
        if g.digest(x) != sub.input_sha.iloc[0]:
            mismatches += 1
        binary_check(sub, y, quiet)
    print(
        "Varying N1 labels checked:",
        len(df),
        "local input byte differences:",
        mismatches,
        flush=True,
    )
    if a.strict_inputs:
        assert mismatches == 0


def verify_vocabulary(cache):
    import h5py

    means = []
    for name in ("astroData_z1", "astroData_z2_bal"):
        with h5py.File(cache / (name + ".jld"), "r") as f:
            x = f["Yfull"][()]
        if name.endswith("_bal"):
            x = x[:, 50:-50]
        assert x.shape[1] == 181
        means.append(np.abs(x.mean(1)))
    assert means[0].max() < means[1].min()
    print(
        "Supplied QSO |row mean|:",
        [len(v) for v in means],
        means[0].max(),
        means[1].min(),
    )
    mat = loadmat(cache / "original_data.mat")["indian_pines_corrected"]
    lab = loadmat(cache / "truth.mat")["indian_pines_gt"].ravel(order="F")
    x = mat.reshape(-1, 200, order="F")[lab > 0].astype(float)
    y = lab[lab > 0] - 1
    reference = x - np.stack([x[y == k].mean(0) for k in range(16)])[y]
    assert g.digest(reference) == sp.CUBE_SHA
    if (cache / "data.jld").exists():
        with h5py.File(cache / "data.jld", "r") as f:
            np.testing.assert_array_equal(reference, f["data"][()])
    print("Class-wise input reconstruction verified:", sp.CUBE_SHA)


def field(a):
    sp.verify_inputs(a)
    verify_vocabulary(a.cache / "public")
    combined = sm.field_data(a.results)
    labels = pd.concat(
        [
            sm.read(a.results, file)
            for file in ("partitions", "field_labels", "normalized_labels")
        ],
        ignore_index=True,
    )
    assert len(labels) == 2780 and not labels.duplicated(sm.FIELD_KEYS).any()
    numeric = pd.concat(
        [
            sm.read(a.results, file)
            for file in ("spectra", "field_checks", "normalized")
        ],
        ignore_index=True,
    )
    keys = sm.FIELD_KEYS + ["scope"]
    idx = numeric.set_index(keys)
    assert idx.index.is_unique
    count = 0
    wrongsha = 0
    for c, seed, s, cache, _ in sp.tasks(a.cache, None, False):
        x, y, n, k, _, _ = sp.arrays(cache, c, seed, s)
        f = labels[(labels["case"] == c) & (labels.seed == seed) & (labels.source == s)]
        assert f.input_sha.nunique() == 1
        if f.input_sha.iloc[0] != g.digest(x):
            wrongsha += 1
        zs = {}
        for row in f.itertuples():
            pred = sp.decode(row.labels)
            zs[row.method] = pred
            stats = {"all": sp.match(y, pred, k)[0]}
            if c == "pines":
                st, perm = sp.match(y[:n], pred[:n], k)
                stats.update(training=st, fixed=sp.match(y[n:], pred[n:], k, perm)[0])
            for sub, m in stats.items():
                v = idx.loc[(c, s, seed, row.method, sub)]
                np.testing.assert_allclose(
                    [v[key] for key in m], list(m.values()), atol=1e-12, rtol=1e-12
                )
            assert np.isclose(
                adjusted_rand_score(y, pred), stats["all"]["ari"], atol=1e-12
            )
            count += 1
        np.testing.assert_array_equal(zs["CDSL_check"], zs["CDSL"])
    assert count == len(labels) and len(combined) == len(numeric) - 160
    print(
        "Field labels checked:",
        count,
        "local input byte differences:",
        wrongsha,
        flush=True,
    )
    if a.strict_inputs:
        assert wrongsha == 0


def source(a):
    import replay

    replay.verify(a.cache, a.results, a.strict_inputs)
    released = sm.read(a.results, "released")
    assert len(released) == 4000 and released.seed.nunique() == 2000
    for seed, u in released.groupby("seed"):
        assert (u.dimension == 50).all() and u.input_sha.nunique() == 1
        item = u.iloc[0]
        kind = item["case"]
        assert set(u.method) == {"ALP20", "CDSL"}
        n1, n2 = int(item.n1), int(item.n2)
        if kind == "grid":
            assert n1 == 6 and n2 == g.COUNTS[int(item.col) - 1]
            base, reps, cols = 31200000, 50, 5
        else:
            assert kind == "count" and n2 == 500 and n1 == matched.N1[int(item.col) - 1]
            base, reps, cols = 31300000, 25, 6
        assert seed == base + ((item.row - 1) * cols + item.col - 1) * reps + item.trial
        assert item.ratio == g.RATIOS[int(item.row) - 1]
        y = np.repeat(np.arange(2), n1 + n2)
        quiet = np.tile(np.arange(n1 + n2) < n1, 2)
        binary_check(u, y, quiet)
    print("Checked both label vectors on 2,000 notebook-generator trials.", flush=True)


def controls(a):
    from check_controls import verify

    verify(a)


def checksums(a):
    path = a.results / "SHA256SUMS"
    files = set()
    for line in path.read_text(encoding="ascii").splitlines():
        expected, fn = line.split()
        assert Path(fn).name == fn and fn not in files
        assert hashlib.sha256((a.results / fn).read_bytes()).hexdigest() == expected, fn
        files.add(fn)
    assert files == {p.name for p in a.results.glob("*.csv")}
    print("Result hashes:", len(files), "verified", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--strict-inputs",
        action="store_true",
        help="Require byte-identical local floating-point regenerations.",
    )
    p.add_argument(
        "--only",
        nargs="+",
        choices=["checksums", "grid", "quantity", "field", "source", "controls"],
    )
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so checks are active")
    with threadpool_limits(limits=1):
        for fn in (checksums, grid, quantity, field, source, controls):
            if not a.only or fn.__name__ in a.only:
                fn(a)


if __name__ == "__main__":
    main()
