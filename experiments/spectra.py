"""Matched spectral clustering study on QSO and Indian Pines.

All clusterers see the same rows under a given coordinate convention.
The class-centered Indian Pines array is only an input provenance check.
External QSO templates are scored after fitting. They are not model inputs.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from fetch import CODE, DATA, verify
from landscape import HERE, adssc, cdsl, digest, model, writecsv
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

CUBE_SHA = "4052c173e15af3c1e10d90dbf85f44550142f44660da385f2f6336cb93f3d416"
QSO = ("supplied", "centered")
PINES = ("training_mean", "class_mean")


def qso(cache, seed):
    bank = np.random.default_rng(1842000)
    panel = np.random.default_rng(31842000)
    train = np.random.default_rng(seed)
    pools, held = [], []
    for name in ("astroData_z1", "astroData_z2_bal"):
        with h5py.File(cache / (name + ".jld"), "r") as f:
            data = f["Yfull"][()]
        if name.endswith("_bal"):
            data = data[:, 50:-50]
        pool = bank.choice(len(data), 2500, replace=False)
        hold = panel.choice(
            np.setdiff1d(np.arange(len(data)), pool), 200, replace=False
        )
        rows = train.choice(pool, 400, replace=False)
        assert not len(np.intersect1d(rows, hold))
        pools.append(data[rows])
        held.append(data[hold])
    order = train.permutation(800)
    return np.vstack(pools)[order], np.repeat(np.arange(2), 400)[order], np.vstack(held)


def ip(cache, seed, distributed=False):
    lab = loadmat(cache / "truth.mat")["indian_pines_gt"].ravel(order="F")
    shape = lab > 0
    y = lab[shape].astype(int) - 1
    if distributed:
        # Replicate the released matrix exactly, as a separate diagnostic.
        # For the primary study the only information used here is the mask.
        src = cache / "data.jld"
        if src.exists():
            with h5py.File(src, "r") as f:
                a = f["data"][()]
        else:
            mat = loadmat(cache / "original_data.mat")["indian_pines_corrected"]
            raw = mat.reshape(-1, 200, order="F")[shape].astype(float)
            a = raw - np.array([raw[y == k].mean(0) for k in range(16)])[y]
        if digest(a) != CUBE_SHA:
            raise ValueError("Distributed matrix differs from public archive")
    else:
        mat = loadmat(cache / "original_data.mat")["indian_pines_corrected"]
        a = mat.reshape(-1, 200, order="F")[shape].astype(float)
    perm = np.random.default_rng(seed).permutation(len(a))
    x = a[perm]
    if not distributed:
        x = x - x[:2500].mean(0)
    return x, y[perm], perm


def arrays(cache, case, seed, mode):
    if case == "qso":
        x, y, test = qso(cache, seed)
        if mode == "centered":
            x = x - x.mean(1, keepdims=True)
            test = test - test.mean(1, keepdims=True)
        return x, y, 800, 2, 3, test
    x, y, _ = ip(cache, seed, mode == "class_mean")
    return x, y, 2500, 16, 5, None


def match(y, z, k, fixed=None):
    if y.shape != z.shape or not np.isin(z, np.arange(k)).all():
        raise ValueError("Invalid partition")
    a = np.bincount(y * k + z, minlength=k * k).reshape(k, k)
    perm = linear_sum_assignment(-a) if fixed is None else fixed
    i, j = perm
    m, b, n = a.sum(1), a.sum(0), len(y)
    h = a[i, j]

    def pairs(t):
        return (t * (t - 1)).sum() / 2

    ex = pairs(m) * pairs(b) / (n * (n - 1) / 2)
    den = (pairs(m) + pairs(b)) / 2 - ex
    wrong = n - h.sum()
    return {
        "wrong": wrong,
        "error": 100 * wrong / n,
        "miou": 100 * np.mean(h / np.maximum(1, m[i] + b[j] - h)),
        "macro": 100 * np.mean(h / np.maximum(1, m[i])),
        "ari": (pairs(a) - ex) / den if den > 0 else 1.0,
    }, perm


def encode(labels):
    return "p" + "".join(format(int(v), "x") for v in labels)


def decode(text):
    if not text.startswith("p"):
        raise ValueError("Invalid label string")
    return np.array([int(t, 16) for t in text[1:]], dtype=int)


def tasks(cache, work, smoke):
    for case, modes, start, size in (
        ("qso", QSO, 1842200, 50),
        ("pines", PINES, 1842100, 10),
    ):
        for seed in range(start, start + (1 if smoke else size)):
            for mode in modes:
                yield case, seed, mode, cache / "public", work


def key_of(case, seed, mode):
    return f"{case}_{seed}_{mode}"


def vote20(x, n, k, z):
    g = np.abs(model.unit(x[n:]) @ model.unit(x[:n]).T)
    ind = np.argpartition(-g, 19, axis=1)[:, :20]
    sims = np.take_along_axis(g, ind, axis=1)
    onehot = np.eye(k)[z[:n][ind]]
    freq = onehot.sum(1)
    mass = np.einsum("ij,ijl->il", sims, onehot)
    return np.r_[z[:n], (freq + 0.01 * mass).argmax(1)].astype(int)


def tsc_direct(x, seed, q=20):
    """Raw inputs as in tscWrapper, with q=20 for spectra and 24 on the grid."""
    q = min(q, len(x) - 1)
    from scipy.linalg import eigh

    a = np.abs(x @ x.T)
    np.fill_diagonal(a, -1.0)
    ii = np.arange(len(x))[:, None]
    top = np.argpartition(-a, q - 1, axis=1)[:, :q]
    w = np.zeros_like(a)
    w[ii, top] = np.exp(-2 * np.arccos(np.minimum(a[ii, top], 1.0)))
    w += w.T
    inv = np.maximum(w.sum(1), 1e-15) ** (-0.5)
    v = eigh(np.eye(len(x)) - inv[:, None] * w * inv, subset_by_index=(0, 1))[1]
    emb = inv[:, None] * v
    emb /= np.linalg.norm(emb, axis=0)
    return KMeans(2, n_init=1, algorithm="elkan", random_state=seed).fit_predict(emb)


def prepare(item):
    case, seed, mode, cache, root = item
    key = key_of(case, seed, mode)
    x, _, n, k, rank, hold = arrays(cache, case, seed, mode)
    train = x[:n]
    with threadpool_limits(limits=1):
        lab, extend, prior, diagnostic = cdsl.fit(train, k, rank, seed)
        scaled = x / np.sqrt(prior.d)
        z = {}
        if case == "pines":
            z["CDSL"] = np.r_[lab, extend(x[n:])]
            z["CDSL_vote"] = vote20(x, n, k, z["CDSL"])
            z["KM"] = KMeans(k, n_init=10, random_state=seed).fit(train).predict(x)
        else:
            z["CDSL"] = lab
            z["TSC"] = tsc_direct(train, seed)
            z["ADSSC"] = adssc.predict(train, k, seed, eta1=1000.0, standardize=False)
        np.savez(
            root / f"{key}.npz",
            **z,
            nref=len(diagnostic["idx"]),
            gap=diagnostic["gap"],
            smooth=int(diagnostic["smooth"]),
            profile=prior.d,
        )
        for name, labels in z.items():
            np.array(labels, dtype="<i4").tofile(root / f"{key}_{name}.pred")
        manifests = []
        for name, arr in (("raw", x), ("scaled", scaled), ("templates", hold)):
            if arr is None:
                continue
            np.ascontiguousarray(arr, dtype="<f8").tofile(root / f"{key}_{name}.bin")
            manifests.append(digest(arr))
        return " ".join([key, case, str(seed), *manifests])


def score(item):
    case, seed, mode, cache, root = item
    key = key_of(case, seed, mode)
    x, y, n, k, _, _ = arrays(cache, case, seed, mode)
    raw = (root / f"{key}_raw.bin").read_bytes()
    if raw != np.ascontiguousarray(x, dtype="<f8").tobytes():
        raise ValueError(key)
    with np.load(root / f"{key}.npz") as f:
        nref = int(f["nref"])
        gap = float(f["gap"])
        smooth = int(f["smooth"])
        scaled_digest = digest(x / np.sqrt(f["profile"]))
    labels = {}
    for file in sorted(root.glob(key + "_*.pred")):
        name = file.stem[len(key) + 1 :]
        labels[name] = np.fromfile(file, dtype="<i4").astype(int)
    if case == "pines":
        expected = {
            "KM",
            "CDSL",
            "CDSL_vote",
            "EKSS",
            "ALP",
            "EKSS_scale",
            "ALP_scale",
            "CDSL_span",
            "CDSL_span_scale",
        }
    else:
        expected = {
            "TSC",
            "ADSSC",
            "CDSL",
            "EKSS16",
            "EKSS64",
            "ALP16",
            "ALP64",
            "ALP16_scale",
            "ALP64_scale",
            "KSS",
            "ALP1",
        }
    assert set(labels) == expected, (key, set(labels) ^ expected)
    rows, parts = [], []
    for name, z in labels.items():
        meta = {"case": case, "source": mode, "seed": seed, "method": name}
        parts.append(
            dict(
                **meta, labels=encode(z), input_sha=digest(x), scaled_sha=scaled_digest
            )
        )
        main, perm = match(y, z, k)
        main["span_error"] = ""
        if case == "qso":
            dist = np.loadtxt(root / f"{key}_{name}.dist").reshape(2, 2)
            main["span_error"] = np.mean(dist[perm])
        else:
            tr, fixed = match(y[:n], z[:n], k)
            ho = match(y[n:], z[n:], k, fixed)[0]
            for subset, stats in (("training", tr), ("fixed", ho)):
                rows.append(
                    dict(
                        **meta,
                        scope=subset,
                        nref=nref,
                        gap=gap,
                        smooth=smooth,
                        **stats,
                        span_error="",
                    )
                )
        rows.append(
            dict(**meta, scope="all", nref=nref, gap=gap, smooth=smooth, **main)
        )
    return rows, parts


def verify_inputs(a):
    verify(
        a.cache,
        {
            **CODE,
            **{key: val for key, val in DATA.items() if key != "indian_pines/data.jld"},
        },
        True,
    )
    diagnostic = a.cache / "public/data.jld"
    if diagnostic.is_file():
        verify(a.cache, {"indian_pines/data.jld": DATA["indian_pines/data.jld"]}, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--project", type=Path, default=HERE / "julia")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    p.add_argument("--stage", choices=["prepare", "fit", "score", "all"], default="all")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    a.work.mkdir(exist_ok=True, parents=True)
    verify_inputs(a)
    jobs = list(tasks(a.cache, a.work, a.smoke))
    if a.stage in ("all", "prepare"):
        lines = []
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for j, item in enumerate(pool.map(prepare, jobs), 1):
                lines.append(item)
                if j % 10 == 0 or j == len(jobs):
                    print("prepared", j, len(jobs), flush=True)
        (a.work / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    if a.stage in ("all", "fit"):

        def launch(i):
            subprocess.run(
                [
                    a.julia,
                    "--threads=1",
                    f"--project={a.project}",
                    HERE / "spectra.jl",
                    a.work,
                    a.cache / "raw",
                    str(i),
                    str(a.workers),
                ],
                check=True,
            )

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(launch, range(a.workers)))
    if a.stage in ("all", "score"):
        records = []
        parts = []
        for spec in jobs:
            rows, part = score(spec)
            records.extend(rows)
            parts.extend(part)
        a.out.mkdir(parents=True, exist_ok=True)
        suf = "_demo" if a.smoke else ""
        writecsv(a.out / f"spectra{suf}.csv", records)
        writecsv(a.out / f"partitions{suf}.csv", parts)
        print("scored", len(parts), "partitions", flush=True)


if __name__ == "__main__":
    main()
