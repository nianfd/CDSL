"""Compare ALPCAHUS and CDSL after identical transformations.

All synthetic cells with unequal powers and all unlabelled real-data
preparations are replayed here. The raw ALPCAHUS and full CDSL controls
are recomputed in the same environment as the transformed controls.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
import spectra as sp
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


def features(x, n, k):
    # Same rotation as global_graph. Only the training set enters J and gamma.
    train = g.model.unit(np.ascontiguousarray(x[:n]))
    v, u = eigh(train.T @ train)
    transform = u / np.sqrt(1 + np.maximum(v, 0) * (4 * k / n))
    # Keep the training multiplication the same size as the fitted graph.
    # BLAS can otherwise accumulate a row differently when test rows are added.
    z = train @ transform
    gamma = np.sqrt((z * z).sum() / n)
    if len(x) == n:
        return z / gamma
    return np.vstack((z, g.model.unit(x[n:]) @ transform)) / gamma


def jobs(a):
    for case, seed, mode, cache, work in sp.tasks(a.cache, a.work, a.smoke):
        if mode != "class_mean":
            yield case, seed, mode, cache, work
    for row in range(1, 5):
        for col in range(5):
            for t in range(100):
                if a.smoke and (row, col, t) not in ((1, 0, 0), (2, 3, 1)):
                    continue
                for prof in range(2):
                    yield (
                        "grid",
                        g.SEED + (5 * row + col) * 100 + t,
                        g.PROFILES[prof],
                        None,
                        a.work,
                    )


def data(job):
    case, seed, mode, cache, _ = job
    if case != "grid":
        return sp.arrays(cache, case, seed, mode)
    cell, t = divmod(seed - g.SEED, 100)
    row, col = divmod(cell, 5)
    s, mats, y, quiet, *_ = g.design(row, col, t)
    assert seed == s
    x = mats[g.PROFILES.index(mode)]
    return x, y, len(x), g.K, g.R, quiet


def controls(case, x, n, k, ids, d):
    scaled = x / np.sqrt(d)
    if case == "grid":
        yield "raw", x, 24
        yield "unit", g.model.unit(x), 24
        yield "scaled", scaled, 24
        yield "scaled_unit", g.model.unit(scaled), 24
        total = g.model._normalize_profile(np.mean(x * x, axis=0), n)
        yield "total", x / np.sqrt(total), 24
        t = scaled[ids]
        b0 = g.model.unit(t)
        b1 = features(t, len(t), k)
        for q in (24, 6):
            for key, arr in (("ref", t), ("B0", b0), ("B1", b1)):
                yield key, arr, q
    else:
        assert len(ids) == n
        q = 50 if case == "qso" else 16
        yield "raw", x, q
        yield "unit", g.model.unit(x), q
        yield "B0", g.model.unit(scaled), q
        yield "B1", features(scaled, n, k), q


def prepare(job):
    case, seed, mode, _, work = job
    key = sp.key_of(case, seed, mode)
    x, _, n, k, r, _ = data(job)
    with threadpool_limits(limits=1):
        lab, transfer, prior, info = g.cdsl.fit(x[:n], k, r, seed)
        if n < len(x):
            lab = np.r_[lab, transfer(x[n:])]
        ids = info["idx"]
        d = prior.d
        model_sha = info["graph_input_sha256"]
        np.savez(
            work / (key + ".npz"),
            raw=g.digest(x),
            idx=ids,
            d=d,
            lab=lab,
            graph_sha=model_sha,
        )
        lines = []
        seen = {}
        for src, arr, q in controls(case, x, n, k, ids, d):
            if src == "B1" and g.digest(arr[:n]) != model_sha:
                raise ValueError(f"{key}: B1 differs from the CDSL graph input")
            sha = g.digest(arr)
            if sha not in seen:
                np.ascontiguousarray(arr, dtype="<f8").tofile(work / f"{key}_{src}.bin")
                seen[sha] = src
            line = (
                f"{key} {case} {seen[sha]} {arr.shape[1]} {len(arr)} {seed} {q} {sha}"
            )
            if line not in lines:
                lines.append(line)
    return lines


def score(job):
    case, seed, mode, _, work = job
    key = sp.key_of(case, seed, mode)
    x, y, n, k, _, _ = data(job)
    sha = g.digest(x)
    with np.load(work / (key + ".npz")) as saved:
        assert str(saved["raw"]) == sha
        ids, d, lab = saved["idx"], saved["d"], saved["lab"]
        model_sha = str(saved["graph_sha"])

    def row(name, z, fitsha, nfit, sec=""):
        metrics = sp.match(y, z, k)[0]
        return {
            "case": case,
            "source": mode,
            "seed": seed,
            "method": name,
            "input_sha": sha,
            "fit_sha": fitsha,
            "nfit": nfit,
            "reference_ids": " ".join(map(str, ids)) if case == "grid" else "training",
            "min_support": int(np.bincount(np.asarray(z)[ids], minlength=k).min()),
            "n": len(y),
            "wrong": metrics["wrong"],
            "error": metrics["error"],
            "seconds": sec,
            "labels": sp.encode(z),
        }

    with threadpool_limits(limits=1):
        rows = [row("CDSL", lab, model_sha, len(ids))]
        seen = {}
        for src, arr, q in controls(case, x, n, k, ids, d):
            keysha = g.digest(arr)
            loc = seen.setdefault(keysha, src)
            suffix = ".hex" if case == "pines" else ".lab"
            path = work / f"{key}_{loc}_{q}{suffix}"
            used, timing, bits = path.read_text(encoding="ascii").split()
            assert used == keysha
            z = sp.decode("p" + bits)
            assert len(z) == len(arr) and np.isin(z, np.arange(k)).all()
            if case == "grid" and src in ("ref", "B0", "B1"):
                z = g.extend(x, ids, z, d)
            rows.append(
                row(
                    f"ALP_{src}_{q}",
                    z,
                    g.digest(arr[:n]),
                    min(n, len(arr)),
                    float(timing),
                )
            )
        assert rows[0]["fit_sha"] == next(
            r["fit_sha"] for r in rows if r["method"].startswith("ALP_B1_")
        )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "cache", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--project", type=Path, default=g.HERE / "julia")
    parser.add_argument(
        "--stage", choices=("prepare", "fit", "score", "all"), default="all"
    )
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    sp.verify_inputs(a)
    a.work.mkdir(parents=True, exist_ok=True)
    runs = list(jobs(a))
    if a.stage in ("all", "prepare"):
        lines = []
        with ProcessPoolExecutor(a.workers) as pool:
            for i, batch in enumerate(pool.map(prepare, runs, chunksize=4), 1):
                lines.extend(batch)
                if i % 200 == 0:
                    print("prepared", i, flush=True)
        (a.work / "inputs.txt").write_text(
            "\n".join(lines) + "\n", encoding="ascii", newline="\n"
        )
        print(len(lines), "distinct Julia fits", flush=True)
    if a.stage in ("all", "fit"):

        def fit(i):
            subprocess.run(
                [
                    a.julia,
                    "--startup-file=no",
                    "--threads=1",
                    f"--project={a.project}",
                    g.HERE / "preprocess.jl",
                    a.work,
                    a.cache / "raw",
                    str(i),
                    str(a.workers),
                ],
                check=True,
            )

        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(fit, range(a.workers)))
    if a.stage in ("all", "score"):
        rows = []
        with ProcessPoolExecutor(a.workers) as pool:
            for i, batch in enumerate(pool.map(score, runs, chunksize=4), 1):
                rows.extend(batch)
                if i % 200 == 0:
                    print("scored", i, flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        g.writecsv(
            a.out / ("preprocess_demo.csv" if a.smoke else "preprocess.csv"), rows
        )
        print(len(rows), "partitions", flush=True)


if __name__ == "__main__":
    main()
