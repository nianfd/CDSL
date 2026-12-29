"""Score fixed quasar partitions on the panel reserved in spectra.py.

Training labels are read from the study archive. The native graph extension is
reconstructed from training data alone and must reproduce the archived CDSL
partition. Both label sets also get the same LR-ALPCAH refit as in spectra.jl.
The test panel is shared by all draws, including both centering conventions.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from fetch import CODE, DATA, verify
from spectra import QSO, arrays, cdsl, decode, digest, encode, match
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ("ALP64", "CDSL")


def archived(results, name):
    saved = {}
    with (results / (name + ".csv")).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["case"] == "qso" and row["method"] in METHODS:
                index = (row["source"], int(row["seed"]), row["method"])
                if index in saved:
                    raise ValueError(index)
                saved[index] = row
    assert len(saved) == 200
    return saved


def same_labels(left, right):
    return np.array_equal(left, right) or np.array_equal(left, 1 - right)


def prepare(job):
    source, seed, data, work, field, partitions = job
    key = f"qso_{seed}_{source}"
    x, y, n, k, rank, panel = arrays(data, "qso", seed, source)
    assert (n, k, rank) == (800, 2, 3) and panel.shape == (400, 181)
    sha = digest(x)
    ps = digest(panel)
    for tag, array in (("train", x), ("panel", panel)):
        array.astype("<f8").tofile(work / f"{key}_{tag}.bin")
    for name in METHODS:
        old = partitions[name]
        assert old["input_sha"] == sha
        lab = decode(old["labels"])
        assert len(lab) == n and set(lab) == {0, 1}
        lab.astype("<i4").tofile(work / f"{key}_{name}.pred")
        if field:
            prior = np.fromfile(field / f"{key}_{name}.pred", dtype="<i4")
            np.testing.assert_array_equal(prior, lab)
    if field:
        for tag, val in (("raw", x), ("templates", panel)):
            old = np.fromfile(field / f"{key}_{tag}.bin", dtype="<f8").reshape(
                val.shape
            )
            np.testing.assert_array_equal(old, val)
    with threadpool_limits(limits=1):
        fitted, extend, prior, meta = cdsl.fit(x, k, rank, seed)
        assert meta["idx"].size == 800
        assert same_labels(fitted, decode(partitions["CDSL"]["labels"]))
        assert digest(x / np.sqrt(prior.d)) == partitions["CDSL"]["scaled_sha"]
        if field:
            with np.load(field / f"{key}.npz") as legacy:
                np.testing.assert_allclose(legacy["profile"], prior.d, atol=1e-12)
        holdout = extend(panel)
    for tag, val in (("train", fitted), ("panel", holdout)):
        val.astype("<i4").tofile(work / f"{key}_native_{tag}.label")
    return f"{key} {seed} {sha} {ps}", y


def score(job, targets, saved):
    mode, seed, _, work, field, partitions = job
    key = f"qso_{seed}_{mode}"
    truth = np.repeat(np.arange(2), 200)
    for model in (*METHODS, "native"):
        base = work / f"{key}_{model}"
        train = np.fromfile(f"{base}_train.label", dtype="<i4")
        panel = np.fromfile(f"{base}_panel.label", dtype="<i4")
        # Each predictor uses its own training assignments to name clusters.
        tr, mapping = match(targets, train, 2)
        te, _ = match(truth, panel, 2, mapping)
        dist, published = "", ""
        if model != "native":
            stored = decode(partitions[model]["labels"])
            _, origin = match(targets, stored, 2)
            values = np.loadtxt(f"{base}.dist")
            dist = float(np.mean(values[origin]))
            published = float(saved[mode, seed, model]["span_error"])
            np.testing.assert_allclose(dist, published, rtol=1e-9, atol=1e-10)
            if field:
                original = np.loadtxt(field / f"{key}_{model}.dist")
                np.testing.assert_allclose(values, original, rtol=1e-9, atol=1e-10)
        yield {
            "source": mode,
            "seed": seed,
            "method": {"native": "CDSL", "CDSL": "CDSL_refit", "ALP64": "ALP64_refit"}[
                model
            ],
            "n_train": 800,
            "n_test": 400,
            "train_ce": tr["error"],
            "test_ce": te["error"],
            "test_wrong": te["wrong"],
            "test_ari": te["ari"],
            "train_map": encode(mapping[1]),
            "train_labels": encode(train),
            "test_labels": encode(panel),
            "span_error": dist,
            "archive_span_error": published,
        }


def replay(opts, work):
    parts = archived(opts.results, "partitions")
    scores = archived(opts.results, "spectra")
    jobs = [
        (
            m,
            s,
            opts.cache / "public",
            work,
            opts.field_work,
            {v: parts[m, s, v] for v in METHODS},
        )
        for s in range(1842200, 1842250)
        for m in QSO
    ]
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        data = list(pool.map(prepare, jobs))
    assert len({entry.split()[-1] for entry, _ in data}) == 2
    print(
        "Checked 100 inputs and partitions. Two versions of one test panel.", flush=True
    )
    (work / "jobs.txt").write_text(
        "".join(entry + "\n" for entry, _ in data), encoding="utf-8"
    )

    def worker(k):
        subprocess.run(
            [
                opts.julia,
                "--threads=1",
                f"--project={opts.project}",
                HERE / "heldout_qso.jl",
                work,
                opts.cache / "raw",
                str(k),
                str(opts.workers),
            ],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        list(pool.map(worker, range(opts.workers)))
    rows = []
    for job, (line, targets) in zip(jobs, data, strict=True):
        for item in score(job, targets, scores):
            item["panel_sha"] = line.split()[-1]
            rows.append(item)
    assert len(rows) == 300
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    with opts.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified 200 paired subspace errors. Wrote", opts.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "heldout_qso.csv")
    p.add_argument("--project", type=Path, default=HERE / "julia")
    p.add_argument(
        "--field-work", type=Path, help="Optional field work files from the same run"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--julia", default="julia")
    opts = p.parse_args()
    if opts.workers < 1:
        p.error("--workers must be positive")
    files = {k: v for k, v in DATA.items() if k.startswith("astronomy_spectra/")}
    verify(opts.cache, {**CODE, **files}, True)
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=opts.out.parent) as tmp:
        replay(opts, Path(tmp))


if __name__ == "__main__":
    main()
