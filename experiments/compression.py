"""Decode held-out readings using exactly the class models fitted for clustering.

A fresh set of coefficients, white noise and sensors is generated per trial.
Estimation sees only training rows. Sensor simulation and target access stay
outside the predictors. See docs/compression.md for the estimands.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
import spectra as sp
from grouped import heppcat
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

BUDGETS = (16, 32, 64)
ADAPTERS = (
    "ALP_raw_24",
    "ALP_scaled_24",
    "ALP_scaled_unit_24",
    "ALP_B0_24",
    "ALP_B1_24",
    "ALP_B1_6",
)
KEYS = (
    "seed",
    "source",
    "input_sha",
    "test_sha",
    "clean_sha",
    "sensor",
    "m",
    "sensor_sha",
)


def fresh(seed, bases, profile, ratio, n2):
    """Independent test sample. Both profiles share signal, white noise and order."""
    rng = np.random.default_rng(seed + 10_000_000)
    counts = 6 + n2
    y = np.repeat(np.arange(g.K), counts)
    quiet = np.tile(np.arange(counts) < 6, g.K)
    a = rng.uniform(-10.0, 10.0, (len(y), g.R))
    clean = np.einsum("nij,nj->ni", bases[y], a)
    noise = (
        rng.standard_normal(clean.shape)
        * np.sqrt(np.where(quiet, 0.1, ratio * 0.1))[:, None]
    )
    order = rng.permutation(len(y))
    return clean[order], (clean + noise * np.sqrt(profile))[order]


def sensors(seed):
    idx = np.random.default_rng(seed + 20_000_000).permutation(g.D)
    raw = np.random.default_rng(seed + 30_000_000).standard_normal((g.D, max(BUDGETS)))
    q, r = np.linalg.qr(raw)
    haar = (q * np.sign(np.diag(r))).T
    for kind, mat in (("dense", haar), ("bands", np.eye(g.D)[idx])):
        for m in BUDGETS:
            yield kind, np.ascontiguousarray(mat[:m])


def merge_classes(pr):
    """Collapse the class mixture while preserving its full covariance."""
    return pr.pool_classes()


def winner(pr, z, P):
    """Predict from the single highest posterior class and power pair."""
    R = (P * pr.d) @ P.T
    best = np.full(len(z), -np.inf)
    out = np.zeros((len(z), P.shape[1]))
    for pi, F in zip(pr.pi, pr.F, strict=True):
        U = P @ F
        for weight, nu in zip(pr.mass, pr.nu, strict=True):
            chol = cho_factor(U @ U.T + nu * R, lower=True)
            h = cho_solve(chol, z.T).T
            ll = (
                np.log(pi * weight)
                - np.log(np.diag(chol[0])).sum()
                - 0.5 * np.sum(z * h, axis=1)
            )
            take = ll > best
            best[take] = ll[take]
            out[take] = (h[take] @ U) @ F.T
    return out


def predictors(x, seed, labels):
    """Estimate every parameter before the independent test sample exists."""
    k, r = g.K, g.R
    if labels is None:
        lab, _, pr, info = g.cdsl.fit(x, k, r, seed)
        ids = info["idx"]
        assert 0 < len(ids) < len(x)
        group = np.ones(len(x), dtype=int)
        group[ids] = 0
        single, hist, ok = heppcat(x, group, k * r, pr.d)
        cov = merge_classes(pr)
        meta = {
            "nref": len(ids),
            "partition": sp.encode(lab),
            "em_steps": len(hist) - 1,
            "em_converged": int(ok),
        }
        return {
            "CDSL": pr.decode,
            "HePPCAT6": single.decode,
            "single_class": cov.decode,
            "one_power": lambda z, P: pr.decode(z, P, variant="one_power"),
            "hard": lambda z, P: winner(pr, z, P),
        }, meta
    scores = g.model.orthogonal_scores(x, k, r)
    ids, d, _, _ = g.model.parameters(x, k, r, scores, "full")
    assert np.array_equal(ids, labels["reference_ids"])
    models = {}
    for name in ADAPTERS:
        bands = np.ones_like(d) if name == "ALP_raw_24" else d
        training = sp.decode(labels[name])
        assert len(training) == len(x)
        models[name] = g.model.moments(x, ids, training[ids], bands, k, r)[0].decode
    return models, {"nref": len(ids), "partition": labels["CDSL"]}


def losses(clean, estimated, P):
    err = clean - estimated
    # The rows of P are orthonormal, so this is error per unobserved dimension.
    remainder = err - (err @ P.T) @ P
    return np.mean(err * err), np.mean(np.sum(remainder * remainder, axis=1)) / (
        len(P.T) - len(P)
    )


def run(job):
    row, col, t, profile_idx, labels = job
    with threadpool_limits(limits=1):
        seed, mats, _, _, profile, bases = g.design(row, col, t)
        x = mats[profile_idx]
        key = {
            "seed": seed,
            "source": g.PROFILES[profile_idx],
            "input_sha": g.digest(x),
        }
        if labels is not None:
            assert labels["input_sha"] == key["input_sha"]
        models, meta = predictors(x, seed, labels)
        d = profile if profile_idx else np.ones(g.D)
        clean, noisy = fresh(seed, bases, d, g.RATIOS[row], int(g.COUNTS[col]))
        key.update(test_sha=g.digest(noisy), clean_sha=g.digest(clean))
        rows = []
        for kind, P in sensors(seed):
            observed = noisy @ P.T
            entry = dict(**key, sensor=kind, m=len(P), sensor_sha=g.digest(P))
            for name, decode in models.items():
                pred = decode(observed, P)
                mse, hidden = losses(clean, pred, P)
                if not (np.isfinite(mse + hidden) and mse >= 0 and hidden >= 0):
                    raise ArithmeticError("Invalid held-out MSE")
                entry[name] = mse
                entry[name + "_unseen"] = hidden
            rows.append(entry)
    return rows, dict(**key, **meta)


def read_labels(path):
    labels = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if r["case"] != "grid" or r["method"] not in (*ADAPTERS, "CDSL"):
                continue
            item = labels.setdefault(
                (int(r["seed"]), r["source"]), {"input_sha": r["input_sha"]}
            )
            assert r["input_sha"] == item["input_sha"] and r["method"] not in item
            subset = tuple(map(int, r["reference_ids"].split()))
            assert item.setdefault("reference_ids", subset) == subset
            assert min(
                np.bincount(sp.decode(r["labels"])[list(subset)], minlength=g.K)
            ) == int(r["min_support"])
            item[r["method"]] = r["labels"]
    return labels


def jobs(smoke, lookup):
    for i, j, t, _ in g.all_jobs(False, None):
        if i == 0:
            continue
        if smoke and (i, j, t) not in ((1, 0, 0), (2, 3, 1)):
            continue
        for prof in (0, 1):
            key = (g.SEED + 100 * (5 * i + j) + t, g.PROFILES[prof])
            yield i, j, t, prof, None if lookup is None else lookup[key]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--partitions", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--stage", choices=("models", "adapters", "all"), default="all")
    a = p.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    suffix = "_demo.csv" if a.smoke else ".csv"
    state = a.work / ("prediction_models" + suffix)
    reference = a.out / ("compression_fits" + suffix)
    dest = a.out / ("compression" + suffix)
    for phase in ("models", "adapters") if a.stage == "all" else (a.stage,):
        part = a.partitions or a.out / ("preprocess" + suffix)
        lookup = None if phase == "models" else read_labels(part)
        rows = []
        fits = []
        with ProcessPoolExecutor(a.workers) as pool:
            for i, (block, fit) in enumerate(
                pool.map(run, jobs(a.smoke, lookup), chunksize=4), 1
            ):
                fits.append(fit)
                rows.extend(block)
                if i % 100 == 0:
                    print(phase, i, flush=True)
        assert len(fits) == (4 if a.smoke else 4000) and len(rows) == 6 * len(fits)
        if phase == "models":
            g.writecsv(state, rows)
            g.writecsv(reference, fits)
        else:
            with reference.open(encoding="utf8", newline="") as f:
                for old, new in zip(csv.DictReader(f), fits, strict=True):
                    assert all(str(value) == old[key] for key, value in new.items())
            with state.open(encoding="utf8", newline="") as f:
                for old, new in zip(csv.DictReader(f), rows, strict=True):
                    assert all(str(new[k]) == old[k] for k in KEYS)
                    new.update(old)
            g.writecsv(dest, rows)
        print("Verified", len(rows), phase, "trial and sensor pairs", flush=True)


if __name__ == "__main__":
    main()
