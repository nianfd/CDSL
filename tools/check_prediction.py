"""Recompute the recovery losses through a second, latent-coordinate solver.

The experiment conditions directly on the readings with Cholesky solves.
Here we whiten their noise covariance, diagonalize the small projected factor,
and integrate over class and power in those coordinates. Training rows and the
stored partitions suffice to reconstruct the models. No graph is refitted.
For CDSL, the minimum relative Frobenius distance between the two projected
signal covariances also tests the strict inequality condition in the article.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import compression as experiment
import landscape as design
import spectra
from grouped import heppcat

from cdsl import _learning as learning


def latent_mean(prior, readings, P, *, include_hard=False):
    """Average conditional means using the SVD after noise whitening."""
    metric = P @ np.diag(prior.d) @ P.T
    noise_root = np.linalg.cholesky(metric)
    z = solve_triangular(noise_root, readings.T, lower=True)
    scores, estimates = [], []
    for k, factor in enumerate(prior.F):
        damped = solve_triangular(noise_root, P @ factor, lower=True)
        U, s, vt = np.linalg.svd(damped, full_matrices=False)
        h = U.T @ z
        outside = np.sum((z - U @ h) ** 2, axis=0)
        for b, variance in enumerate(prior.nu):
            total = s**2 + variance
            # The determinant of the whitening transform is common to all components.
            logdet = np.log(total).sum() + (len(P) - len(s)) * np.log(variance)
            energy = outside / variance + (h**2 / total[:, None]).sum(axis=0)
            scores.append(np.log(prior.mass[b] * prior.pi[k]) - (logdet + energy) / 2)
            estimates.append((factor @ vt.T @ ((s / total)[:, None] * h)).T)
    stack = np.stack(estimates)
    logp = np.stack(scores)
    probs = np.exp(logp - logsumexp(logp, axis=0))
    average = np.einsum("ci,cij->ij", probs, stack)
    if include_hard:
        return average, stack[np.argmax(logp, 0), np.arange(len(readings))]
    return average


def rebuild(x, labels, record, mode):
    idx, d, _, _ = learning.parameters(
        x, design.K, design.R, learning.orthogonal_scores(x, design.K, design.R), "full"
    )
    assert len(idx) == int(record["nref"])
    models = {}

    def fit(partition, bands):
        hard = spectra.decode(partition)
        return learning.moments(x, idx, hard[idx], bands, design.K, design.R)[0]

    if mode in ("models", "both"):
        base = fit(record["partition"], d)
        models["CDSL"] = base
        groups = np.ones(len(x), dtype=int)
        groups[idx] = 0
        single, _hist, done = heppcat(x, groups, design.K * design.R, d)
        assert done and int(record["em_converged"]) == 1
        models["HePPCAT6"] = single
        # Build the matched covariance without using the pooling utility.
        pooled = np.hstack([np.sqrt(base.pi[k]) * F for k, F in enumerate(base.F)])
        models["single_class"] = learning.Prior(
            pooled[None], d, base.nu, base.mass, np.array([1.0])
        )
        noise = np.average(base.nu, weights=base.mass)
        models["one_power"] = learning.Prior(
            base.F, d, np.array([noise]), np.array([1.0]), base.pi
        )
    if mode in ("adapters", "both"):
        assert labels["CDSL"] == record["partition"]
        assert np.array_equal(idx, labels["reference_ids"])
        for key in experiment.ADAPTERS:
            models[key] = fit(
                labels[key], np.ones_like(d) if key == "ALP_raw_24" else d
            )
    return models


def check(job):
    record, labels, results, mode = job
    seed = int(record["seed"])
    prof = design.PROFILES.index(record["source"])
    cell, trial = divmod(seed - design.SEED, 100)
    i, j = divmod(cell, 5)
    with threadpool_limits(limits=1):
        _, mats, _, _, profile, bases = design.design(i, j, trial)
        x = mats[prof]
        fits = rebuild(x, labels, record, mode)
        signal, noisy = experiment.fresh(
            seed,
            bases,
            profile if prof else np.ones(design.D),
            design.RATIOS[i],
            int(design.COUNTS[j]),
        )
        if (
            design.digest(x) != record["input_sha"]
            or design.digest(noisy) != record["test_sha"]
            or design.digest(signal) != record["clean_sha"]
        ):
            raise RuntimeError(
                "Input digest differs. See the platform note in docs/reproduction.md or use local full-run results."
            )
        gaps = []
        discrepancies = []
        for kind, P in experiment.sensors(seed):
            row = results[kind, len(P)]
            assert design.digest(P) == row["sensor_sha"]
            assert all(
                row[key] == record[key]
                for key in ("input_sha", "test_sha", "clean_sha")
            )
            readings = noisy @ P.T
            predictions = {}
            for key, model in fits.items():
                if key == "CDSL":
                    projected = P @ model.F
                    first, second = projected @ projected.transpose(0, 2, 1)
                    gap = np.linalg.norm(first - second) / (
                        np.linalg.norm(first) + np.linalg.norm(second)
                    )
                    if not np.isfinite(gap):
                        raise ArithmeticError("Projected covariance comparison failed")
                    gaps.append(gap)
                    predictions[key], predictions["hard"] = latent_mean(
                        model, readings, P, include_hard=True
                    )
                else:
                    predictions[key] = latent_mean(model, readings, P)
            for name, output in predictions.items():
                err = output - signal
                total = np.sum(err**2)
                observed = np.sum((err @ P.T) ** 2)
                hidden = (total - observed) / (len(err) * (err.shape[1] - len(P)))
                discrepancy = max(
                    abs(total / err.size - float(row[name])),
                    abs(hidden - float(row[name + "_unseen"])),
                )
                if not np.isfinite(discrepancy) or discrepancy > 1.0e-8:
                    raise ArithmeticError((seed, prof, name, kind, len(P), discrepancy))
                discrepancies.append(discrepancy)
    return len(discrepancies), max(discrepancies), gaps


def items(directory, mode, count):
    def rows(name):
        with (directory / (name + ".csv")).open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                key = (int(r["seed"]), r["source"])
                if (key[0] - design.SEED) % 100 < count:
                    yield key, r

    saved = (
        {} if mode == "models" else experiment.read_labels(directory / "preprocess.csv")
    )
    entries = {}
    for k, r in rows("compression"):
        p = entries.setdefault(k, {})
        tag = (r["sensor"], int(r["m"]))
        assert tag not in p
        p[tag] = r
    for k, r in rows("compression_fits"):
        yield r, saved.get(k), entries.pop(k), mode
    assert not entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument(
        "--trials",
        type=int,
        default=1,
        help="First 1 to 100 trials per cell and profile",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mode", choices=("both", "models", "adapters"), default="both")
    args = p.parse_args()
    if not __debug__ or not (1 <= args.trials <= 100 and args.workers > 0):
        p.error(
            "Use assertions, 1 to 100 trials per cell, and a positive worker count."
        )
    trials = 40 * args.trials
    worst = 0.0
    checked = 0
    gaps = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (n, delta, distances) in enumerate(
            pool.map(check, items(args.results, args.mode, args.trials), chunksize=4), 1
        ):
            worst = max(worst, delta)
            checked += n
            gaps.extend(distances)
            if i % 400 == 0:
                print("Verified", i, "of", trials, flush=True)
    nmodels = {
        "both": 5 + len(experiment.ADAPTERS),
        "models": 5,
        "adapters": len(experiment.ADAPTERS),
    }
    assert checked == trials * 6 * nmodels[args.mode]
    if args.mode != "adapters":
        assert len(gaps) == trials * 6
        print(
            f"{len(gaps):,} sensors and fits, minimum projected covariance separation "
            f"(distance / sum of norms) {min(gaps):.8g}."
        )
    print(
        f"{checked:,} paired full and hidden losses, maximum absolute discrepancy {worst:.3g}."
    )


if __name__ == "__main__":
    main()
