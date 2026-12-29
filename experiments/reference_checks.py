"""Ranking, graph and reference-error checks, performed after fitting.

All label and variance fields used here are for auditing. The fitted
membership and class estimates are never chosen by this module.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import landscape as g
import numpy as np
import selection as chk
from threadpoolctl import threadpool_limits

T = 1.5


def stability(scores, k=2, r=3):
    """Sharp multiplicative distortion for the first maximizing gap."""
    if min(scores) <= 1e-30:
        raise ValueError("The result assumes an inactive denominator floor.")
    order = np.argsort(scores)
    n = len(scores)
    feasible = np.arange(k * (r + 1), int(0.6 * n))
    if not len(feasible):
        return n, np.inf, None, None
    ratios = scores[order[feasible]] / scores[order[feasible - 1]]
    i = ratios.argmax()
    runner = np.delete(np.arange(len(feasible)), i)
    b = runner[ratios[runner].argmax()] if len(runner) else None
    j = feasible[i]
    gap = ratios[i]
    if gap < T:
        return n, T / gap, j, None
    thresh = gap / T
    rival = np.sqrt(gap / ratios[b]) if b is not None else np.inf
    return j, min(thresh, rival), j, (None if thresh <= rival else feasible[b])


def witness(scores, k=2, r=3, eps=1e-6):
    """At most eps relative slack beyond the radius, change the selected size."""
    n = len(scores)
    ell, radius, top, rival = stability(scores, k, r)
    if not np.isfinite(radius):
        return scores.copy()
    u = np.argsort(scores)
    a = scores.copy()
    factor = (1 + eps) * radius
    if ell == n:
        a[u[top:]] *= factor
    else:
        gap = a[u[ell]] / a[u[ell - 1]]
        factor = min(factor, (gap + radius) / 2)
        if rival is None:
            a[u[:ell]] *= factor
        elif rival < ell:
            a[u[rival:ell]] *= factor
        else:
            # Multiply the complement so no component hits the floor.
            a[u[:ell]] *= factor
            a[u[rival:]] *= factor
    return a


def distortion(a, b):
    u = np.asarray(a) / np.asarray(b)
    return float(max(u) / min(u))


def mismatch_cap(nodes, first, upper):
    """Two-class specialization of the general count guarantee.

    'upper' bounds the residual norm of the unit true class rows after
    centering inside the fitted partition. Return the trivial cap when the
    strict size condition is not met or there is no spectral separation.
    """
    small = min(first, nodes - first)
    d = upper**2
    uninformative = nodes // 2
    if not np.isfinite(d) or d >= small - 1e-8:
        return uninformative
    return min(uninformative, int(np.floor(small * d / (2 * small - d) + 1e-8)))


def inputs(job, cache):
    case, seed, mode, _ri = job
    if case == "main":
        gridindex, t = divmod(seed - g.SEED, 100)
        i, j = divmod(gridindex, 5)
        actual, mats, y, low, *_ = g.design(i, j, t)
        assert seed == actual
        return (
            mats[g.PROFILES.index(mode)],
            y,
            low,
            np.where(low, 0.1, 0.1 * g.RATIOS[i]),
        )
    return chk.load(job, cache)[:4]


def diagnostic(item):
    job, cache = item
    case, seed, mode, ri = job
    with threadpool_limits(limits=1):
        x, _y, _low, v = inputs(job, cache)
        stats = g.model.orthogonal_scores(x, 2, 3)
        s = stats[0]
        selected, _d, gap, _ = g.model.parameters(x, 2, 3, stats, "full")
        ell, radius, peak, rival = stability(s)
        assert len(selected) == ell
        # Save both gaps to verify the stability radius in Theorem 3 from the CSV alone.
        z = np.sort(s)
        stop = int(0.6 * len(s))
        gaps = z[8:stop] / z[7 : stop - 1]  # K(r+1)=8 in these checks.
        assert len(gaps) >= 2 and gaps.max() == gap
        next_gap = np.partition(gaps, -2)[-2]

        def size(a):
            return len(g.model.select(a, x, 2, 3)[0])

        assert size(witness(s)) != ell
        j = np.random.default_rng(seed + 52000000).permutation(len(s))
        alt = g.model.orthogonal_scores(x[j], 2, 3)[0][np.argsort(j)]
        perturb = distortion(alt, s)
        other, _ = g.model.select(alt, x, 2, 3)
        same = np.array_equal(selected, other)
        stable = perturb < radius
        assert not stable or same
        en = np.sum(x * x, axis=1) / len(x.T)
        energy, en_gap = g.model.select(en, x, 2, 3)
        simulation = case in ("grid", "main")
        kap = distortion(s, v)
        true, _, _, _ = stability(v)
        invariant = kap < max(radius, stability(v)[1])
        oracle, _ = g.model.select(v, x, 2, 3)
        assert len(oracle) == true
        assert not invariant or np.array_equal(selected, oracle)
        if ell < len(x) and gap > kap:
            assert max(v[selected]) < min(v[np.setdiff1d(np.arange(len(v)), selected)])
        return {
            "case": case,
            "source": mode,
            "seed": seed,
            "ratio": (g.RATIOS[ri] if case == "main" else chk.RATIOS[ri])
            if simulation
            else "",
            "input_sha": g.digest(x),
            "n": len(x),
            "nref": ell,
            "gap": gap,
            "next_gap": next_gap,
            "radius": radius,
            "peak": peak,
            "rival": rival if rival is not None else "",
            "order_distortion": perturb,
            "order_stable": int(stable),
            "order_match": int(same),
            "energy_nref": len(energy),
            "energy_gap": en_gap,
            "kappa": kap if simulation else "",
            "same_power_rule": int(np.array_equal(selected, oracle))
            if simulation
            else "",
            "power_guarantee": int(invariant) if simulation else "",
            "power_nref": true if simulation else "",
            "cert_power_order": int(ell < len(x) and gap > kap) if simulation else "",
        }


def jobs(smoke=False):
    for seed in range(g.SEED, g.SEED + 2500):
        if smoke and (seed - g.SEED) % 500:
            continue
        for mode in g.PROFILES:
            yield "main", seed, mode, (seed - g.SEED) // 500
    for kind in ("qso", "grid"):
        yield from chk.cases(kind, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if not __debug__ or a.workers < 1:
        raise ValueError("Use assertions and positive worker counts")
    items = [(job, a.cache) for job in jobs(a.smoke)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for j, row in enumerate(pool.map(diagnostic, items, chunksize=8), 1):
            rows.append(row)
            if j % 500 == 0 or j == len(items):
                print("checked score stability", j, len(items), flush=True)
    assert len(rows) == (20 if a.smoke else 12200)
    a.out.mkdir(parents=True, exist_ok=True)
    g.writecsv(
        a.out
        / ("selection_stability_demo.csv" if a.smoke else "selection_stability.csv"),
        rows,
    )


if __name__ == "__main__":
    main()
