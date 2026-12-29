"""Paired held-out and in-sample diagnostics for the frozen selection checks."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import compression as cp
import edge_diagnostic as edge
import landscape as g
import numpy as np
import selection as chk
import spectra as sp
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits


def digest_indices(idx):
    return hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


def errors(y, z, mask=None):
    bad = np.asarray(y) != np.asarray(z)
    if 2 * bad.sum() > len(y):
        bad = ~bad
    if mask is not None:
        return float(100 * bad[mask].mean())
    return float(100 * bad.mean())


def subset_fit(x, d, ids, seed):
    scaled = x / np.sqrt(d)
    labels, _, err = g.model.global_graph(scaled[ids], g.K, g.R, seed)
    assert err <= 1e-4
    return g.extend(x, ids, labels, d)


def leakage(w, y):
    n = np.bincount(y, minlength=2)
    if min(n) == 0:
        return np.nan
    return float(w[y == 0][:, y == 1].sum() * (1 / n[0] + 1 / n[1]) / 2)


def audit_edges(a, x, d, ids, y, z):
    """No class label is used in constructing the graph or its partition."""
    w, _, err, features = edge.reconstruct((x / np.sqrt(d))[ids], True)
    assert err <= 1e-4
    sizes = np.bincount(y[ids], minlength=2)
    keys = (
        "cross",
        "second",
        "third",
        "lower",
        "alignment",
        "error",
        "scatter",
        "upper",
        "limit",
        "certified",
    )
    if min(sizes) == 0:
        for k in keys:
            a["graph_" + k] = ""
        return
    _, emb = g.model.graph_modes(w, 2, a["seed"], features)
    m = edge.diagnostic(w, y[ids], z[ids], emb)
    for k in keys:
        a["graph_" + k] = m[k]


def ordered(ids, x):
    return ids[np.argsort(np.sum(x[ids] * x[ids], axis=1))]


def order_audit(x, z, idx, d, seed):
    perm = np.random.default_rng(52000000 + seed).permutation(len(x))
    alt, _, prior, info = g.cdsl.fit(x[perm], 2, 3, seed)
    reset = alt[np.argsort(perm)]
    item = {
        "order_disp": errors(z, reset),
        "order_d": float(np.linalg.norm(prior.d - d) / np.sqrt(x.shape[1])),
        "order_size": len(info["idx"]),
        "order_changed": len(np.setxor1d(idx, perm[info["idx"]])),
    }
    return reset, item


def primary(job, cache):
    data = chk.load(job, cache)
    x, y, low, v = data[:4]
    case, seed, mode, ri = job
    n = len(x)
    stats = g.model.orthogonal_scores(x, 2, 3)
    labels, _, pr, info = g.cdsl.fit(x, 2, 3, seed, stats=stats)
    scores = stats[0]
    energy = np.mean(x * x, axis=1)
    ids = info["idx"]
    ell = len(ids)
    d = pr.d
    full = np.arange(n)
    split = ell < n
    z = {"CDSL": labels}
    rid = full
    if split:
        rand = np.random.default_rng(seed + 40000000).choice(n, size=ell, replace=False)
        rid = ordered(rand, x)
        z["all"] = subset_fit(x, d, full, seed)
        z["random"] = subset_fit(x, d, rid, seed)
        if case != "grid":
            z["energy"] = subset_fit(x, d, ordered(np.argsort(energy)[:ell], x), seed)
    else:
        z.update(all=labels, random=labels)
        if case != "grid":
            z["energy"] = labels
    counts = np.bincount(y[ids], minlength=2)
    a = {
        "case": case,
        "seed": seed,
        "source": mode,
        "ratio": chk.RATIOS[ri] if ri >= 0 else "",
        "size2": n // 2 - 6 if case == "grid" else "",
        "n": n,
        "input_sha": g.digest(x),
        "scale_sha": g.digest(d),
        "ref_sha": digest_indices(ids),
        "nref": ell,
        "class1": counts[0],
        "class2": counts[1],
        "gap": info["gap"],
        "split": int(split),
        "smooth": int(info["smooth"]),
        "low_total": int(low.sum()),
        "low_selected": int(low[ids].sum()),
        "kappa": float((scores / v).max() / (scores / v).min()),
        "dual": info["dual_error"],
    }
    if case == "grid":
        a["rank_exact"] = int(scores[low].max() < scores[~low].min()) if ri else ""
        a["exact"] = int(np.array_equal(np.sort(ids), np.where(low)[0])) if ri else ""
        a["gap_kappa"] = info["gap"] / a["kappa"]
        a["cert_selection"] = int(split and info["gap"] > a["kappa"])
        if a["cert_selection"]:
            assert a["exact"] == 1
    else:
        a["index_sha"] = digest_indices(data[4])
        for j in (0, 1):
            mask = y == j
            a["rho_" + str(j + 1)] = float(spearmanr(scores[mask], v[mask]).statistic)
            a["energy_rho_" + str(j + 1)] = float(
                spearmanr(energy[mask], v[mask]).statistic
            )
        a["var_med_1"] = float(np.median(v[ids]))
        a["var_med_2"] = float(np.median(v[np.setdiff1d(full, ids)])) if split else ""
        a["low_origin1"] = int(sum((y == 0) & low))
        a["low_origin2"] = int(sum((y == 1) & low))
        a["score_min_high"] = float(scores[~low].min())
        a["score_max_low"] = float(scores[low].max())
        a["order_label"], s = order_audit(x, labels, ids, d, seed)
        a["order_error"] = errors(y, a.pop("order_label"))
        a.update(s)
    audit_edges(a, x, d, ids, y, labels)
    if split:
        for k, j in (("all", full), ("random", rid)):
            a[k + "_cross"] = leakage(edge.reconstruct((x / np.sqrt(d))[j])[0], y[j])
    else:
        a["all_cross"] = a["random_cross"] = a["graph_cross"]
    return data, ids, pr, z, a


def measures(job, data, models):
    _, seed, _, ri = job
    x, _, _, _, profile, bases = data
    clean, noisy = cp.fresh(seed, bases, profile, chk.RATIOS[ri], len(x) // 2 - 6)
    digest = g.digest(noisy)
    output = []
    for kind, P in cp.sensors(seed):
        z = noisy @ P.T
        item = {
            "seed": seed,
            "source": job[2],
            "ratio": chk.RATIOS[ri],
            "size2": len(x) // 2 - 6,
            "test_sha": digest,
            "sensor": kind,
            "m": len(P),
            "sensor_sha": g.digest(P),
        }
        for name, prior in models.items():
            pred = prior.decode(z, P)
            item[name] = float(np.mean((clean - pred) ** 2))
            assert np.isfinite(item[name]) and item[name] >= 0
        output.append(item)
    return output


def evaluate(item):
    job, cache, work, phase = item
    with threadpool_limits(limits=1):
        data, ids, pr, z, a = primary(job, cache)
        x, y, low, _v = data[:4]
        if phase == "all":
            for label, matrix in chk.controls(x, pr.d).items():
                z["ALP_" + label] = chk.read_alp(work, job, label, matrix)
        for name, lab in z.items():
            a[name] = errors(y, lab)
            a[name + "_low"] = errors(y, lab, low)
            a[name + "_other"] = errors(y, lab, ~low)
            a[name + "_labels"] = sp.encode(lab)
        a["ids"] = " ".join(str(i) for i in ids)
        m = []
        if job[0] == "grid":
            full = np.arange(len(x))
            models = {
                "CDSL": pr,
                "all": g.model.moments(x, full, z["all"], pr.d, 2, 3)[0],
            }
            if phase == "all":
                labels = z["ALP_scaledunit"]
                models["ALP_scaledunit"] = g.model.moments(
                    x, ids, labels[ids], pr.d, 2, 3
                )[0]
            m = measures(job, data, models)
            if len(ids) == len(x):
                assert all(abs(row["CDSL"] - row["all"]) < 1e-12 for row in m)
        return a, m


def scene_order(item):
    cache, seed = item
    with threadpool_limits(limits=1):
        x, y, n, k, r, _ = sp.arrays(cache / "public", "pines", seed, "training_mean")
        out = {"seed": seed, "input_sha": g.digest(x)}
        for mode in ("original", "permuted"):
            order = (
                np.arange(n)
                if mode == "original"
                else np.random.default_rng(seed + 52000000).permutation(n)
            )
            lab, ext, prior, info = g.cdsl.fit(x[order], k, r, seed)
            allz = np.r_[lab[np.argsort(order)], ext(x[n:])]
            out[mode + "_nref"] = len(info["idx"])
            out[mode + "_gap"] = info["gap"]
            out[mode + "_error"] = sp.match(y, allz, k)[0]["error"]
            if mode == "original":
                d0 = prior.d
                z0 = allz
            else:
                out["order_d"] = np.linalg.norm(d0 - prior.d) / np.sqrt(len(d0))
                out["order_disp"] = sp.match(z0, allz, k)[0]["error"]
    return out


def score_all(a, work, tasks, phase="all"):
    a.out.mkdir(parents=True, exist_ok=True)
    suf = ("_demo" if a.smoke else "") + ("" if phase == "all" else "_base")
    rows = []
    pred = []
    with ProcessPoolExecutor(a.workers) as pool:
        items = ((job, a.cache, work, phase) for job in tasks)
        for i, (r, m) in enumerate(pool.map(evaluate, items, chunksize=2), 1):
            rows.append(r)
            pred.extend(m)
            if i % 50 == 0 or i == len(tasks):
                print("scored", i, len(tasks), flush=True)
        if a.case == "qso":
            iprows = list(
                pool.map(
                    scene_order,
                    ((a.cache, 1842100 + i) for i in range(1 if a.smoke else 10)),
                )
            )
            g.writecsv(a.out / f"selection_order{suf}.csv", iprows)
        else:
            assert len(pred) == 6 * len(rows)
            g.writecsv(a.out / f"selection_mse{suf}.csv", pred)
    assert len(rows) == len(tasks)
    g.writecsv(a.out / f"selection_{a.case}{suf}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Diagnostics without the external baseline"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--case", choices=("grid", "qso"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    score_all(args, None, list(chk.cases(args.case, args.smoke)), "base")
