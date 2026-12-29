"""Selection, fitted-graph and recovery summaries for the article.

All differences are comparator minus CDSL. A training draw, not a sensor
or individual spectrum, is the statistical unit. The six readings per fit
are averaged before estimating uncertainty for the variance-ratio sweep.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[1]


def save(table, out, name):
    result = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    out.mkdir(exist_ok=True, parents=True)
    result.to_csv(
        out / (name + ".csv"), index=False, float_format="%.12g", lineterminator="\n"
    )
    print(name, len(result), flush=True)


def paired(comparator, ours, cells=None):
    diff = comparator - ours
    assert not diff.isna().any()
    if cells is None:
        se = diff.std() / np.sqrt(len(diff))
        critical = t.isf(0.025, len(diff) - 1)
    else:
        grouped = diff.groupby(cells)
        assert grouped.size().eq(100).all()
        se = np.sqrt(grouped.var().sum() / 100) / grouped.ngroups
        critical = 1.959963984540054
    return {
        "effect": diff.mean(),
        "se": se,
        "lo": diff.mean() - critical * se,
        "hi": diff.mean() + critical * se,
        "better": int((diff > 1e-10).sum()),
        "tied": int((abs(diff) <= 1e-10).sum()),
    }


def intervals(root, out):
    data = pd.read_csv(root / "compression.csv")
    refs = [c for c in data if c.startswith("ALP_") and not c.endswith("_unseen")]
    assert len(refs) == 6
    rows = []
    for (source, sensor, m), d in data.groupby(["source", "sensor", "m"]):
        assert d.seed.nunique() == len(d) == 2000
        for method in refs:
            p = paired(d[method], d.CDSL, d.seed // 100)
            intervals = {}
            for family in (12, 72):
                radius = norm.isf(0.025 / family) * p["se"]
                intervals["lo" + str(family)] = p["effect"] - radius
                intervals["hi" + str(family)] = p["effect"] + radius
            rows.append(
                dict(
                    source=source,
                    sensor=sensor,
                    m=m,
                    method=method,
                    control=d[method].mean(),
                    cdsl=d.CDSL.mean(),
                    **p,
                    **intervals,
                )
            )
    assert len(rows) == 72
    save(rows, out, "simultaneous_recovery")


def graph_bounds(raw):
    """The spectral test is evaluated only with ground truth, after fitting."""
    d = raw.copy()
    gap = d.third - d.second
    d["delta"] = np.maximum((2 * d.cross - d.second) / gap.where(gap > 1e-8), 0)
    np.testing.assert_allclose(
        (1 - d.delta).clip(lower=0).fillna(0), d.lower, atol=2e-7
    )
    b = d.upper**2
    small = np.minimum(d.nodes - d["first"], d["first"])
    eligible = (small > 0) & (b < small - 1e-8) & (d.delta < 1) & (gap > 1e-8)
    cap = np.floor(small * b / (2 * small - b).where(eligible) + 1e-8)
    d["mistakes"] = np.rint(d.error * d.nodes / 100)
    d["bound"] = cap
    assert (d.mistakes[eligible] <= cap[eligible]).all()
    assert (d.mistakes[d.certified.eq(1)] == 0).all()
    return d


def stability(root, out, *, standalone=False):
    data = pd.read_csv(root / "selection_stability.csv")
    assert len(data) == 12200 and data.radius.min() >= 1
    assert (data.gap >= data.next_gap).all() and (data.next_gap >= 1).all()
    by_threshold = data.gap / 1.5
    by_order = np.sqrt(data.gap / data.next_gap)
    rad = np.where(data.gap < 1.5, 1 / by_threshold, np.minimum(by_threshold, by_order))
    np.testing.assert_allclose(data.radius, rad, rtol=1e-12, atol=1e-12)
    assert (data.order_stable <= data.order_match).all()
    s = data.loc[data.power_guarantee.notna()]
    assert (s.power_guarantee <= s.same_power_rule).all()
    rows = []
    for (case, source, ratio), d in data.groupby(
        ["case", "source", "ratio"], dropna=False
    ):
        rows.append(
            dict(
                case=case,
                source=source,
                ratio=ratio,
                n=len(d),
                radius=d.radius.median(),
                robust10=int((d.radius > 11 / 9).sum()),
                stable_order=d.order_stable.sum(),
                same=d.order_match.sum(),
                same_power=d.same_power_rule.sum(min_count=1),
                power_bound=d.power_guarantee.sum(min_count=1),
                rank_bound=d.cert_power_order.sum(min_count=1),
                energy_splits=(d.energy_nref < d.n).sum(),
                **{
                    "split_" + str(j): int((d.gap >= j / 100).sum())
                    for j in (130, 140, 150, 160, 170)
                },
            )
        )
    save(rows, out, "selection_radius")
    if standalone:
        return
    raw = pd.read_csv(root / "edges.csv")
    e = graph_bounds(raw[(raw.method == "CDSL") & (raw.ratio > 1)])
    # Use the original Linux arrays for graph diagnostics and powers.
    # The score-boundary check regenerates these seeds on Windows. The BLAS
    # vendor can change last bits, so preserve both hashes and check the fit.
    powers = pd.read_csv(root / "allocation.csv")
    joint = e.merge(
        powers.drop(columns="bound"),
        on=["seed", "profile", "input_sha", "ratio", "count"],
        validate="1:1",
    )
    z = joint.merge(
        data[data["case"] == "main"],
        left_on=["seed", "profile", "ratio"],
        right_on=["seed", "source", "ratio"],
        validate="1:1",
        suffixes=("", "_replay"),
    )
    np.testing.assert_array_equal(z.nref, z.nref_replay)
    np.testing.assert_allclose(z.gap, z.gap_replay, rtol=1e-10)
    np.testing.assert_allclose(z.kappa, z.kappa_replay, rtol=1e-10)
    assert len(z) == 4000
    z["contrast_bound"] = z.gap / z.kappa
    assert (z.nodes == z.nref).all()
    summaries = []
    for (source, ratio), d in z.groupby(["source", "ratio"]):
        summaries.append(
            {
                "source": source,
                "ratio": ratio,
                "n": len(d),
                "median_gap": d.gap.median(),
                "median_kappa": d.kappa.median(),
                "median_gap_kappa": d.contrast_bound.median(),
                "median_radius": d.radius.median(),
                "omega": d.cross.mean(),
                "valid_delta": d.delta.count(),
                "median_delta": d.delta.median(),
                "ref_ce": d.error.mean(),
                "exact": int((d.mistakes == 0).sum()),
                "certified_zero": int((d.bound == 0).sum()),
                "certified_at_most_one": int((d.bound <= 1).sum()),
            }
        )
    save(summaries, out, "reference_bound")


def quasar(root, out):
    data = pd.read_csv(root / "selection_qso.csv")
    assert len(data) == 200 and data.n.eq(800).all()
    assert (data.split.eq(data.gap >= 1.5)).all()
    assert (data.nref == data.class1 + data.class2).all()
    assert not data.loc[data["case"] == "original", "split"].any()
    rows = []
    effects = []
    for (case, source), d in data.groupby(["case", "source"]):
        assert len(d) == d.seed.nunique() == 50
        on = d[d.split == 1]
        for sample, q in (("all", d), ("split", on)):
            if not len(q):
                continue
            tags = {"case": case, "source": source, "sample": sample, "n": len(q)}
            methods = ("CDSL", "all", "energy", "random", "ALP_raw", "ALP_scaledunit")
            rows.append(
                dict(
                    **tags,
                    splits=int(q.split.sum()),
                    gap_min=q.gap.min(),
                    gap_max=q.gap.max(),
                    min1=q.class1.min(),
                    max1=q.class1.max(),
                    min2=q.class2.min(),
                    max2=q.class2.max(),
                    total_low=q.low_total.sum(),
                    low_selected=q.low_selected.sum(),
                    others_selected=(q.nref - q.low_selected).sum(),
                    omega=q.graph_cross.mean(),
                    omega_all=q.all_cross.mean(),
                    omega_random=q.random_cross.mean(),
                    **{
                        k: q[k].mean()
                        for k in (
                            *methods,
                            "rho_1",
                            "rho_2",
                            "energy_rho_1",
                            "energy_rho_2",
                        )
                    },
                )
            )
            for k in methods[1:]:
                effects.append(dict(**tags, control=k, **paired(q[k], q.CDSL)))
    save(rows, out, "quasar_quality")
    save(effects, out, "quasar_quality_pairs")


def geometry(root, out, *, standalone=False):
    mass = pd.read_csv(root / "geometry.csv")
    d = pd.read_csv(root / "permutation.csv")
    assert len(d) == 1260 and len(mass) == 550
    if standalone:
        # A new seven-file run has no historical comparison from the main study.
        z = mass.assign(error=np.nan)
    else:
        fields = pd.read_csv(root / "field_checks.csv")
        z = mass.merge(
            fields[fields.scope == "all"].drop(columns="case"),
            on=["source", "method", "seed"],
            validate="1:1",
        )
    assert len(z) == 550
    tab = z.groupby(["source", "method"], as_index=False).agg(
        omega=("omega", "mean"),
        ce=("ce", "mean"),
        archived_ce=("error", "mean"),
        sd=("band_sd", "mean"),
        min_curve=("smooth_stat", "min"),
        max_curve=("smooth_stat", "max"),
        max_degree_error=("dual", "max"),
    )
    save(tab, out, "feature_geometry")
    index = ["case", "source", "seed", "input_sha"]
    initial = d[d.rep == 0].set_index(index).ce
    assert initial.index.is_unique and len(initial) == 210
    q = d[d.rep != 0].merge(initial.rename("base"), on=index, validate="m:1")
    rows = []
    for (case, source), a in q.groupby(["case", "source"]):
        means = a.groupby("rep").ce.mean()
        rows.append(
            {
                "case": case,
                "source": source,
                "reorders": len(a),
                "original": a.base.mean(),
                "mean_ce": a.ce.mean(),
                "min_mean": means.min(),
                "max_mean": means.max(),
                "mean_d": a.d_change.mean(),
                "max_d": a.d_change.max(),
                "members_changed": (a.count_changes > 0).sum(),
                "size_changed": (a.nref != a.base_nref).sum(),
                "mean_abs_shift": (a.ce - a.base).abs().mean(),
                "mean_disagreement": a.label_change.mean(),
                "splits": (a.nref < a.n).sum(),
            }
        )
    save(rows, out, "order_effects")


def sweep(root, out):
    raw = pd.read_csv(root / "selection_grid.csv")
    mse = pd.read_csv(root / "selection_mse.csv")
    idx = ["source", "ratio", "seed", "size2"]
    assert len(raw) == 7000 and len(mse) == 42000
    assert raw.seed.nunique() == 500
    assert mse.groupby(idx).size().eq(6).all()
    assert mse.groupby(["seed", "sensor", "m"]).sensor_sha.nunique().eq(1).all()
    assert mse.groupby(idx).test_sha.nunique().eq(1).all()
    assert not mse.duplicated(idx + ["sensor", "m"]).any()
    assert (raw.split.eq(raw.gap >= 1.5)).all()
    assert raw.loc[raw.cert_selection == 1, "exact"].eq(1).all()
    assert raw.loc[raw.split == 0, "CDSL"].eq(raw.loc[raw.split == 0, "all"]).all()
    metrics = ["all", "ALP_scaledunit", "CDSL"]
    averaged = mse.groupby(idx)[metrics].mean().add_prefix("mse_")
    df = raw.merge(averaged, on=idx, validate="1:1")
    assert len(df) == 7000

    def same_reference_partition(row, control):
        # The first character identifies the hexadecimal label format.
        pos = np.fromstring(row.ids, sep=" ", dtype=int) + 1
        ref = np.frombuffer(row.CDSL_labels.encode("ascii"), dtype=np.uint8)[pos]
        alt = np.frombuffer(
            getattr(row, control + "_labels").encode("ascii"), dtype=np.uint8
        )[pos]
        match = ref == alt
        return bool(match.all() or not match.any())

    for control in ("all", "ALP_scaledunit"):
        df["same_" + control] = [
            same_reference_partition(v, control) for v in df.itertuples()
        ]
    # The transferred version shares every part of the recovery estimator.
    agree = df.same_ALP_scaledunit
    np.testing.assert_allclose(
        df.loc[agree, "mse_CDSL"],
        df.loc[agree, "mse_ALP_scaledunit"],
        atol=1.0e-9,
        rtol=1.0e-9,
    )
    a = df[df[["class1", "class2"]].min(axis=1) > 0].copy()
    assert len(a) == len(df)
    g = graph_bounds(
        a.rename(columns=lambda x: x.removeprefix("graph_")).rename(
            columns={"class1": "first", "nref": "nodes"}
        )
    )
    keys = ["source", "ratio"]
    rows = []
    pairs = []
    graphs = []
    for (source, ratio), d in g.groupby(keys):
        tag = {"source": source, "ratio": ratio, "n": len(d)}
        assert d.groupby("size2").size().eq(100).all() and len(d) == 500
        summary = dict(
            **tag,
            split=100 * d.split.mean(),
            exact=100 * d.exact.mean(),
            ranking=100 * d.rank_exact.mean(),
            median_gap=d.gap.median(),
            omega=d.cross.mean(),
            omega_all=d.all_cross.mean(),
            same_all=int(d.same_all.sum()),
            same_ensemble=int(d.same_ALP_scaledunit.sum()),
            gain_same_all=(d.mse_all - d.mse_CDSL)[d.same_all].mean(),
            gain_different_all=(d.mse_all - d.mse_CDSL)[~d.same_all].mean(),
            **{
                k: d[k].mean()
                for k in (
                    "CDSL",
                    "all",
                    "random",
                    "ALP_raw",
                    "ALP_scaledunit",
                    "mse_all",
                    "mse_CDSL",
                    "mse_ALP_scaledunit",
                )
            },
        )
        rows.append(summary)
        for loss in ("CE", "MSE"):
            prefix = "" if loss == "CE" else "mse_"
            controls = (
                ("all", "ALP_scaledunit", "ALP_raw", "random")
                if not prefix
                else ("all", "ALP_scaledunit")
            )
            for key in controls:
                pairs.append(
                    dict(
                        **tag,
                        loss=loss,
                        method=key,
                        **paired(d[prefix + key], d[prefix + "CDSL"], d.size2),
                    )
                )
        for case, b in (
            ("all", d),
            ("split_certified", d[d.cert_selection == 1]),
            ("split_other", d[(d.split == 1) & (d.cert_selection == 0)]),
            ("no_split", d[d.split == 0]),
        ):
            if not len(b):
                continue
            graphs.append(
                {
                    "source": source,
                    "ratio": ratio,
                    "case": case,
                    "n": len(b),
                    "exact": b.exact.mean(),
                    "median_kappa": b.kappa.median(),
                    "median_gap": b.gap.median(),
                    "median_gap_kappa": b.gap_kappa.median(),
                    "omega": b.cross.mean(),
                    "valid_delta": b.delta.count(),
                    "median_delta": b.delta.median(),
                    "ref_ce": b.error.mean(),
                    "final_ce": b.CDSL.mean(),
                    "certified_zero": (b.bound == 0).sum(),
                    "certified_at_most_one": (b.bound <= 1).sum(),
                }
            )
    save(rows, out, "noise_transition")
    save(pairs, out, "noise_transition_pairs")
    save(graphs, out, "ranking_graph")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--tables", type=Path, default=ROOT / "outputs" / "tables")
    functions = (intervals, stability, quasar, geometry, sweep)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=[fn.__name__ for fn in functions])
    group.add_argument(
        "--standalone",
        action="store_true",
        help="Use only fresh selection records, without the main study's files",
    )
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Keep assertions enabled")
    if args.standalone:
        stability(args.results, args.tables, standalone=True)
        quasar(args.results, args.tables)
        geometry(args.results, args.tables, standalone=True)
        sweep(args.results, args.tables)
        return
    for fn in functions:
        if not args.only or fn.__name__ in args.only:
            fn(args.results, args.tables)


if __name__ == "__main__":
    main()
