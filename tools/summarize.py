"""Rebuild all numerical summaries used in the paper.

No training or random tie breaking occurs here. Design cells have equal weight.
Paired errors are subtracted BEFORE averaging and before rounding.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from controls import prediction, preprocessing, residuals

ROOT = Path(__file__).resolve().parents[1]
AXES = ["seed", "profile"]
SIM_KEYS = ["profile", "ratio", "count"]
FIELD_KEYS = ["case", "source", "seed", "method"]
CHANGE = [
    "raw_power",
    "residual",
    "corrected",
    "random",
    "unit_weight",
    "gap125",
    "gap175",
    "gap200",
]
PRIMARY = [
    "KSS",
    "EKSS24",
    "TSC_raw",
    "TSC",
    "ADSSC",
    "ALP1",
    "ALP_alt",
    "ALP",
    "ALP20",
    "ALP_alt_scale",
    "ALP_scale",
    "ALP20_scale",
    "CDSL",
]
CONTROLS = [
    "ALP20",
    "ALP20_scale",
    "ALP_scale",
    "ALP_reference",
    "all_graph",
    "random",
    "raw_energy",
    "ordinary_score",
    "uniform",
    "raw_power",
    "residual",
    "no_transform",
    "no_update",
    "unit_weight",
    "CDSL",
]


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")


def save(df, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        folder / (name + ".csv"), index=False, float_format="%.12g", lineterminator="\n"
    )


def simulation_data(results):
    info = read(results, "landscape_cases")
    assert len(info) == 5000 and not info.duplicated(AXES).any()
    assert (info.groupby(SIM_KEYS).size() == 100).all()
    assert np.array_equal(2 * (info["count"] + 6), info.n)
    assert (info.smooth == 0).all() and (info.dual_err <= 1e-4).all()
    assert (info.groupby("seed").size() == 2).all()
    idkeys = AXES + ["input_sha"]
    frames = []
    for fn, number in (("landscape", 22), ("matched", 4), ("threshold", 1)):
        records = read(results, fn)
        assert not records.duplicated(AXES + ["method"]).any()
        link = idkeys if "input_sha" in records.columns else AXES
        f = records.merge(info, on=link, validate="many_to_one")
        assert len(f) == len(records) == number * len(info), (fn, len(f), len(records))
        if "fit_sha" in f.columns:
            scaled = f.method.str.endswith("_scale")
            assert (f.loc[scaled, "fit_sha"] == f.loc[scaled, "scaled_sha"]).all()
            assert (f.loc[~scaled, "fit_sha"] == f.loc[~scaled, "input_sha"]).all()
        assert np.allclose(f.error, 100 * f.wrong / f.n, rtol=1e-12)
        frames.append(records[AXES + ["method", "error"]])
    wide = pd.concat(frames, ignore_index=True).pivot(
        index=AXES, columns="method", values="error"
    )
    data = info.merge(wide.reset_index(), on=AXES, validate="one_to_one")
    methods = list(wide.columns)
    a = read(results, "ablation")
    data = data.merge(
        a[idkeys + CHANGE + ["CDSL"]].rename(columns={"CDSL": "verify_cdsl"}),
        on=idkeys,
        validate="one_to_one",
    )
    assert len(data) == len(info)
    np.testing.assert_allclose(data.CDSL, 100 * data.verify_cdsl / data.n)
    for name in CHANGE:
        data[name] = 100 * data[name] / data.n
    np.testing.assert_allclose(data.CDSL, data.corrected)
    assert not data[methods + CHANGE].isna().any().any()
    return data, methods + CHANGE


def summaries(data, methods, design="count", expected=100):
    """Cell errors, paired intervals for the design mean, and directional counts.

    Each cell has independent trials. A 95% interval estimates Monte Carlo
    precision of the mean for a fixed finite design. The cell win count uses
    unrounded means. Trial ties in a two-class experiment are exact counts.
    """
    details = []
    summary = []
    for profile, d in data.groupby("profile"):
        for method in methods:
            row = d.loc[:, ["seed", "ratio", design, "CDSL"]].copy()
            row["comparison"] = d[method]
            row["difference"] = row.comparison - row.CDSL
            group = row.groupby(["ratio", design])
            bycell = group.agg(
                N=("seed", "size"),
                mean=("comparison", "mean"),
                sd=("comparison", "std"),
                cdsl=("CDSL", "mean"),
                gap=("difference", "mean"),
                paired_sd=("difference", "std"),
            )
            assert (bycell.N == expected).all()
            bycell["profile"] = profile
            bycell["method"] = method
            details.append(bycell.reset_index())
            for label, keep in (
                ("all", row.ratio > 0),
                ("equal", row.ratio == 1),
                ("unequal", row.ratio > 1),
            ):
                g = bycell.loc[
                    bycell.index.get_level_values(0).isin(row.loc[keep, "ratio"])
                ]
                diff = row.loc[keep, "difference"]
                se = np.sqrt((g.paired_sd**2 / g.N).sum()) / len(g)
                gap = g.gap.mean()
                summary.append(
                    {
                        "profile": profile,
                        "powers": label,
                        "method": method,
                        "trials": len(diff),
                        "cells": len(g),
                        "error": g["mean"].mean(),
                        "cdsl": g.cdsl.mean(),
                        "delta": gap,
                        "se": se,
                        "low": gap - 1.96 * se,
                        "high": gap + 1.96 * se,
                        "cells_lower": int((g.gap > 1e-12).sum()),
                        "cells_equal": int((g.gap.abs() <= 1e-12).sum()),
                        "trials_lower": int((diff > 1e-12).sum()),
                        "trials_equal": int((diff.abs() <= 1e-12).sum()),
                    }
                )
    return pd.concat(details, ignore_index=True), pd.DataFrame(summary)


def main_grid(results, dest):
    d, methods = simulation_data(results)
    details, summary = summaries(d, methods)
    save(details, dest, "cell_errors")
    save(summary, dest, "paired_errors")
    # The original q=24 fills the entire ensemble affinity row when N1=N2=6.
    # Keep the 128 starts and re-evaluate q=6, 12 and 24 on these same trials.
    sensitivity = read(results, "cutoff")
    indices = ["profile", "seed", "ratio", "input_sha"]
    short = sensitivity.pivot(
        index=indices, columns="method", values="error"
    ).reset_index()
    short = short.merge(
        d[d.n == 24][indices + ["count", "CDSL", "ALP20"]],
        on=indices,
        validate="one_to_one",
    )
    assert len(short) == 1000 and not short.isna().any().any()
    np.testing.assert_allclose(short.ALP20, short.ALP_q24)
    cells, cutoff = summaries(short, ["ALP_q06", "ALP_q12", "ALP_q24"])
    save(cells, dest, "cutoff_cells")
    save(cutoff, dest, "cutoff_paired")
    for title, names in (
        ("simulation_methods", PRIMARY + ["oracle", "oracle_scale"]),
        ("simulation_controls", CONTROLS),
    ):
        frame = summary.pivot(
            index="method", columns=["profile", "powers"], values="error"
        ).loc[names]
        cols = [
            (p, b)
            for p in ["isotropic", "diagonal"]
            for b in ["equal", "unequal", "all"]
        ]
        frame = frame.loc[:, cols]
        frame.columns = [a + "_" + b for a, b in cols]
        save(frame.reset_index(), dest, title)
    # The first count is the only balanced design (N1=N2=6); the other
    # four designs have more rows at the second power. Equal weights per cell.
    extra = []
    for size, t in [("balanced", d[d["count"] == 6]), ("larger", d[d["count"] > 6])]:
        _, short = summaries(t, methods)
        extra.append(short.assign(second_group=size))
    by_count = pd.concat(
        extra + [summary.assign(second_group="all")], ignore_index=True
    )
    save(by_count, dest, "size_comparisons")
    raw = read(results, "matched")
    trial = read(results, "landscape")
    levels = pd.concat(
        [
            f[f.method.isin(tags)][AXES + ["method", "wrong", "quiet_wrong"]]
            for f, tags in [
                (trial, ["CDSL", "ALP", "ALP_alt"]),
                (raw, ["ALP20", "ALP20_scale"]),
            ]
        ],
        ignore_index=True,
    )
    levels = levels.merge(
        d[AXES + ["count", "ratio", "n"]], on=AXES, validate="many_to_one"
    )
    # A tie in total CE admits both binary permutations. Average their
    # subgroup errors so the result is invariant to the output label names.
    tie = levels.wrong * 2 == levels.n
    levels.loc[tie, "quiet_wrong"] = 6
    levels["first_group_ce"] = 100 * levels.quiet_wrong / 12
    levels["second_group_ce"] = (
        100 * (levels.wrong - levels.quiet_wrong) / (levels.n - 12)
    )
    levels["ce"] = 100 * levels.wrong / levels.n
    np.testing.assert_allclose(
        levels.ce,
        (12 * levels.first_group_ce + (levels.n - 12) * levels.second_group_ce)
        / levels.n,
    )
    levels = levels.assign(powers=np.where(levels.ratio == 1, "equal", "unequal"))
    group_errors = (
        levels.groupby(["profile", "powers", "count", "method"])[
            ["first_group_ce", "second_group_ce", "ce"]
        ]
        .mean()
        .reset_index()
    )
    save(group_errors, dest, "group_errors")
    a = read(results, "ablation")
    c = read(results, "contrasts")
    metric = a.merge(
        d[AXES + ["ratio", "count", "n", "input_sha"]],
        on=AXES + ["input_sha"],
        validate="one_to_one",
    )
    metric["powers"] = np.where(metric.ratio == 1, "equal", "unequal")
    profilecols = ["raw_power_rmse", "residual_rmse", "corrected_rmse"]
    save(
        metric.groupby(["profile", "powers", "count"])[profilecols]
        .mean()
        .reset_index(),
        dest,
        "profile_errors",
    )
    d2 = d.merge(
        c,
        on=AXES + ["input_sha", "ratio", "count", "gap", "nref"],
        validate="one_to_one",
    )
    assert len(d2) == len(d) == len(a)
    assert (d2.planted_retained == d2.nquiet).all()
    by = d2.assign(exact=(d2.nref == 12) & (d2.nquiet == 12), no_split=d2.nref == d2.n)
    sel = (
        by.groupby(["profile", "ratio"])
        .agg(
            trials=("seed", "size"),
            exact=("exact", "sum"),
            no_split=("no_split", "sum"),
            same_references=("plain_equal", "sum"),
            median_gap=("gap", "median"),
            cdsl=("CDSL", "mean"),
            all_graph=("all_graph", "mean"),
            unit_weight=("unit_weight", "mean"),
            uniform=("uniform", "mean"),
            no_update=("no_update", "mean"),
            iso_pair=("unscaled_bb", "mean"),
            cdsl_pair=("estimated_bb", "mean"),
        )
        .reset_index()
    )
    save(sel, dest, "reference_checks")
    ranking = read(results, "allocation")
    rank = d2.merge(
        ranking,
        on=AXES + ["input_sha", "ratio", "count", "nref", "gap"],
        validate="one_to_one",
    )
    assert len(rank) == len(ranking) == len(d)
    assert np.all(
        rank.quiet_set
        == ((rank.nref == 12) & (rank.nquiet == 12) & (rank.nref < rank.n))
    )
    iso = rank[rank.profile == "isotropic"]
    assert np.all(iso.bound <= iso.fraction + 1e-12)
    realized = np.where(iso.split, np.minimum(1, iso.gap / iso.kappa) ** 2, 1)
    np.testing.assert_allclose(iso.bound, realized, atol=1e-12, rtol=1e-11)
    spread = iso.loc[iso.ratio > 1]
    bounds = (
        spread.groupby("ratio")
        .agg(
            trials=("seed", "size"),
            order_certificates=("ordering", "sum"),
            exact=("quiet_set", "sum"),
            mean_fraction=("fraction", "mean"),
            median_bound=("bound", "median"),
            mean_bound=("bound", "mean"),
        )
        .reset_index()
    )
    bounds.loc[len(bounds)] = [
        "pooled",
        len(spread),
        spread.ordering.sum(),
        spread.quiet_set.sum(),
        spread.fraction.mean(),
        spread.bound.median(),
        spread.bound.mean(),
    ]
    save(bounds, dest, "contrast_bounds")
    edges = read(results, "edges").merge(
        d[AXES + ["ratio", "count", "n", "nref", "input_sha", "all_graph", "CDSL"]],
        on=AXES + ["input_sha", "ratio", "count"],
        validate="many_to_one",
    )
    assert len(edges) == 10000 and not edges.duplicated(AXES + ["method"]).any()
    assert set(edges.method) == {"CDSL", "all_graph"}
    is_full = edges.method == "all_graph"
    assert np.all(edges.nodes == np.where(is_full, edges.n, edges.nref))
    np.testing.assert_allclose(
        edges.error[is_full], edges.all_graph[is_full], atol=1e-10
    )
    assert np.all((edges.lower >= 0) & (edges.lower <= edges.alignment + 1e-6))
    assert np.all((edges.cross >= 0) & (edges.cross <= 1 + 1e-4))
    delta = edges.third - edges.second
    lower = np.clip((edges.third - 2 * edges.cross) / np.maximum(delta, 1e-8), 0, 1)
    np.testing.assert_allclose(edges.lower, np.where(delta > 1e-8, lower, 0), atol=1e-7)
    size_hi = np.maximum(edges["first"], edges.nodes - edges["first"])
    size_lo = edges.nodes - size_hi
    penalty = np.sqrt(2 * np.sqrt(edges.nodes * size_hi) * (1 - np.sqrt(edges.lower)))
    np.testing.assert_allclose(edges.upper, edges.scatter + penalty, atol=1e-10)
    np.testing.assert_allclose(edges.limit, np.sqrt(2 * size_lo / (size_lo + 1)))
    assert np.array_equal(edges.certified, edges.upper < edges.limit - 1e-8)
    assert (edges.loc[edges.certified == 1, "error"] == 0).all()
    evals = edges.assign(powers=np.where(edges.ratio > 1, "unequal", "equal"))
    graph = (
        evals.groupby(["profile", "powers", "method"])
        .agg(
            trials=("seed", "size"),
            cross=("cross", "mean"),
            alignment=("alignment", "mean"),
            bound=("lower", "mean"),
            median_bound=("lower", "median"),
            graph_label_error=("error", "mean"),
            exact_partitions=("error", lambda e: int((e == 0).sum())),
            certified_partitions=("certified", "sum"),
        )
        .reset_index()
    )
    save(graph, dest, "graph_alignment")
    init = read(results, "initialization")
    assert len(init) == 4000 and (init.groupby("seed").input_sha.nunique() == 1).all()
    check = init.assign(
        exact=(init.nref == 12) & (init.nquiet == 12), all_nodes=init.nref == 468
    )
    out = (
        check.groupby(["ratio", "method"])
        .agg(
            mean=("error", "mean"),
            sd=("error", "std"),
            reference_matches=("exact", "sum"),
            full_graph=("all_nodes", "sum"),
        )
        .reset_index()
    )
    out.loc[out.method == "ALP20", ["reference_matches", "full_graph"]] = np.nan
    save(out, dest, "initialization")


def sample_grid(results, dest):
    f = read(results, "quantity")
    assert len(f) == 9000 and not f.duplicated(["seed", "method"]).any()
    assert (f.groupby("seed").input_sha.nunique() == 1).all()
    assert np.allclose(f.error, 100 * f.wrong / f.n, rtol=1e-12)
    wide = f.pivot(
        index=["ratio", "quiet", "seed"], columns="method", values="error"
    ).reset_index()
    wide["profile"] = "isotropic"
    details, summary = summaries(wide, ["ALP20", "EKSS24", "CDSL"], "quiet")
    save(details, dest, "quantity_cells")
    save(summary, dest, "quantity_paired")


def published(results, dest):
    saved = read(results, "released")
    assert len(saved) == 4000
    rows = []
    cells = []
    for name, x in saved.groupby("case"):
        n = 50 if name == "grid" else 25
        assert (x.groupby("seed").input_sha.nunique() == 1).all()
        assert set(x.method) == {"CDSL", "ALP20"}
        idx = ["seed", "ratio", "n1", "n2", "trial"]
        tab = x.pivot(index=idx, columns="method", values="error").reset_index()
        assert len(tab) == (1250 if name == "grid" else 750)
        assert not tab.isna().any().any()
        tab["profile"] = "notebook_" + name
        design = "n2" if name == "grid" else "n1"
        detail, means = summaries(tab, ["ALP20"], design=design, expected=n)
        detail = detail.rename(columns={design: "variable_count"})
        rows.append(means)
        cells.append(detail)
    save(pd.concat(rows), dest, "released_pairs")
    save(pd.concat(cells), dest, "released_cells")


def field_data(results):
    full = read(results, "spectra")
    extra = pd.concat(
        [read(results, "field_checks"), read(results, "normalized")], ignore_index=True
    )
    comp = extra.loc[extra.method == "CDSL_check"].copy()
    comp["method"] = "CDSL"
    merged = comp.merge(full, on=FIELD_KEYS + ["scope"], validate="one_to_one")
    assert len(merged) == len(comp) == 160
    for name in ["error", "ari", "miou", "macro", "wrong"]:
        np.testing.assert_allclose(merged[name + "_x"], merged[name + "_y"])
    out = pd.concat([full, extra.loc[extra.method != "CDSL_check"]], ignore_index=True)
    assert not out.duplicated(FIELD_KEYS + ["scope"]).any()
    return out


def field(results, dest):
    out = field_data(results)
    keys = ["case", "source", "scope", "method"]
    stats = []
    for key, f in out.groupby(keys):
        case, _source, _scope, _method = key
        assert len(f) == (50 if case == "qso" else 10)
        row = dict(zip(keys, key, strict=True))
        row["trials"] = len(f)
        for metric in ["error", "span_error", "miou", "ari", "macro"]:
            row[metric] = f[metric].mean()
            row[metric + "_sd"] = f[metric].std(ddof=1)
        stats.append(row)
    save(pd.DataFrame(stats), dest, "field_methods")
    win = []
    for key, frame in out.groupby(keys[:3]):
        tab = frame.pivot(index="seed", columns="method", values="error")
        assert not tab.isna().any().any()
        for other in tab.columns:
            diff = tab[other] - tab.CDSL
            win.append(
                dict(zip(keys[:3], key, strict=True))
                | {
                    "method": other,
                    "pairs": len(tab),
                    "delta": diff.mean(),
                    "median": diff.median(),
                    "lower": int((diff > 0).sum()),
                    "equal": int((diff == 0).sum()),
                    "higher": int((diff < 0).sum()),
                }
            )
    save(pd.DataFrame(win), dest, "field_pairs")
    # Two-by-two comparison in Table 4. A positive difference is a CE reduction.
    names = ["uniform_no_transform", "no_transform", "uniform", "CDSL"]
    factors = (
        out.loc[(out.scope == "all") & out.method.isin(names)]
        .pivot(index=["case", "source", "seed"], columns="method", values="error")[
            names
        ]
        .reset_index()
    )
    assert len(factors) == 120 and not factors.isna().any().any()
    factors["effect_without_J"] = factors.uniform_no_transform - factors.no_transform
    factors["effect_with_J"] = factors.uniform - factors.CDSL
    factors["interaction"] = factors.effect_with_J - factors.effect_without_J
    save(factors, dest, "metric_interaction")
    locked = read(results, "upstream")
    assert len(locked) == 320
    outcomes = []
    for name, z in locked.groupby("case"):
        assert (z.groupby("seed").input_sha.nunique() == 1).all()
        tab = z.pivot(index="seed", columns="method", values="error")
        diff = tab.ALP - tab.CDSL
        assert len(diff) == {"scene": 10, "spectrum400": 50, "spectrum200": 100}[name]
        outcomes.append(
            {
                "case": name,
                "pairs": len(diff),
                "ALP": tab.ALP.mean(),
                "CDSL": tab.CDSL.mean(),
                "delta": diff.mean(),
                "lower": (diff > 0).sum(),
                "equal": (diff == 0).sum(),
                "higher": (diff < 0).sum(),
            }
        )
    save(pd.DataFrame(outcomes), dest, "upstream_pairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--dest", type=Path, default=ROOT / "outputs" / "tables")
    p.add_argument(
        "--only",
        nargs="+",
        choices=[
            "main_grid",
            "sample_grid",
            "field",
            "published",
            "residuals",
            "preprocessing",
            "prediction",
        ],
    )
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    for fn in (
        main_grid,
        sample_grid,
        field,
        published,
        residuals,
        preprocessing,
        prediction,
    ):
        if a.only and fn.__name__ not in a.only:
            continue
        fn(a.results, a.dest)
        print(fn.__name__, "complete")


if __name__ == "__main__":
    main()
