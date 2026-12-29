"""Paired summaries for ranking, matched preprocessing and new-signal recovery."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student


def read(src, key):
    return pd.read_csv(Path(src) / (key + ".csv"), float_precision="round_trip")


def save(records, dest, key):
    dest.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(
        dest / (key + ".csv"), float_format="%.13g", index=False, lineterminator="\n"
    )


def paired(values, cell=True):
    """Intervals for one pre-specified average, conditional on dataset for spectra."""
    if cell:
        tab = values.groupby((values.index - values.index.min() // 100 * 100) // 100)
        assert (tab.size() == 100).all()
        se = np.sqrt((tab.var() / 100).sum()) / len(tab)
        q = 1.96
    else:
        se = values.std() / np.sqrt(len(values))
        q = student.ppf(0.975, len(values) - 1)
    diff = values.mean()
    return {
        "diff": diff,
        "lo": diff - q * se,
        "hi": diff + q * se,
        "wins": int((values > 0).sum()),
        "ties": int((values == 0).sum()),
        "losses": int((values < 0).sum()),
    }


def tag(x):
    name = x["source"].copy()
    grid = x["case"] == "grid"
    eq = grid & (x.seed < 29100500)
    name.loc[eq] = name[eq] + "_equal"
    init = x["case"] == "init"
    name.loc[init] = "init"
    name.loc[init & (x.seed < 29830100)] = "init_equal"
    return name


def residuals(results, dest):
    dc = read(results, "score_checks")
    proj = read(results, "projectors")
    assert len(dc) == 6110 and len(proj) == 8 * len(dc)
    dc["design"] = tag(dc)
    proj["design"] = tag(proj)
    ranking = []
    diagnostics = []
    for design, s in dc.groupby("design"):
        b = proj[proj.design == design]
        assert len(b) == 8 * len(s)
        summary = {
            "design": design,
            "trials": len(s),
            "blocks": len(b),
            "error": s.error.mean(),
            "q_min": b.q.min(),
            "q_max": b.q.max(),
            "q_median": b.q.median(),
            "q_mean": b.q.mean(),
            "empty": (b.q == 0).sum(),
            "h_median": b.h.median(),
            "h_max": b.h.max(),
            "cond_median": b.condition.median(),
            "cond_max": b.condition.max(),
            "min_class": s.min_class.min(),
            "max_degree_error": s.dual_error.max(),
            "smooth_min": s.smooth_ratio.min(),
            "smooth_max": s.smooth_ratio.max(),
            "median_time": s.seconds.median(),
        }
        for change in ["b4", "b16", "half", "none", "smooth50", "smooth100"]:
            summary[change] = s[change].mean()
            if change + "_set" in s:
                summary[change + "_set"] = s[change + "_set"].sum()
        if b.original.notna().all():
            summary.update(
                capture=100 * (1 - b.residual.sum() / b.original.sum()),
                bias_low=b.bias_low.sum() / b.low.sum(),
                bias_high=b.bias_high.sum() / b.high.sum(),
            )
        diagnostics.append(summary)
        if design not in ("isotropic", "diagonal", "init"):
            continue
        s = s.set_index("seed")
        for method, count, ranked in (
            ("none", "none_exact", "raw_rank_exact"),
            ("raw_rank", "raw_exact", "raw_rank_exact"),
            ("ordinary", "plain_exact", "plain_rank_exact"),
            ("total_scale", "exact", "rank_exact"),
            ("error", "exact", "rank_exact"),
        ):
            ranking.append(
                dict(
                    design=design,
                    method="CDSL" if method == "error" else method,
                    N=len(s),
                    exact=int(s[count].sum()),
                    ordered=int(s[ranked].sum()),
                    error=s[method].mean(),
                    **paired(s[method] - s.error),
                )
            )
    save(ranking, dest, "selection_controls")
    save(diagnostics, dest, "projector_checks")
    data = read(results, "spectra")
    rows = []
    for case, source, comp in (
        ("qso", "supplied", "ALP64"),
        ("qso", "centered", "ALP64"),
        ("pines", "training_mean", "ALP"),
    ):
        a = data[(data["case"] == case) & (data.source == source)]
        for scope, h in a.groupby("scope"):
            for metric in ("error", "miou", "ari"):
                table = h.pivot(index="seed", columns="method", values=metric)
                side = 1 if metric == "error" else -1
                rows.append(
                    dict(
                        case=case,
                        source=source,
                        scope=scope,
                        metric=metric,
                        method=comp,
                        n=len(table),
                        base=table[comp].mean(),
                        cdsl=table.CDSL.mean(),
                        **paired(side * (table[comp] - table.CDSL), False),
                    )
                )
    save(rows, dest, "paired_spectra")


def preprocessing(results, dest):
    a = read(results, "preprocess")
    assert len(a) == 4000 * 12 + 110 * 5
    assert not a.duplicated(["case", "source", "seed", "method"]).any()
    rows = []
    for (case, source), df in a.groupby(["case", "source"]):
        grid = case == "grid"
        f = df.pivot(index="seed", columns="method", values="error")
        assert f.notna().all().all()
        parts = {"all": f}
        if grid:
            assert len(f) == 2000
            small = ((f.index - 29100000) // 100) % 5 == 0
            parts.update(balanced=f[small], larger=f[~small])
        for tag0, z in parts.items():
            for method in z:
                diff = z[method] - z.CDSL
                fields = dict(
                    case=case,
                    source=source,
                    second_group=tag0,
                    method=method,
                    n=len(z),
                    error=z[method].mean(),
                    cdsl=z.CDSL.mean(),
                    sd=z[method].std(),
                    **paired(diff, grid),
                )
                if grid:
                    fields["cells_lower"] = int(
                        (diff.groupby(diff.index // 100).mean() > 0).sum()
                    )
                rows.append(fields)
    save(rows, dest, "matched_preprocessing")


def prediction(results, dest):
    a = read(results, "compression")
    assignments = read(results, "preprocess")
    counts = assignments.loc[assignments["case"] == "grid"].pivot(
        index=["source", "seed"], columns="method", values="min_support"
    )
    assert len(counts) == 4000 and counts.CDSL.ge(3).all()
    assert len(a) == 24000 and not a.duplicated(["source", "seed", "sensor", "m"]).any()
    columns = [
        "HePPCAT6",
        "ALP_raw_24",
        "ALP_scaled_24",
        "ALP_scaled_unit_24",
        "ALP_B0_24",
        "ALP_B1_24",
        "ALP_B1_6",
        "single_class",
        "one_power",
        "hard",
        "CDSL",
    ]
    assert np.isfinite(a[columns]).all().all()
    pairs = []
    cells = []
    for suffix in ("", "_unseen"):
        cols = [n + suffix for n in columns]
        view = a[["source", "sensor", "m", "seed", *cols]].rename(
            columns=dict(zip(cols, columns, strict=True))
        )
        for source, v in view.groupby("source"):
            groups = [
                *v.groupby(["sensor", "m"]),
                (("average", 0), v.groupby("seed", as_index=False)[columns].mean()),
            ]
            for (sensor, m), g in groups:
                assert len(g) == 2000
                data = g.set_index("seed")
                for name in columns:
                    stats = paired(data[name] - data.CDSL)
                    d = data[columns].groupby(data.index // 100).mean()
                    head = {
                        "loss": "hidden" if suffix else "full",
                        "source": source,
                        "sensor": sensor,
                        "m": m,
                        "method": name,
                    }
                    avg = data[name].mean()
                    # Keep all draws in the primary analysis. Also compare
                    # pairs with at least rank-many assigned references per
                    # class on both sides, weighting design cells equally.
                    diagnostic = {}
                    if name.startswith("ALP_"):
                        keep = counts.loc[source, name].reindex(data.index)
                        assert keep.notna().all()
                        sub = data.loc[keep.ge(3), [name, "CDSL"]]
                        by_cell = sub.groupby(sub.index // 100).mean()
                        assert len(by_cell) == 20
                        ref_mse, ours = by_cell.mean().to_numpy()
                        diagnostic = {
                            "supported_pairs": len(sub),
                            "supported_mse": ref_mse,
                            "supported_cdsl": ours,
                            "supported_reduction": 100 * (1 - ours / ref_mse),
                        }
                    pairs.append(
                        dict(
                            **head,
                            n=len(data),
                            mse=avg,
                            sd=data[name].std(),
                            cdsl=data.CDSL.mean(),
                            reduction=100 * stats["diff"] / avg,
                            cells_lower=int((d[name] > d.CDSL).sum()),
                            **stats,
                            **diagnostic,
                        )
                    )
                    for index, rec in d.iterrows():
                        i, j = divmod(int(index - 291000), 5)
                        cells.append(
                            dict(
                                **head,
                                row=i,
                                col=j,
                                n=100,
                                mse=rec[name],
                                cdsl=rec.CDSL,
                                diff=rec[name] - rec.CDSL,
                            )
                        )
    save(pairs, dest, "recovery_methods")
    save(cells, dest, "recovery_cells")
