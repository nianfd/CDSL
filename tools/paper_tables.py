"""Turn aggregate result CSVs into the paper tables with verified display ties."""

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tab = ROOT / "tables"
blocks = {}


def read(name):
    return pd.read_csv(tab / (name + ".csv"))


def fmt(v, n=2):
    assert np.isfinite(v)
    z = Decimal(f"{v:.10f}").quantize(Decimal("1." + "0" * n), rounding=ROUND_HALF_UP)
    return f"{z:.{n}f}"


def bold(x):
    return r"\textbf{" + str(x) + "}"


def write(key, s):
    assert "@@" not in s
    blocks[key] = s.strip() + "\n"


def row(c):
    return " & ".join(c) + r" \\"


def footer():
    return "\n" + r"\bottomrule" + "\n" + r"\end{tabular*}" + "\n" + r"\end{table}"


def head(tag, cap, n, alignment="", fs="small", spacing=2.0):
    if not alignment:
        alignment = "l" + "r" * (n - 1)
    return (
        r"""\begin{table}[t]
\centering
\caption{"""
        + cap
        + r"""}
\label{tab:"""
        + tag
        + r"""}
"""
        + chr(92)
        + fs
        + r"""
\renewcommand{\arraystretch}{1.05}
\setlength{\tabcolsep}{"""
        + str(spacing)
        + r"""pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"""
        + alignment
        + r"""@{}}
\toprule
"""
    )


def body(names, df, digits, sense, rule=(), out=(), errors=None):
    rounded = [
        [fmt(v, n) for v, n in zip(rr, digits, strict=True)] for rr in df.to_numpy()
    ]
    assert df.shape == (len(names), len(digits))
    best = []
    for j, sig in enumerate(sense):
        q = [Decimal(vals[j]) for m, vals in zip(df.index, rounded) if m not in out]
        best.append(min(q) if sig < 0 else max(q))
    lines = []
    for i, (method, values) in enumerate(zip(df.index, rounded, strict=True)):
        if method in rule:
            lines.append(r"\midrule")
        line = [names[method]]
        for j, val in enumerate(values):
            mark = method not in out and best[j] == Decimal(val)
            display = bold(val) if mark else val
            if errors is not None:
                display += r"\,(" + fmt(errors.iloc[i, j], digits[j]) + ")"
            line.append(display)
        lines.append(row(line))
    return "\n".join(lines)


def grid_cells(keys, show_equal):
    tab = (
        read("size_comparisons")
        .set_index(["profile", "powers", "second_group", "method"])
        .sort_index()
    )
    cols = []
    for bands in ("isotropic", "diagonal"):
        if show_equal:
            cols.append(tab.loc[(bands, "equal", "all"), "error"])
        for size in ("balanced", "larger", "all"):
            cols.append(tab.loc[(bands, "unequal", size), "error"])
    return pd.concat(cols, axis=1, ignore_index=True).loc[list(keys)]


def simulation():
    d = read("simulation_methods").set_index("method")
    names = {
        "KSS": r"KSS~\citep{kss}",
        "EKSS24": r"EKSS~\citep{ekss}",
        "TSC_raw": r"TSC~\citep{tsc}, raw",
        "TSC": r"TSC~\citep{tsc}, unit length",
        "ADSSC": r"A-DSSC~\citep{dssc}",
        "ALP1": r"ALPCAHUS~\citep{alp}, single",
        "ALP_alt": r"ALPCAHUS~\citep{alp}, $(24,5)$",
        "ALP": r"ALPCAHUS~\citep{alp}, $(64,10)$",
        "ALP20": r"ALPCAHUS~\citep{alp}, $(24,20)$",
        "ALP_alt_scale": r"ALPCAHUS~\citep{alp}, $(24,5)$ scaled",
        "ALP_scale": r"ALPCAHUS~\citep{alp}, $(64,10)$ scaled",
        "ALP20_scale": r"ALPCAHUS~\citep{alp}, $(24,20)$ scaled",
        "CDSL": r"\textbf{CDSL (ours)}",
        "oracle": r"Noisy oracle~\citep{alp}",
        "oracle_scale": r"Noisy oracle with CDSL scaling",
    }
    assert list(names) == list(d.index)
    cap = r"Clustering error (CE, \%) at $N_1=6$ and $p=100$. (a) Each profile includes 20 unequal-power cells (four at $N_2=6$) and five equal-power cells. ALPCAHUS settings are (cutoff, inner iterations). (b) Mean CE across the 20 unequal-power cells against ALPCAHUS $(24,20)$. Scaled inputs use CDSL feature scales. The reference rows use the same update and assignment. Gains are paired CE reductions by CDSL in percentage points with 95\% intervals. Bold numbers mark the best unsupervised CE in each column, including ties."
    # Compare the authors' ensemble directly with CDSL before the variants.
    primary = ("ALP20", "CDSL")
    order = [*primary, *(key for key in names if key not in primary)]
    # Within each profile lead with the 20 unequal-power cells and their split.
    df = grid_cells(order, True).iloc[:, [3, 1, 2, 0, 7, 5, 6, 4]]
    tx = (
        head("main", cap, 9, fs="footnotesize", spacing=1.15)
        + r"""(a) Methods & \multicolumn{4}{c}{Isotropic noise} & \multicolumn{4}{c}{Anisotropic noise}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
& \multicolumn{3}{c}{$\nu_2>\nu_1$} & $\nu_2=\nu_1$ & \multicolumn{3}{c}{$\nu_2>\nu_1$} & $\nu_2=\nu_1$\\
\cmidrule(lr){2-4}\cmidrule(lr){6-8}
Method & All & $N_2=6$ & $N_2>6$ & All & All & $N_2=6$ & $N_2>6$ & All\\
\midrule
"""
        + body(
            names,
            df,
            [2] * 8,
            [-1] * 8,
            ("KSS", "ALP1", "ALP_alt_scale", "oracle"),
            ("oracle", "oracle_scale"),
        )
        + matched_panel()
    )
    write("main_table", tx)


def matched_panel():
    results = read("matched_preprocessing")
    data = (
        results[(results["case"] == "grid") & (results.second_group == "all")]
        .set_index(["source", "method"])
        .sort_index()
    )
    names = {
        "ALP_scaled_unit_24": r"All, feature scaling then unit norm",
        "ALP_ref_24": r"Scaled references $t_i$",
        "ALP_B0_24": r"Unit references $B_0$",
        "ALP_B1_24": r"Transformed references $B_1$",
        "CDSL": bold(r"CDSL (ours) on $B_1$"),
    }
    tx = r"""
\bottomrule
\end{tabular*}
\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
(b) ALPCAHUS inputs & \multicolumn{2}{c}{Isotropic noise} & \multicolumn{2}{c}{Anisotropic noise}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
& CE & Gain [95\% interval] & CE & Gain [95\% interval]\\
\midrule
"""
    # Panel (b) is a separate paired run. Use its own CDSL row and
    # compare every displayed CE, including ties after rounding.
    profiles = ("isotropic", "diagonal")
    panels = {p: data.loc[p].loc[list(names)] for p in profiles}
    minimum = {}
    for profile, panel in panels.items():
        assert panel.index.is_unique and panel.n.eq(2000).all()
        np.testing.assert_allclose(
            panel.cdsl, panel.loc["CDSL", "error"], atol=1e-8, rtol=0
        )
        minimum[profile] = min(Decimal(fmt(v)) for v in panel.error)
    for method, label in names.items():
        if method == "CDSL":
            tx += r"\midrule" + "\n"
        line = [label]
        for source in profiles:
            item = panels[source].loc[method]
            assert abs(item.error - item.cdsl - item["diff"]) < 1e-8
            value = fmt(item.error)
            line.append(bold(value) if Decimal(value) == minimum[source] else value)
            if method == "CDSL":
                line.append(r"---")
            else:
                line.append(
                    fmt(item["diff"])
                    + r" \,["
                    + fmt(item.lo)
                    + ", "
                    + fmt(item.hi)
                    + "]"
                )
        tx += row(line) + "\n"
    return tx.rstrip() + footer()


def selection_panel():
    vals = read("selection_controls").set_index(["design", "method"])
    names = {
        "none": r"No projection ($q=0$)",
        "raw_rank": "Rank by total energy",
        "ordinary": "Rank by ordinary residual energy",
        "total_scale": "Scales from feature energies",
        "CDSL": bold("CDSL (ours)"),
    }
    order = ("init", "isotropic", "diagonal")
    data = pd.concat(
        [vals.loc[item, ["exact", "error"]].loc[list(names)] for item in order], axis=1
    )
    return (
        "\n"
        + r"""\bottomrule
\end{tabular*}
\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
(b) Reference selection & \multicolumn{2}{c}{$p=50$, isotropic} & \multicolumn{2}{c}{$p=100$, isotropic} & \multicolumn{2}{c}{$p=100$, anisotropic}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Modification & Exact & CE & Exact & CE & Exact & CE\\
\midrule
"""
        + body(names, data, [0, 2] * 3, [1, -1] * 3, ("CDSL",))
        + footer()
    )


def controls():
    fixed = {
        "all_graph": "Graph on all observations",
        "random": "Random set of the same size",
        "uniform": "Equal feature weights",
        "residual": "Uncorrected residual variances",
        "no_transform": r"No directional attenuation ($J=I_p$)",
        "no_update": "No basis update",
        "unit_weight": r"Unit multiplier in \eqref{eq:update}",
        "CDSL": bold("CDSL (ours)"),
    }
    numbers = grid_cells(fixed, False)
    cap = r"CDSL ablations at unequal noise powers. (a) Mean CE (\%) by sample count at $p=100$. (b) \emph{Exact} gives the number of trials selecting just the 12 quieter observations, out of 900 at $p=50$, $N_2=228$ and 2,000 per noise profile at $p=100$. Bold numbers mark column optima within each panel."
    tx = (
        head("controls", cap, 7, fs="footnotesize", spacing=1.6)
        + r"""(a) Graph and update & \multicolumn{3}{c}{Isotropic noise} & \multicolumn{3}{c}{Anisotropic noise}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Modification & $N_2=6$ & $N_2>6$ & All & $N_2=6$ & $N_2>6$ & All\\
\midrule
"""
        + body(fixed, numbers, [2] * 6, [-1] * 6, ("CDSL",))
        + selection_panel()
    )
    write("controls_table", tx)


def quasar_rows():
    """Unrounded held-out errors and paired gains on one reserved panel."""
    panel = read("quasar_transfer").set_index(["source", "method"])
    methods = {
        "ALP64_refit": r"ALPCAHUS~\citep{alp} + LR-ALPCAH",
        "CDSL_refit": "CDSL + LR-ALPCAH",
        "CDSL": r"\textbf{CDSL (ours)}",
    }
    lines = [
        r"(a) Quasars & \multicolumn{2}{c}{Supplied} & \multicolumn{2}{c}{Centered}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & CE & Gain [95\% CI] & CE & Gain [95\% CI] \\",
        r"\midrule",
    ]
    for key, title in methods.items():
        if key == "CDSL":
            lines.append(r"\midrule")
        cells = [title]
        for mode in ("supplied", "centered"):
            item = panel.loc[(mode, key)]
            ce = fmt(item.error)
            best = min(Decimal(fmt(val)) for val in panel.loc[mode].error)
            cells.append(bold(ce) if Decimal(ce) == best else ce)
            if key == "ALP64_refit":
                cells.append("---")
            else:
                low = fmt(item.lower)
                if low.startswith("-"):
                    low = "$-$" + low[1:]
                cells.append(
                    fmt(item.gain) + r" \,[" + low + ", " + fmt(item.upper) + "]"
                )
        lines.append(row(cells))
    return "\n".join(lines) + "\n" + r"\midrule" + "\n"


def pines():
    stats = read("field_methods")
    m = stats[(stats["case"] == "pines") & (stats.source == "training_mean")]
    allrows = m[m.scope == "all"].set_index("method")
    hold = m[m.scope == "fixed"].set_index("method")
    names = {
        "KM": r"$K$-means~\citep{lloyd}",
        "EKSS64q": r"EKSS~\citep{ekss}",
        "ALP": r"ALPCAHUS~\citep{alp}",
        "ALP_scale": "ALPCAHUS with CDSL scaling",
        "CDSL_span": "CDSL labels with LR-ALPCAH",
        "CDSL": r"\textbf{CDSL (ours)}",
    }

    def get(suffix):
        return pd.concat(
            [
                x.loc[list(names), v + suffix]
                for x, v in (
                    (allrows, "error"),
                    (hold, "error"),
                    (allrows, "miou"),
                    (allrows, "ari"),
                )
            ],
            axis=1,
        )

    tx = (
        head(
            "pines",
            r"Assignment of new samples. Held-out CE uses the label permutation fitted on training data. (a) The same 400 quasars are held out over 50 training draws. Gains are paired CE reductions from 64-start ALPCAHUS with an LR-ALPCAH refit, in percentage points with 95\% bootstrap intervals. (b) Indian Pines means (standard deviations) over ten splits. Full CE, mIoU and ARI use all foreground pixels, with labels matched on this set for the first two metrics. CE and mIoU are percentages. Bold marks the best value of each metric.",
            5,
            fs="footnotesize",
        )
        + quasar_rows()
        + r"""(b) Indian Pines & Full CE & Held-out CE & mIoU & ARI \\
\midrule
"""
        + body(
            names,
            get(""),
            [2, 2, 2, 3],
            [-1, -1, 1, 1],
            ("CDSL_span", "CDSL"),
            errors=get("_sd"),
        )
        + footer()
    )
    write("pines_table", tx)


def field_controls():
    t = read("field_methods")
    tab = t[t.scope == "all"].pivot(index="method", columns="source", values="error")
    tag = ["supplied", "centered", "training_mean"]
    names = {
        "ALP_raw": r"ALPCAHUS~\citep{alp}, original input",
        "ALP_unit": "ALPCAHUS on unit directions",
        "ALP_B0": r"ALPCAHUS on $B_0$",
        "ALP_B1": r"ALPCAHUS on $B_1$",
        "uniform_no_transform": r"CDSL with $\widehat D=J=I_p$",
        "uniform": r"CDSL with $\widehat D=I_p$",
        "no_transform": r"CDSL with $J=I_p$",
        "pooled": r"CDSL with \eqref{eq:both} for all bands",
        "CDSL": bold("CDSL (ours)"),
    }
    sub = tab.reindex(index=list(names), columns=tag)
    extra = read("matched_preprocessing")
    extra = extra[extra["case"] != "grid"].pivot(
        index="method", columns="source", values="error"
    )
    for key in ("ALP_raw", "ALP_unit", "ALP_B0", "ALP_B1"):
        sub.loc[key, tag[:2]] = extra.loc[key + "_50", tag[:2]]
        sub.loc[key, tag[2]] = extra.loc[key + "_16", tag[2]]
    # Use the matched geometry runs, on the same platform and same inputs
    # as every ALPCAHUS control in this panel.
    geom = read("feature_geometry").pivot(index="method", columns="source", values="ce")
    for method in geom.index:
        name = "CDSL" if method == "CDSL_check" else method
        sub.loc[name, tag] = geom.loc[method, tag].to_numpy()
    for key in tag:
        assert np.isclose(sub.loc["CDSL", key], extra.loc["CDSL", key], atol=1.0e-9)
    assert sub.notna().all().all()
    tx = (
        head(
            "field",
            r"Matched comparisons on measured spectra. Mean CE (\%) for 50 quasar draws and ten Indian Pines splits. All training observations enter each graph. ALPCAHUS uses 64 and 32 starts, respectively. ALPCAHUS on $B_1$ uses the same transformed inputs as CDSL. Bold numbers mark column minima.",
            4,
            fs="footnotesize",
        )
        + r"""& \multicolumn{2}{c}{Quasar spectra} & Indian Pines\\
\cmidrule(lr){2-3}\cmidrule(lr){4-4}
Method & Supplied & Centered & Full CE\\
\midrule
"""
        + body(names, sub, [2] * 3, [-1] * 3, ("uniform_no_transform", "CDSL"))
        + footer()
    )
    write("field_table", tx)


def best_cells(item, keys, digits):
    cells = [fmt(item[k], digits) for k in keys]
    minval = min(map(Decimal, cells))
    return [bold(entry) if Decimal(entry) == minval else entry for entry in cells]


def compression():
    vals = read("recovery_methods")
    tab = vals[(vals.loss == "full") & (vals.m > 0)].pivot(
        index="method", columns=["source", "sensor", "m"], values="mse"
    )
    names = {
        "CDSL": bold("CDSL (ours)"),
        "ALP_scaled_unit_24": r"ALPCAHUS~\citep{alp}, scaled then normalized",
        "HePPCAT6": r"HePPCAT~\citep{heppcat}, rank six",
        "ALP_raw_24": r"ALPCAHUS~\citep{alp}, unscaled",
        "ALP_scaled_24": r"ALPCAHUS, shared scales",
        "ALP_B0_24": r"ALPCAHUS, $B_0$ (cutoff 24)",
        "ALP_B1_24": r"ALPCAHUS, $B_1$ (cutoff 24)",
        "ALP_B1_6": r"ALPCAHUS, $B_1$ (cutoff 6)",
        "single_class": "Pooled classes",
        "one_power": "Pooled powers",
        "hard": "Hard assignment",
    }
    tx = head(
        "recovery",
        r"Recovery MSE per coordinate over 20 unequal-power cells ($p=100$, $N_1=6$). Bold marks the minimum per column in each panel. The last two rows show the paired reduction $\Delta$ from scaled, normalized ALPCAHUS to CDSL, its standard error (SE) and simultaneous 95\% interval, all in units of $10^{-3}$.",
        7,
        fs="footnotesize",
    )
    for sensor, heading in (
        ("dense", "(a) Dense projections"),
        ("bands", "(b) Coordinate sampling"),
    ):
        cols = [
            (src, sensor, m) for src in ("isotropic", "diagonal") for m in (16, 32, 64)
        ]
        tx += (
            heading
            + r""" & \multicolumn{3}{c}{Isotropic noise} & \multicolumn{3}{c}{Anisotropic noise}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Model & $m=16$ & $m=32$ & $m=64$ & $m=16$ & $m=32$ & $m=64$\\
\midrule
"""
        )
        tx += body(
            names,
            tab.loc[list(names), cols],
            [4] * 6,
            [-1] * 6,
            ("ALP_raw_24", "single_class"),
        )
        effects = read("simultaneous_recovery")
        effects = effects[effects.method == "ALP_scaled_unit_24"].set_index(
            ["source", "sensor", "m"]
        )
        d = effects.loc[cols] * 1000
        tx += (
            "\n"
            + r"\midrule"
            + "\n"
            + row(
                [r"$\Delta$ (SE)"]
                + [fmt(e.effect) + r"\,(" + fmt(e.se) + ")" for e in d.itertuples()]
            )
        )
        tx += "\n" + row(
            [r"95\% interval"]
            + ["[" + fmt(e.lo72) + "," + fmt(e.hi72) + "]" for e in d.itertuples()]
        )
        if sensor == "dense":
            tx += "\n" + r"\midrule" + "\n"
    write("recovery_table", tx + footer())


def transition():
    values = read("noise_transition")
    tx = head(
        "transition",
        r"Selection, clustering and recovery as the power ratio increases. Split and Exact give the percentages of 500 fits selecting a subset and selecting exactly the 12 quieter samples, respectively. A dash denotes equal powers. Raw and Unit denote ALPCAHUS on original and scaled unit inputs. All denotes the full CDSL graph. Unit uses all labels for CE and the reference labels in the CDSL decoder for MSE. MSE averages six sensing settings. Bold marks row minima for each loss, including displayed ties.",
        10,
        fs="footnotesize",
        spacing=1.1,
    )
    for source, label in (
        ("isotropic", "(a) Isotropic noise"),
        ("diagonal", "(b) Anisotropic noise"),
    ):
        tx += (
            r"\multicolumn{3}{l}{"
            + label
            + r"""} & \multicolumn{4}{c}{CE (\%)} & \multicolumn{3}{c}{MSE}\\
\cmidrule(lr){4-7}\cmidrule(lr){8-10}
$\nu_2/\nu_1$ & Split & Exact & Raw & Unit & All & \textbf{CDSL} & Unit & All & \textbf{CDSL}\\
\midrule
"""
        )
        v = values[values.source == source].sort_values("ratio")
        assert len(v) == 7 and v.n.eq(500).all()
        for _, item in v.iterrows():
            cells = [
                f"{item.ratio:g}",
                fmt(item.split, 1),
                fmt(item.exact, 1) if item.ratio > 1 else "--",
            ]
            cells += best_cells(item, ["ALP_raw", "ALP_scaledunit", "all", "CDSL"], 2)
            cells += best_cells(item, ["mse_ALP_scaledunit", "mse_all", "mse_CDSL"], 4)
            tx += row(cells) + "\n"
        if source == "isotropic":
            tx += r"\midrule" + "\n"
    write("transition_table", tx.rstrip() + footer())


def render(folder, only=None):
    """Read one set of CSVs. Return exactly the six table environments."""
    global tab
    tab = Path(folder)
    blocks.clear()
    for fn in (simulation, controls, pines, field_controls, compression, transition):
        if not only or fn.__name__ in only:
            fn()
    return blocks.copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=ROOT / "tables")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_tables.txt")
    p.add_argument(
        "--manuscript",
        type=Path,
        help="Compare every table with the single manuscript source",
    )
    a = p.parse_args()
    if not __debug__:
        raise ValueError("Keep assertions enabled")
    runs = render(a.tables)
    assert len(runs) == 6
    if a.manuscript:
        paper = a.manuscript.read_text(encoding="utf8")
        assert paper.count(r"\begin{table}") == len(runs)
        for name, src in runs.items():
            assert paper.count(src.strip()) == 1, name
        print("All six tables agree with the manuscript.")
    if a.output.suffix.lower() != ".txt":
        raise ValueError("Use a text file for table fragments")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text("\n".join(runs.values()), encoding="utf8", newline="\n")
    print("Generated", len(runs), "tables at", a.output)


if __name__ == "__main__":
    main()
