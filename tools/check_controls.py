"""Verify category counts, labels, signal/sensor seeds and paired recovery rows."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import compression as cr
import initialization as init
import landscape as g
import spectra as sp
from controls import read

BASE = ["case", "source", "seed"]
SIM = ["source", "seed"]


def row_key(k, source):
    cell, t = divmod(int(k) - g.SEED, 100)
    i, j = divmod(cell, 5)
    seed, mats, y, quiet, shape, bases = g.design(i, j, t)
    assert seed == k
    p = g.PROFILES.index(source)
    return i, j, mats[p], y, quiet, shape if p else np.ones(g.D), bases


def verify(a):
    data = read(a.results, "score_checks")
    blocks = read(a.results, "projectors")
    assert len(data) == 6110 and not data.duplicated(BASE).any()
    assert (
        len(blocks) == 8 * len(data) and not blocks.duplicated(BASE + ["block"]).any()
    )
    group = blocks.groupby(BASE)
    assert (group.size() == 8).all()
    checks = data.set_index(BASE).sort_index()
    assert group.rows.sum().equals(checks.n)
    assert blocks.h.between(0, 0.5, inclusive="left").all()
    assert (blocks.condition >= 1 - 1.0e-10).all()
    assert data.dual_error.between(0, 0.0001).all()
    assert blocks.q.between(0, 80).all()
    assert (blocks.residual.dropna() >= 0).all()
    assert (
        (blocks.residual <= blocks.original + 1.0e-6)
        .where(blocks.residual.notna(), True)
        .all()
    )
    sim = data[data["case"].isin(["grid", "init"])]
    assert (sim.none_exact == sim.raw_exact).all()
    assert (sim.exact <= sim.rank_exact).all()
    assert (sim.raw_exact <= sim.raw_rank_exact).all()
    assert (sim.plain_exact <= sim.plain_rank_exact).all()
    fields = data[data["case"].isin(["pines", "qso"])]
    assert fields.exact.isna().all() and len(fields) == 110
    assert (fields.nref == fields.n).all()
    panel = read(a.results, "preprocess")
    assert not panel.duplicated(BASE + ["method"]).any()
    assert len(panel) == 48550
    pairs = panel.groupby(BASE)
    assert (pairs.input_sha.nunique() == 1).all()
    assert (pairs.reference_ids.nunique() == 1).all()
    assert (panel.min_support >= 0).all()
    fam = panel[panel.method.str.startswith("ALP_B1_") | (panel.method == "CDSL")]
    assert (fam.groupby(BASE).fit_sha.nunique() == 1).all()
    assert (fam.groupby(BASE).nfit.nunique() == 1).all()
    same = data.merge(panel[panel.method == "CDSL"], on=BASE, validate="one_to_one")
    assert len(same) == 4110 and (same.labels_x == same.labels_y).all()
    assert (same.input_sha_x == same.input_sha_y).all()
    assert (same.nref == same.nfit).all()

    fits = read(a.results, "compression_fits")
    assert len(fits) == 4000 and not fits.duplicated(SIM).any()
    same = same[same["case"] == "grid"].merge(fits, on=SIM, validate="one_to_one")
    assert len(same) == 4000 and (same.labels_x == same.partition).all()
    assert (same.input_sha_x == same.input_sha).all()
    fit = fits.set_index(SIM)
    measures = read(a.results, "compression")
    assert len(measures) == 24000
    assert not measures.duplicated(SIM + ["sensor", "m"]).any()
    assert (measures.groupby(SIM).size() == 6).all()
    for name in ("input_sha", "test_sha", "clean_sha"):
        check = measures.groupby(SIM)[name]
        assert (check.nunique() == 1).all()
        assert check.first().equals(fit[name].sort_index())
    assert (measures.groupby("seed").clean_sha.nunique() == 1).all()
    assert (measures.groupby(["sensor", "seed", "m"]).sensor_sha.nunique() == 1).all()
    for name in ["CDSL", "HePPCAT6", "hard", "one_power", "single_class", *cr.ADAPTERS]:
        assert np.isfinite(measures[name]).all()
        assert measures[name].gt(0).all() and measures[name + "_unseen"].ge(0).all()
        # Full squared error is the sum of measured and orthogonal errors.
        assert (
            g.D * measures[name] + 1.0e-10
            >= (g.D - measures.m) * measures[name + "_unseen"]
        ).all()
    stored = measures.set_index(SIM + ["sensor", "m"])
    mismatches = {"training": 0, "test": 0, "sensor": 0}
    nreads = 0
    # All input labels are re-scored independently. Only the input byte
    # comparison depends on the particular BLAS on this machine.
    for h in data.itertuples(index=False):
        k = 2
        key = (h.case, h.source, h.seed)
        if h.case == "init":
            i, t = divmod(h.seed - init.START, 100)
            _, x, y, _ = init.design(i, t)
        elif h.case == "grid":
            i, j, x, y, _, d, bases = row_key(h.seed, h.source)
            if i > 0:
                head = (h.source, h.seed)
                item = fit.loc[head]
                clean, noisy = cr.fresh(h.seed, bases, d, g.RATIOS[i], int(g.COUNTS[j]))
                assert clean.shape == x.shape and noisy.shape == x.shape
                assert not np.array_equal(x, noisy)
                mismatches["test"] += int(
                    g.digest(clean) != item.clean_sha
                    or g.digest(noisy) != item.test_sha
                )
                for kind, P in cr.sensors(h.seed):
                    row = stored.loc[(*head, kind, len(P))]
                    mismatches["sensor"] += int(g.digest(P) != row.sensor_sha)
                    assert np.linalg.norm(P @ P.T - np.eye(len(P))) < 1.0e-10
        else:
            x, y, _, k, _, _ = sp.arrays(a.cache / "public", h.case, h.seed, h.source)
        mismatches["training"] += int(g.digest(x) != h.input_sha)
        z = sp.decode(h.labels)
        assert abs(sp.match(y, z, k)[0]["error"] - h.error) < 1.0e-10
        if key in pairs.groups:
            part = pairs.get_group(key)
            assert len(part) == (12 if h.case == "grid" else 5)
            ref = part.reference_ids.iloc[0]
            idx = (
                np.arange(h.nref)
                if ref == "training"
                else np.array(list(map(int, ref.split())))
            )
            assert len(idx) == h.nref == len(np.unique(idx))
            assert np.all((idx >= 0) & (idx < len(y)))
            for v in part.itertuples(index=False):
                z = sp.decode(v.labels)
                assert v.min_support == np.bincount(z[idx], minlength=k).min()
                score = sp.match(y, z, k)[0]
                assert v.n == len(y) and v.wrong == score["wrong"]
                assert abs(score["error"] - v.error) < 1.0e-10
                nreads += 1
    print(
        "Paired partitions checked:",
        nreads,
        ". Projectors:",
        len(blocks),
        ". Recovery rows:",
        len(measures),
    )
    print("Byte-level differences for input regeneration:", mismatches)
    if a.strict_inputs:
        assert not any(mismatches.values())
