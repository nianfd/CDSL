"""Check completeness and cross-stage identities for a smoke run."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def check(root):
    size = {
        "landscape": 132,
        "landscape_cases": 6,
        "allocation": 6,
        "ablation": 6,
        "contrasts": 6,
        "theory": 5,
        "matched": 24,
        "quantity": 6,
        "threshold": 6,
        "spectra": 76,
        "partitions": 40,
        "field_checks": 80,
        "field_labels": 40,
        "preprocess": 63,
        "compression": 24,
        "compression_fits": 4,
        "score_checks": 19,
        "projectors": 152,
    }
    t = {}
    for key, n in size.items():
        t[key] = pd.read_csv(root / (key + "_demo.csv"))
        assert len(t[key]) == n, (key, len(t[key]))
    names = ["seed", "profile", "input_sha"]
    truth = t["landscape_cases"]
    assert not truth.duplicated(names[:2]).any()
    for k in ("allocation", "ablation", "contrasts", "threshold", "matched"):
        f = t[k].merge(truth, on=names, validate="many_to_one")
        assert len(f) == len(t[k])
    o = t["landscape"].loc[t["landscape"].method == "CDSL"]
    comp = o.merge(t["ablation"], on=names[:2], validate="one_to_one")
    np.testing.assert_array_equal(comp.CDSL, comp.wrong)
    assert (truth.dual_err < 1e-4).all()
    left = t["partitions"].loc[t["partitions"].method == "CDSL"]
    right = t["field_labels"].loc[t["field_labels"].method == "CDSL_check"]
    pair = left.merge(
        right, on=["case", "source", "seed", "input_sha"], validate="one_to_one"
    )
    assert len(pair) == 4 and (pair.labels_x == pair.labels_y).all()
    for k in ("spectra", "field_checks"):
        assert t[k].error.between(0, 100).all()
    assert (t["score_checks"].dual_error < 1.0e-4).all()
    fits = t["compression_fits"]
    models = t["preprocess"].query("case=='grid' and method=='CDSL'")
    comparison = fits.merge(
        models, on=["input_sha", "seed", "source"], validate="one_to_one"
    )
    assert (
        len(comparison) == len(fits)
        and (comparison.partition == comparison.labels).all()
    )
    pred = t["compression"].merge(
        fits,
        on=["input_sha", "source", "seed", "test_sha", "clean_sha"],
        validate="many_to_one",
    )
    assert len(pred) == 24 and pred.CDSL.gt(0).all()
    print("Smoke check passed for", len(size), "files.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    check(p.parse_args().folder)
