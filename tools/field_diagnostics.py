"""From the saved partitions, attribute full-scene CE changes to foreground classes."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from summarize import read, save

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import spectra as sp
from fetch import DATA, verify


def score_conventions(mask, parts, results, dest):
    """Rescore the same labels with foreground IDs 1..16 and upstream IDs 0..15.

    The public helperFunctions.jl::IOU function loops over 0:(K-1).
    The notebook supplies a full image with background ID 0 and foreground
    IDs 1..K. We apply the same one-to-one assignment before either average.
    """
    inside = mask > 0
    y = mask[inside] - 1
    methods = ["KM", "ALP", "ALP_scale", "EKSS64q", "CDSL"]
    shuffled = parts[(parts["case"] == "pines") & parts.method.isin(methods)]
    fixed = read(results, "upstream").query("case == 'scene'").copy()
    fixed["source"] = "fixed_class_mean"
    ref = read(results, "source_indices").query("case == 'scene'")
    order = np.fromstring(ref.index_a.iloc[0], sep=" ", dtype=int) - 1
    assert np.array_equal(np.sort(order), np.arange(len(y)))
    scores = []
    for item in pd.concat([shuffled, fixed], ignore_index=True).itertuples():
        if item.source == "fixed_class_mean":
            perm = order
        else:
            perm = np.random.default_rng(item.seed).permutation(len(y))
        pred = sp.decode(item.labels)
        m, (i, j) = sp.match(y[perm], pred, 16)
        placed = np.zeros(len(y), int)
        placed[perm] = i[np.argsort(j)][pred] + 1
        full = np.zeros_like(mask)
        full[inside] = placed
        ious = np.array(
            [
                100.0
                * np.sum((mask == k) & (full == k))
                / np.sum((mask == k) | (full == k))
                for k in range(17)
            ]
        )
        assert ious[0] == 100.0
        assert np.isclose(ious[1:].mean(), m["miou"])
        delta = ious[:-1].mean() - ious[1:].mean()
        assert np.isclose(delta, (100.0 - ious[16]) / 16)
        scores.append(
            {
                "source": item.source,
                "seed": item.seed,
                "method": item.method,
                "ce": m["error"],
                "foreground": ious[1:].mean(),
                "notebook": ious[:-1].mean(),
                "class16": ious[-1],
                "delta": delta,
            }
        )
    frame = pd.DataFrame(scores).sort_values(["source", "seed", "method"])
    save(frame, dest, "pines_iou_conventions")
    summary = (
        frame.groupby(["source", "method"])[
            ["ce", "foreground", "notebook", "class16", "delta"]
        ]
        .mean()
        .reset_index()
    )
    save(summary, dest, "pines_iou_means")


def analyze(cache, results, dest):
    verify(cache, {"indian_pines/truth.mat": DATA["indian_pines/truth.mat"]})
    y = (
        loadmat(cache / "public/truth.mat")["indian_pines_gt"]
        .astype(int)
        .ravel(order="F")
    )
    mask = y.copy()
    y = y[y > 0] - 1
    counts = np.bincount(y, minlength=16)
    assert len(y) == 10249 and len(counts) == 16
    bykey = []
    parts = pd.concat(
        [read(results, fn) for fn in ("partitions", "field_labels")], ignore_index=True
    )
    score_conventions(mask, parts, results, dest)
    methods = ["KM", "ALP", "ALP_scale", "EKSS64q", "CDSL"]
    subset = parts[
        (parts["case"] == "pines")
        & (parts.source == "training_mean")
        & parts.method.isin(methods)
    ]
    assert len(subset) == 10 * len(methods)
    for entry in subset.itertuples():
        perm = np.random.default_rng(entry.seed).permutation(len(y))
        truth = y[perm]
        pred = sp.decode(entry.labels)
        m, (i, j) = sp.match(truth, pred, 16)
        aligned = i[np.argsort(j)][pred]
        hit = np.bincount(truth[aligned == truth], minlength=16)
        size = np.bincount(aligned, minlength=16)
        assert m["wrong"] == len(y) - int(hit.sum())
        iou = 100 * hit / (counts + size - hit)
        assert np.isclose(iou.mean(), m["miou"])
        for k in range(16):
            bykey.append(
                {
                    "seed": entry.seed,
                    "method": entry.method,
                    "category": k + 1,
                    "frequency": int(counts[k]),
                    "predicted": int(size[k]),
                    "correct": int(hit[k]),
                    "recall": 100 * hit[k] / counts[k],
                    "iou": iou[k],
                }
            )
    tab = pd.DataFrame(bykey)
    save(tab, dest, "pines_classes")
    stats = (
        tab.groupby(["category", "frequency", "method"])[
            ["correct", "predicted", "recall", "iou"]
        ]
        .mean()
        .reset_index()
    )
    save(stats, dest, "pines_class_means")
    chief = stats.pivot(
        index=["category", "frequency"], columns="method", values="correct"
    ).reset_index()
    chief["contribution_pp"] = 100 * (chief.CDSL - chief.ALP) / len(y)
    save(chief.sort_values("frequency", ascending=False), dest, "pines_difference")
    print("Full-scene CE advantage, percentage points:", chief.contribution_pp.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "cache")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--dest", type=Path, default=ROOT / "outputs" / "tables")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    analyze(a.cache, a.results, a.dest)


if __name__ == "__main__":
    main()
