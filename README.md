# CDSL

**Heteroscedastic subspace clustering via reference graphs with an application to compressive recovery**

[Quick start](#quick-start) · [Method](docs/method.md) · [Equations and tests](docs/equations.md) · [Results](docs/results.md) · [Reproduction](docs/reproduction.md) · [Figures](figures/README.md) · 

**Contrast-driven subspace learning (CDSL)** clusters noisy, unlabeled vectors and estimates a basis for each subspace. A sample can be useful for estimating a subspace even when it forms unreliable graph edges. CDSL builds a graph on reliable samples, uses all observations to estimate the subspaces and recovers new signals from linear measurements.

**What changes when only the partitioning step changes?** With identical graph inputs, basis updates and assignment rules, CDSL reduces mean clustering error relative to ALPCAHUS in **40 of 40 unequal-power settings**. Mean error falls by **1.86 to 6.58 percentage points** across the 40 settings. The reductions average **4.03 points** under isotropic noise and **3.46 points** under anisotropic noise.

[![CDSL pipeline from held-out residuals through reference clustering and subspace fitting to compressive recovery](figures/previews/framework.png)](figures/figs/framework.pdf)

*Fig. 2. Twelve of the 24 observations define this graph. All 24 receive labels. The fitted subspaces support recovery from a new sensor without refitting.* [Vector figure](figures/figs/framework.svg) · [Clustering example](examples/cluster.py) · [Recovery example](examples/recover.py)

## Quick start

Run this command from the repository root with Python 3.11. It uses only the standard library and the included trial records.

```bash
python reproduce.py summary
```

This checks six trial files against the included checksums and reconstructs the main comparisons below. Use `python reproduce.py summary --details` to print all 40 paired differences and 12 recovery comparisons. [How the records are paired](docs/reproduction.md#check-the-headline-results)

### Fit and predict

Use a fresh Python 3.11 environment. Both examples run on CPU.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python reproduce.py demo
python reproduce.py recover
```

The clustering example selects 12 of 24 observations in both noise profiles and returns two bases of shape `(100, 3)`. The second fits once on 172 noisy samples and uses six measurement operators. These examples run offline. The following standalone snippet uses the same API with a smaller input.

```python
import numpy as np
from cdsl import fit

# A small unlabeled input with two rank-three subspaces and unequal noise powers.
rng = np.random.default_rng(7)
A = rng.normal(size=(2, 32, 3))
X = np.vstack([rng.normal(size=(32, 3)) @ basis.T for basis in A])
X += np.tile(np.repeat([0.1, 0.8], 16), 2)[:, None] * rng.normal(size=X.shape)
rng.shuffle(X, axis=0)

labels, classify, prior, info = fit(X, k=2, r=3, seed=7)
bases = [np.linalg.qr(f, mode="reduced")[0] for f in prior.F]
print(labels.shape, len(info["idx"]), [b.shape for b in bases])

# Use the same model with complete rows or a subset of coordinates.
X_new = rng.normal(size=(8, 3)) @ A[0].T + 0.2 * rng.normal(size=(8, 32))
P = np.eye(32)[::2]
new_labels = classify(X_new)
recovered = prior.decode(X_new @ P.T, P)
print(new_labels.shape, recovered.shape)
```

Supply the number of classes `k` and subspace dimension `r`. Labels are zero-based. Keep feature order and preprocessing consistent between training and prediction. For training data of shape `(n, p)`, use a full-row-rank sensor `P` of shape `(m, p)` with `1 <= m < p`. Each row of `X_new @ P.T` contains one measurement vector. [API and centering conventions](docs/method.md#api)

## Main results

### Subspace clustering

Mean clustering error (%) on paired trials. **Lower is better.** Gains are ALPCAHUS minus CDSL in percentage points, computed before rounding.

| Comparison | Noise profile | ALPCAHUS | CDSL | Gain (points) |
|:---|:---|---:|---:|---:|
| Complete methods · Table 1(a) | Isotropic | 20.52 | **16.51** | 4.01 |
| Complete methods · Table 1(a) | Anisotropic | 30.05 | **10.02** | 20.03 |
| Same graph inputs · Table 1(b) | Isotropic | 20.54 | **16.51** | 4.03 |
| Same graph inputs · Table 1(b) | Anisotropic | 13.48 | **10.02** | 3.46 |

Each profile covers 20 unequal-power settings with 100 trials per setting and six lower-noise samples per class. Table 1(a) compares the full pipelines. Table 1(b) gives both partitioners the same reference indices and transformed directions, then applies the same subspace update and assignment rule. The 40 comparisons refer to **mean errors per setting**. The two noise profiles share the same latent draws.

[All settings, including equal powers](docs/results.md#main-comparison) · [Preprocessing controls](docs/results.md#same-inputs-at-the-graph-step) · [Paired intervals](tables/matched_preprocessing.csv) · [Ablations](docs/results.md#contribution-of-each-stage)

| Measured data | Paired draws | ALPCAHUS | CDSL | Gain (points) |
|:---|---:|---:|---:|---:|
| Quasars, supplied arrays | 50 | 6.14 | **1.46** | 4.68 |
| Quasars, per-spectrum centering | 50 | 21.26 | **8.09** | 13.18 |
| Indian Pines, training mean | 10 | 64.82 | **61.11** | 3.72 |

The ALPCAHUS ensemble uses 128 starts on simulations, 64 on quasars and 32 on Indian Pines. Both quasar protocols use the same draws. CDSL retains all 800 samples in each quasar graph. Indian Pines scores use all 10,249 labeled foreground pixels. [Protocol](docs/protocol.md#measured-spectra) · [Additional metrics and controls](docs/results.md#measured-spectra)

### Assignment of new samples

The table uses only observations omitted from training. The first two columns of results compare the partitions under a common LR-ALPCAH refit. The last column uses the CDSL graph extension. Mean error is shown in percent.

| Test panel | ALPCAHUS + refit | CDSL + refit | CDSL |
|:---|---:|---:|---:|
| 400 quasars, supplied | 10.24 | 7.29 | **1.99** |
| 400 quasars, centered | 23.35 | 14.73 | **10.24** |
| 7,749 Indian Pines pixels per split | 65.07 | 61.78 | **61.57** |

With the same refit, switching to CDSL partitions reduces mean error by **8.63 points** on centered quasars and **3.29 points** on Indian Pines. The 50 quasar fits share one reserved panel. Estimates use unrounded differences. [Protocol and replay](docs/transfer.md) · [Intervals](tables/quasar_transfer.csv) · [Pixel scores](tables/pines_transfer.csv) · [Residual correction at fixed membership](tables/residual_pairs.csv)

### Compressive recovery

For a new signal, the decoder averages conditional means over fitted classes and noise levels. Across 12 simulated settings, keeping class covariances separate reduces full-signal mean squared error by **1.2% to 11.4%** relative to pooling them while retaining both noise powers.

[![Paired reductions in full-signal mean squared error for dense projections and coordinate sampling](figures/previews/recovery.png)](figures/figs/recovery.pdf)

*Fig. 6. Blue bars measure the benefit of retaining classes. Orange bars measure the benefit of retaining noise levels. Heights show absolute error differences.* [Table 5 data](tables/recovery_methods.csv) · [Sensors and controls](docs/compression.md) · [Partition transfer](docs/results.md#what-changes-when-the-partition-changes)

### How the graph separates the classes

The reference graph can connect samples from different classes and still separate them. Of the 3,086 reference partitions certified as exact, 3,012 contain cross-class edges. [Reproduce these counts](docs/method.md#cross-class-edges-in-the-fitted-graph)

 [The equation index](docs/equations.md) connects the fitted metric to the graph partition. With membership fixed, correcting residual variances reduces mean profile error from 0.273 to 0.206 and mean clustering error from 10.15% to 10.02% across 20 anisotropic settings with unequal noise powers. [Paired results](docs/transfer.md) · [Algebraic checks](tests/test_analysis.py)

## Reproduce the paper

On Linux, [rebuild the tables](docs/reproduction.md#2-recreate-the-tables-from-saved-runs) from the supplied records or [refit all models](docs/reproduction.md#4-repeat-all-fits). Each new run has its own result directory and checksums. The [platform notes](docs/reproduction.md#numerical-differences-across-platforms) describe the small differences observed in fresh fits. To match individual records from the original environments, see the [reference platform split](docs/reproduction.md#reference-platform-split) and [compare all 33 trial files](docs/reproduction.md#compare-every-trial-with-the-archive).

| Task | Command or guide |
|:---|:---|
| Test the implementation and verify 33 result files | `python reproduce.py test` and `python reproduce.py hashes` |
| Recompute paired error reductions and test-panel intervals | `python tools/paired_evidence.py` |
| Rebuild the six LaTeX tables from archived trials | `python reproduce.py tables` → `outputs/paper_tables.txt` |
| Summarize a fresh full run | `python reproduce.py summary --results outputs/full/results` |
| Compare regenerated tables and plot data with the release | `python tools/compare_outputs.py` after `tables` and `figdata` |
| Trace the same partitions through Tables 1 and 5 | `python tools/partition_transfer.py` |
| Verify measured labels and regenerate plotting data | [Fetch the pinned inputs](docs/reproduction.md#3-check-individual-labels-and-source-data), then run `python reproduce.py check` and `python reproduce.py figdata` |
| Rebuild or edit any of the six figures | [MATLAB scripts, FIG, SVG and PDF](figures/README.md) |
| Repeat the benchmark with the original Julia baselines | [Environment, smoke test and full run](docs/reproduction.md#4-repeat-all-fits) |

[Reference implementation](cdsl) · [Experiment drivers](experiments) · [Trial records](results) · [Held-out predictions and stability](analysis) · [Derived tables](tables) · [Tests](tests) · [Reproduction guide](docs/reproduction.md)


