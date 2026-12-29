# Experimental protocol

The comparison follows the synthetic and measured tasks in [ALPCAHUS](https://doi.org/10.1109/TSP.2026.3729726). The upstream [source tree](https://github.com/javiersc1/ALPCAHUS/tree/a52bb8db2d091a0de7b7d0b2884858ecee86efa3) is fixed at commit `a52bb8d`. The [download manifest](../experiments/fetch.py) records the SHA-256 digests. Each comparison uses the same samples within a trial. Labels enter only the reported scores, the explicitly labeled oracle and the reproduction of the class-centered Indian Pines input.

## Synthetic observations

There are two classes of rank three. Each class has a random orthonormal basis from a Gaussian matrix. Each coefficient is drawn independently and uniformly between −10 and 10. The lower variance is 0.1. With $N_1$ lower-power and $N_2$ second-group observations **per class**, the number of rows is $2(N_1+N_2)$. The two groups have the same power when the ratio is one.

| Experiment | Dimension | First group | Second group | Variance ratios | Trials per cell |
|---|---:|---|---|---|---:|
| [Main grid](../experiments/landscape.py) | 100 | 6 | 6, 80, 153, 226, 300 | 1, 75.75, 150.5, 225.25, 300 | 100 |
| [Reference count](../experiments/matched.py) | 100 | 5, 10, 20, 40, 80, 160 | 500 | Same five ratios | 100 |
| [Ranking check](../experiments/initialization.py) | 50 | 6 | 228 | 10 equally spaced values from 1 to 300 | 100 |

For a zero-based row `i`, column `j` and repeat `t`, the main seed is `29100000 + 100*(5*i+j) + t`. The count experiment uses `29600000 + 100*(6*i+j) + t`. The ranking check uses `29830000 + 100*i + t`. The main study draws independent errors and shuffles the combined rows. It uses the dimension and repeat count in the paper, and the unrounded grid from the [ensemble notebook](https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/ekss/trials.ipynb).

For each main draw we retain a second input with the **same** bases, coefficients, standard Gaussian draws, ordering and seed. Multiply the standard deviation in coordinate $j$ by $\sqrt{d_j}$. Use a randomly permuted geometric progression of 100 entries from 0.25 to 4, rescaled to mean one. This preserves total noise power in expectation and gives a 16-fold ratio of feature variances. The ground-truth profile is used only to score estimates and theoretical contrasts.

### Checking the code and paper settings separately

Two distinct 50-dimensional comparisons use the 128-start ALPCAHUS setting with cutoff 24 and 20 inner iterations. In [the regenerated grid](../results/released.csv), the unequal-power mean of 18.82% averages 20 cells with 50 fits each. The second group size varies across the five main counts. In [the ranking test](../results/initialization.csv), the 16.79% mean averages nine unequal-power cells with a fixed second group size of 228 and 100 new trials per cell. The first comparison uses the Julia generation order and fitting seeds 31200001 through 31201250 including equal powers. The second uses shuffled inputs and seeds 29830000 through 29830999 including equal powers.

The synthetic notebooks display dimension 50. Their archived arrays contain 50 repeats per grid cell and 25 per reference-count cell. The article describes dimension 100 and 100 trials. The two main experiments follow the article. A [separate replay](../experiments/released.py) follows the notebook dimension and the repeat counts present in its result tensors.

The [Julia generator](../experiments/author_design.jl) uses the four public Xoshiro streams for the class bases and observations. It restarts the sample generator for coefficients and each noise group as in the upstream helper. This can couple the random draws within a group of spectra. The main simulation draws the samples independently. The replay keeps the notebook concatenation order. It gives both methods the same matrix and fixes the fitting seed for each pair.

The public Julia comparison source no longer accepts the older variance-method keyword. Its samplewise variance update is the released implementation used here. Random states for the historical clustering fits and byte hashes of their simulated matrices were unavailable. Our [historical audit](../tools/upstream_audit.py) compares the stored PCA oracle errors and their regenerated values. On the first grid the regenerated oracle error counts agree in 808 of 1,250 cases. The stored ensemble CE averaged over unequal powers is 18.91%. The paired notebook replay averages 18.82% for ALPCAHUS and 16.09% for CDSL. A paired difference always uses the two regenerated fits on a verified common input. The historical means are retained as a reference to the published figures.

## Methods

The unmodified Julia files `cluster.jl` and `alpcahus.jl` implement KSS, EKSS and ALPCAHUS. Each Julia fit checks the byte representation of the matrix sent from Python. Matrices written as row-major 64-bit arrays in Python are read as column-major sample matrices in Julia. Counts in the table below are per fit, with final reassignment as implemented upstream.

| Identifier | Procedure |
|---|---|
| `ALP20` | Main ALPCAHUS ensemble. 128 starts, three assignments per start, 24 retained affinities, 20 inner LR-ALPCAH steps. |
| `EKSS24` | Same ensemble size, iteration count and affinity cutoff, with PCA updates. |
| `ALP_alt` | 128 starts with 24 affinities and five inner steps, following the paper's recommendation. |
| `ALP` in the main grid | 128 starts, 64 affinities and ten inner steps, the released Julia defaults. |
| `KSS`, `ALP1` | Thresholded inner-product initialization, 24 neighbors and 100 assignment steps on the synthetic grid. The single ALPCAHUS run uses ten inner LR-ALPCAH steps. |
| `TSC_raw`, `TSC` | Threshold raw inner products as in the benchmark, or use unit-length rows and a row-normalized spectral embedding. Up to 24 neighbors. |
| `ADSSC` | Sequential A-DSSC with unit-length rows, penalties 50 and 0.1, zero L1 penalty. |
| `oracle`, `oracle_scale` | Use the original coordinates or the estimated CDSL scales. Fit PCA to the known lower-power rows of each true class. Use the fitted bases for all assignments. The oracle has privileged information. |
| `CDSL` | One graph fit, 20 K-means starts in the embedding, one basis update if a split occurs. |

The ensemble code caps its retained affinity count at the size of the input. ALPCAHUS refits LR-ALPCAH for 100 inner steps after combining the base partitions. All methods use the same $K$ and, where required, $r$. No time scores are used for ranking.

At $N_1=N_2=6$ the 24 observations fit inside the original affinity cutoff. A sensitivity check on the same 1,000 raw inputs retains 6, 12 or 24 entries per row and column, with the same 128 starts, 20 inner iterations and final refit. The smaller settings correspond to twice the subspace dimension and half the sample count. The rerun with 24 entries checks that the original partition is recovered up to label permutation. Results are retained for every setting in the [cells](../tables/cutoff_cells.csv) and [summaries](../tables/cutoff_paired.csv).

### Controls

* `_scale` applies exactly the feature metric estimated for CDSL to the input of another method. `ALP_reference` feeds the scaled reference rows to the default ALPCAHUS ensemble and uses its labels with the same remaining-row update as CDSL. It isolates the choice of partitioner after reference selection.
* `all_graph` and `random` use the entire sample or a uniformly sampled set of the original reference count. `raw_energy` changes the ranking to observed energy. `ordinary_score` uses the squared residual norm divided by its residual dimension. On the initialization design, `python tools/check_results.py --only grid` separately counts (i) draws with all lower-power scores below all higher-power scores and (ii) exact sets obtained by estimating the split. The size of the quieter set is used only for this post-fit diagnostic.
* `uniform` removes feature scaling. `raw_power`, `residual` and `corrected` keep the selected set fixed and form scales from the total observed powers, residual powers before the Hadamard solve and corrected residual powers. All three use the same profile normalization.
* `no_transform` sets the attenuation matrix to the identity. `no_update` holds the initial bases fixed. `unit_weight` retains the estimated class probabilities and sets the multiplier on second-group contributions to one.
* `gap125`, `gap175` and `gap200` rerun the split at cutoffs 1.25, 1.75 and 2.00. The paired graph audit reconstructs each previously fitted graph from its stored metric, then measures cross-class edge weight and alignment. For eigenvalue gaps below $10^{-8}$ the reported lower bound is zero. Each audit also compares the observed within-cluster residual of the normalized embedding plus its perturbation bound with the minimum mismatch cost of an incorrect partition. All fits meeting the strict condition are checked against the stored labels.

### Matching the representation at the graph input

The [paired control](../experiments/preprocess.py) repeats the 4,000 simulations with two different powers and all 110 measured draws without class-dependent centering. The Julia input is identified by a digest. For all 4,110 cases the CDSL graph and the ALPCAHUS fit on the same transformed references share that digest. A single training observation is one column in the article and one row in Python.

| Method stem in [preprocess.csv](../results/preprocess.csv) | Input |
|---|---|
| `ALP_raw` | Original observations after any common centering |
| `ALP_unit` | Unit-length input rows |
| `ALP_scaled`, `ALP_scaled_unit` | CDSL feature scales on all rows, with normalization in the second control |
| `ALP_total` | Scales from total feature energies with the same profile normalization |
| `ALP_ref` | Just the scaled reference rows |
| `ALP_B0` | Unit-length versions of those rows |
| `ALP_B1` | The attenuated reference directions, including the global normalization used in the graph |

The number at the end of a name is the affinity cutoff. Simulations retain 128 starts and 20 inner steps. Each reference-only simulation uses the same CDSL basis update and assignment for the rows outside the graph. The last three transformations run with both 24 and 6 affinities. Every fit uses the same seed for that trial. On measured spectra all training rows are references. Only the training rows enter any fit of the metric, normalization or graph. The corresponding fitted transform is applied to the held-out pixels.

The [projector diagnostics](../experiments/score_checks.py) use four, eight and sixteen blocks, reduce the rank cap by half and remove projection. These controls also distinguish a change in row ordering from a change in reference membership. [Recovery](compression.md) uses the same fitted partitions and independent new readings, with a conditional mean shared by all class-based methods.

## Measured spectra

The [selection checks](selection.md) give the design for the separate check of the reference scores against measured quality in Section 5.3, and the intermediate variance ratios in Table 6.

### Quasars

We crop the broad-absorption group to Julia columns 51 through 231 in wavelength order. The lower-redshift group already has 181 coordinates. Draw 400 observations per group from two fixed pools of 2,500 using seeds `1842200` through `1842249`. The pools use NumPy's default generator at seed 1842000 in redshift order. The seed for each draw sets the selections from both pools and the permutation of the 800 rows. These are new paired draws at the sample counts in the paper. Both centering conventions and every method share the same row IDs in each draw.

* `supplied` keeps the offsets in the released arrays. In `centered`, subtract each spectrum's own mean after cropping. A threshold on the absolute row mean alone distinguishes the two groups in the released cutouts.
* The paper reports 16 ensemble members. The [scoring code](https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/astronomy_spectra/main1.ipynb) uses 64 for scoring. The paired comparisons include both with 50 affinities, three assignment steps and ten inner iterations. The rank is three.
* TSC uses 20 neighbors. The raw-input A-DSSC penalties are 1,000 and 0.1. In the unit-length variants, the synthetic graph implementations use 20 neighbors for TSC and penalties 50 and 0.1 for A-DSSC. Additional unit-length controls retain the original spectral rounding or penalty.
* For the separate projector diagnostic, 200 rows per group are held outside the sampling pools. LR-ALPCAH is fitted to these groups only after clustering. The partition and template projectors are matched using the CE permutation. `span_error` is the mean relative Frobenius distance to these independent templates. It uses a different reference from the upstream in-pool refit.
* An independent [replay](../experiments/replay.jl) uses the original `MersenneTwister(4321)` pools in their released order. `spectrum400` combines the paper's sample size and ensemble count with the benchmark's five inner steps. `spectrum200` uses the scoring cell's sample size, 64 starts and ten inner steps. The original random draw states were unavailable. The new paired indices are stored explicitly.

The same 400 reserved spectra also support an out-of-sample prediction comparison in Table 3(a). The label permutation is fixed on each predictor’s training assignments. The two LR-ALPCAH rows use the same rank-three training refit as the projector diagnostic. [Panel construction, transfer rules and bootstrap](transfer.md)

### Indian Pines

The image has 200 retained spectral bands. The color key in Fig. 5 follows the 16 ground-truth IDs in [Table 3 of the Indian Pines class inventory](https://doi.org/10.3390/s20061734). Only the mask identifying 10,249 foreground pixels is needed for the main input. No spatial coordinates are used. For seeds `1842100` through `1842109`, permute the foreground pixels without stratification and fit on the first 2,500. Every split represents all 16 classes. The smallest training count ranges from three to six. Fix $K=16$ and $r=5$.

* `training_mean` subtracts the mean of the 2,500 training spectra throughout. `class_mean` reconstructs the authors' released input by centering each ground-truth class and verifying its byte hash. The latter is a separate preprocessing control.
* Both ensembles have 32 members with three assignment steps. ALPCAHUS retains 16 affinities and uses five inner steps. EKSS in the [released notebook](https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/indian_pines/main.ipynb) retains its default 64 affinities (`EKSS64q`). The archive also contains a 16-affinity control (`EKSS`).
* For full-scene assignment, the ALPCAHUS training partition receives a ten-step LR-ALPCAH refit. EKSS uses PCA. `CDSL_span` feeds CDSL's training labels to the identical ten-step LR-ALPCAH refit. The main CDSL transfer uses the graph extension.
* The `scene` replay holds the original `Xoshiro(123)` training split fixed and varies the algorithm seed from 123 through 132. These are repeated fits to one split. The primary ten-split experiment samples ten distinct training sets.

### Cross-platform checks on Indian Pines

[Table 3(b) inputs and scores](../results/spectra.csv) use the Linux study. The four ALPCAHUS variants and the main CDSL result in [the matched preprocessing study](../results/preprocess.csv) use Windows. All five CDSL graph variants in Table 4 were evaluated again on Windows from [the same observations](../results/geometry.csv). The [earlier Linux controls](../results/field_checks.csv) remain available. The residual-scale variant gives 59.56% on Windows and 59.58% on Linux. The ten splits, seeds and hyperparameters are fixed. The two platforms use the same CDSL implementation in Python and the same ALPCAHUS implementation in Julia. In every case the full-scene score assigns all 10,249 foreground pixels after training-mean subtraction.

The original-input ALPCAHUS error counts differ on two of ten splits. At seed 1842102, Linux and Windows have 6,836 and 6,816 errors. At seed 1842106 the counts are 6,383 and 6,812. The resulting means are 64.82% and 65.22%. Both CDSL means round to 61.11%. The 3.72 percentage point gain in Table 3 is the mean of the ten unrounded differences on Linux. These records identify the two changed fits. They cannot isolate one numerical operation as the cause.

## Scoring

Clustering error (CE) is 100 times the fraction of labels mismatched after optimal one-to-one assignment. For the held-out Indian Pines rows, estimate that mapping on the training rows and apply it unchanged. For binary data, both label permutations give the same total CE when exactly half the rows are mismatched. The raw files retain the direct orientation in that tie. The [errors by group](../tables/group_errors.csv) average the two tied permutations, so renaming the labels cannot change a group mean. Full-scene mIoU averages the intersection-over-union scores of the 16 matched classes. The adjusted Rand index (ARI) is permutation invariant.

The [public notebook](https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/indian_pines/main.ipynb) calls [the IoU helper](https://github.com/javiersc1/ALPCAHUS/blob/a52bb8db2d091a0de7b7d0b2884858ecee86efa3/helperFunctions.jl#L158-L175) with a full image. That loop averages IDs 0 through 15, whereas the 16 foreground IDs run from 1 through 16. The archived [paired rescores](../tables/pines_iou_conventions.csv) and [means](../tables/pines_iou_means.csv) reuse the same predicted labels and CE permutation for both conventions. With identical background masks, the difference in percentage points is $(100-\mathrm{IoU}_{16})/16$ when the last class IoU is in percent. The result is specific to that public code. Historical labels would be needed to convert a number from a published table. All paper tables and maps here use foreground classes 1 through 16.

Positive `delta` in a CE comparison table means the competing method's CE exceeds CDSL's CE. The simulations use equal weight per cell. The Monte Carlo standard error of a finite-grid mean is the square root of the sum of within-cell paired variances divided by their repeat counts, divided by the number of cells. The simulation intervals use 1.96 standard errors. For measured data the paired Student intervals use one difference per draw, conditional on the scene or object pools. The folds and budgets for a single trial are never treated as independent samples.
