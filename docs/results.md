# Reading the results

Each comparison uses paired inputs. **CE** is the percentage of mismatched labels after one-to-one matching. A positive difference is the reduction with CDSL, expressed in percentage points. **Lower** is better for CE. [Experimental design and exact method identifiers](protocol.md) · [Rerun commands](reproduction.md)

## Why reference observations help

![Theory and measured contrast](../figures/previews/contrast.png)

At variance ratio 75.75 the model predicts that projection onto the true subspaces retains 12.80% of the low-noise contrast, while a pair retains 1.64%. The empirical markers are 12.89% and 1.70%, respectively. The model uses random rank-three subspaces with independent uniform coefficients and isotropic Gaussian errors. Panel (b) compares estimated and equal weights for anisotropic noise. At each of the four ratios, dividing the mean of `estimated_bb` by the mean of `unscaled_bb` gives 2.43 to 3.29 times the contrast of unscaled high-noise pairs. Using the mean of `true_bb` as the denominator instead gives 87.3% to 92.6% of the contrast obtained with the true scales.

[Exact ratios](../results/theory.csv) · [Empirical contrasts](../results/contrasts.csv) · [Ranking bounds](../tables/contrast_bounds.csv) · [Graph weights, alignment and exact labels](../tables/graph_alignment.csv)

For the 4,000 two-power trials the reference graphs yield 3,952 exact partitions before the subspace update. The [error bound](../tables/reference_bound.csv) certifies 3,086 exact fits and at most one reference error in 488 more. In 3,978 fits the [score radius](../tables/selection_radius.csv) guarantees unchanged membership under arbitrary score perturbations of up to ten percent. Its evaluation uses class labels only after the graph has been fitted. See the [derivation and numerical rule](method.md) and [per-graph measurements](../results/edges.csv).

## Main comparison

![Mean error for ALPCAHUS and CDSL at all 80 design cells](../figures/previews/landscape.png)

| Design | Sample powers | ALPCAHUS | CDSL | Difference | 95% interval | Cells with lower CDSL CE |
|---|---|---:|---:|---:|---|---:|
| Isotropic noise | Equal powers | 0.13 | **0.09** | 0.042 | -0.149 to 0.233 | 2/5 |
| Isotropic noise | Unequal powers | 20.52 | **16.51** | 4.012 | 3.764 to 4.259 | 20/20 |
| Isotropic noise | All | 16.44 | **13.22** | 3.218 | 3.016 to 3.420 | 22/25 |
| Anisotropic noise | Equal powers | 0.21 | **0.11** | 0.097 | -0.159 to 0.353 | 2/5 |
| Anisotropic noise | Unequal powers | 30.05 | **10.02** | 20.032 | 19.751 to 20.313 | 20/20 |
| Anisotropic noise | All | 24.08 | **8.04** | 16.045 | 15.815 to 16.276 | 22/25 |
| Varying group 1 size | Equal powers | **0.01** | 0.04 | -0.031 | -0.037 to -0.026 | 0/6 |
| Varying group 1 size | Unequal powers | 16.58 | **16.45** | 0.129 | 0.082 to 0.175 | 17/24 |
| Varying group 1 size | All | 13.27 | **13.17** | 0.097 | 0.059 to 0.134 | 17/30 |

Each cell averages 100 draws. Each design mean weights its cells equally. The intervals quantify Monte Carlo error for the fixed design using within-cell paired differences. Cell counts use unrounded means. Figure labels are rounded to one decimal place.

The original article reports tuning on separate data. As a sensitivity check, take the smallest of the three 128-start ensemble means in **each** of the 20 unequal-power cells, then average these minima. This uses the evaluation labels retrospectively. With isotropic noise the resulting ALPCAHUS mean is 20.21% and CDSL is lower in 20 cells. On the anisotropic grid with shared scales the corresponding mean is 12.58% and CDSL is lower in 17 cells. To reproduce the check, group the main-cell file by ratio and count within each profile and take the minimum of `mean` over `ALP`, `ALP_alt` and `ALP20` (append `_scale` for shared scales).

[All methods](../tables/simulation_methods.csv) · [Main cells](../tables/cell_errors.csv) · [Main paired results](../tables/paired_errors.csv) · [Means by group size](../tables/size_comparisons.csv) · [Errors at each noise power](../tables/group_errors.csv) · [Count cells](../tables/quantity_cells.csv) · [Count paired results](../tables/quantity_paired.csv)

## Contribution of each stage

The two columns below use only unequal sample powers with six low-noise samples per class. The model order, source spectra, sample order and evaluation rule are held fixed within a pair.

| Change | Isotropic noise | Anisotropic noise |
|---|---:|---:|
| ALPCAHUS, 24 affinities and 20 inner steps | 20.52 | 30.05 |
| Same with CDSL scaling | 20.52 | 12.71 |
| ALPCAHUS, 64 affinities and 10 steps, scaled | 20.36 | 12.62 |
| ALPCAHUS on scaled references, cutoff 64 and CDSL update | 20.32 | 12.96 |
| All rows in the graph | 41.02 | 35.17 |
| Random set of equal size | 39.51 | 33.83 |
| Select by row energy | 16.51 | 10.02 |
| Select by ordinary residual score | 16.51 | 10.02 |
| Use equal feature weights | 16.51 | 18.44 |
| Use total feature energies | 16.51 | 9.95 |
| Use uncorrected residual variances | 16.51 | 10.15 |
| Remove common-direction attenuation | 17.27 | 10.85 |
| Skip the basis update | 16.80 | 10.23 |
| Equal group multipliers | 18.47 | 11.31 |
| **CDSL** | 16.51 | 10.02 |

The two-power main grid has a wide separation in power. CDSL identifies all 12 lower-power observations with no extras in 2,000 of 2,000 trials for equal feature variances and in 1,997 of 2,000 for unequal variances. A separate ranking check at 50 dimensions recovers the complete group 899 times in 900, compared with 647 for raw energy. At ratio 100.67 both statistics place all twelve quieter observations first in all 100 trials. Total energy selects exactly those rows in 52 trials, keeps 11 rows in four and retains the full graph in 44. Residual scores give the correct split every time. Mean CE is 20.59% for total energy and 10.41% for residuals. This comparison separates ordering from detecting the size of the quieter group. The full partition is scored on every observation.

[Residual correction and assignment](transfer.md) · [Control means](../tables/simulation_controls.csv) · [Selection frequencies](../tables/reference_checks.csv) · [Ranking experiment](../tables/initialization.csv) · [Gap sensitivity](../results/ablation.csv) · [Profile errors](../tables/profile_errors.csv) · [ALPCAHUS cutoff sensitivity](../tables/cutoff_paired.csv)

### Same inputs at the graph step

The following comparison expands Table 1(b) by rerunning the ensemble with 128 starts and 20 inner iterations at fixed seeds. The first five rows vary the representation of the complete input. The remaining ensemble rows use the CDSL reference indices and the same basis update, with 24 retained affinities unless specified.

| Ensemble input or CDSL | Isotropic noise | Anisotropic noise |
|---|---:|---:|
| Original | 20.52 | 30.05 |
| Unit length | 18.48 | 27.27 |
| CDSL feature scales | 20.52 | 12.69 |
| CDSL feature scales, then unit length | 18.48 | 11.01 |
| Total-energy feature scales | 20.52 | 13.15 |
| Scaled references | 20.38 | 12.98 |
| Unit references | 19.43 | 12.10 |
| Graph input, cutoff 24 | 20.54 | 13.48 |
| Graph input, cutoff 6 | 21.86 | 14.42 |
| **CDSL** | 16.51 | 10.02 |

[Preprocessing controls and paired intervals](../tables/matched_preprocessing.csv) · [Block diagnostics](../tables/projector_checks.csv) · [Reference selection controls](../tables/selection_controls.csv)

## Measured spectra

| Design | Paired runs | ALPCAHUS | CDSL | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Quasars, supplied, 16 starts | 50 | 15.47 | **1.46** | 14.01 |
| Quasars, supplied, 64 starts | 50 | 6.14 | **1.46** | 4.68 |
| Quasars, centered, 16 starts | 50 | 25.04 | **8.09** | 16.96 |
| Quasars, centered, 64 starts | 50 | 21.26 | **8.09** | 13.18 |
| Indian Pines, training mean, all pixels | 10 | 64.82 | **61.11** | 3.72 |
| Indian Pines, training mean, held out | 10 | 65.07 | **61.57** | 3.51 |
| Indian Pines, class means, all pixels | 10 | 61.75 | **53.71** | 8.03 |

![Quasar error distributions](../figures/previews/quasars.png)

The quasar sets contain the same 400 objects from each class under each centering convention. Both panels show all 50 original draws. CDSL has a lower error than the 64-start ALPCAHUS ensemble on 47 of the 50 centered draws and on all 50 supplied draws. Centering each cropped spectrum removes a group-specific offset.

![Indian Pines, the first split](../figures/previews/pines.png)

The primary scene result uses one unlabeled training mean. Held-out CE uses the label permutation learned from the training pixels. On the full scene CDSL reduces CE on ten of ten splits. Mean intersection over union is 18.61% for CDSL and 19.49% for ALPCAHUS across the 16 foreground classes. The class-centered array uses labels during preprocessing and is a separate benchmark control.

[All measured methods](../tables/field_methods.csv) · [Paired counts](../tables/field_pairs.csv) · [Scaling with and without common-direction attenuation](../tables/metric_interaction.csv) · [Class contributions to CE](../tables/pines_difference.csv) · [IoU conventions](../tables/pines_iou_means.csv)

### Out-of-sample assignment

At a fixed LR-ALPCAH refit, changing the partition lowers mean CE from 23.35% to 14.73% on the 400 centered quasar queries and from 65.07% to 61.78% on held-out Indian Pines pixels. Nyström extension gives 10.24% and 61.57%. [Query construction and paired scores](transfer.md) · [Table 3(a)](../tables/quasar_transfer.csv) · [Table 3(b)](../tables/pines_transfer.csv)

### Quality-stratified draws

The separate check in Section 5.3 draws 200 observations per class from each outer quartile of the pooled instrumental variance proxy. Nothing is added to the spectra. All rows enter CE, including unsplit draws. The table reports mean CE in percent. Both size-matched controls use the size chosen by CDSL.

| Input | Splits / 50 | ALPCAHUS | Scaled unit ALPCAHUS | All nodes | Random | Energy | CDSL | All nodes minus CDSL (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supplied | 11 | **5.75** | 8.20 | 21.32 | 20.40 | 17.54 | 17.40 | 3.92 [1.80, 6.04] |
| Centered | 12 | **22.26** | 26.55 | 26.15 | 25.64 | 22.41 | 22.52 | 3.64 [1.72, 5.55] |

All twelve centered splits lower CE compared with the full graph. CDSL retains 4,796 of 4,800 low-variance appearances in these draws, all from the lower quartile. The energy control is close at that imposed size. The energy ratios alone never reach 1.5. The raw ALPCAHUS ensemble has the lowest mean CE on both stratified inputs. The observed differences between repeated draws are conditional on these two archives.

[Design](selection.md) · [Graph weights and errors](../tables/feature_geometry.csv) · [Paired changes](../tables/quasar_quality_pairs.csv) · [Input permutations](../tables/order_effects.csv)

## Prediction from compressed readings

Each entry is clean mean squared error per original coordinate, averaged over 2,000 training and test draws. Bold indicates the lowest displayed value in each row. HePPCAT uses the same total rank, feature scales and estimated noise groups as CDSL. The ALPCAHUS comparisons pass the labels of the CDSL reference indices through the same moment estimation and prediction rules. The unscaled version uses identity band weights throughout. Pooled classes preserve the prior-weighted signal covariance but use only one component per power.

| Noise profile | Sensor | Readings | HePPCAT | Raw ALP labels | Scaled ALP labels | Scaled unit labels | Matched graph input | Pooled classes | CDSL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isotropic | Dense | 16 | 0.8058 | 0.7934 | 0.7934 | 0.7801 | 0.7931 | 0.7845 | **0.7751** |
| Isotropic | Dense | 32 | 0.7170 | 0.6976 | 0.6976 | 0.6842 | 0.7028 | 0.6944 | **0.6787** |
| Isotropic | Dense | 64 | 0.5975 | 0.5633 | 0.5633 | 0.5492 | 0.5765 | 0.5767 | **0.5425** |
| Isotropic | Coordinate sampling | 16 | 0.8062 | 0.7946 | 0.7946 | 0.7808 | 0.7943 | 0.7860 | **0.7758** |
| Isotropic | Coordinate sampling | 32 | 0.7177 | 0.6982 | 0.6982 | 0.6851 | 0.7037 | 0.6954 | **0.6795** |
| Isotropic | Coordinate sampling | 64 | 0.5980 | 0.5636 | 0.5636 | 0.5498 | 0.5767 | 0.5775 | **0.5430** |
| Anisotropic | Dense | 16 | 0.7946 | 0.8105 | 0.7819 | 0.7713 | 0.7857 | 0.7786 | **0.7688** |
| Anisotropic | Dense | 32 | 0.6879 | 0.7298 | 0.6649 | 0.6545 | 0.6743 | 0.6716 | **0.6517** |
| Anisotropic | Dense | 64 | 0.5255 | 0.6258 | 0.4787 | 0.4673 | 0.4981 | 0.5122 | **0.4640** |
| Anisotropic | Coordinate sampling | 16 | 0.7505 | 0.8274 | 0.7302 | 0.7198 | 0.7368 | 0.7323 | **0.7170** |
| Anisotropic | Coordinate sampling | 32 | 0.6324 | 0.7507 | 0.5979 | 0.5875 | 0.6117 | 0.6151 | **0.5843** |
| Anisotropic | Coordinate sampling | 64 | 0.4897 | 0.6414 | 0.4381 | 0.4265 | 0.4595 | 0.4771 | **0.4227** |

### What changes when the partition changes?

Run [the paired check](../tools/partition_transfer.py) with `python tools/partition_transfer.py`. It joins [training labels](../results/preprocess.csv), [fit identities](../results/compression_fits.csv) and [test errors](../results/compression.csv) by seed and noise profile. One fit gives **one** recovery comparison. For each method average the full-signal MSE over two sensors and three budgets. The two profiles share the same latent signals on each seed. The counts below describe the stored fits without treating the repeated budgets as independent data.

On the same transformed references, compare the CDSL graph partition with `ALP_B1_24`. Both use identical input matrices, reference indices, post-partition estimation, assignment and decoding. The nominal cutoff of 24 retains every affinity among the 11 or 12 reference samples. The six-affinity control is reported in Section 5.1 and the matched comparison above.

| Noise profile | Paired fits | Same partition | Different | Lower CE | Equal CE | Higher CE | Lower MSE | Lower CE and MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isotropic | 2,000 | 1,260 | 740 | 701 | 15 | 24 | 719 | 692 |
| Anisotropic | 2,000 | 1,378 | 622 | 579 | 15 | 28 | 599 | 573 |
| Both | 4,000 | 2,638 | 1,362 | 1,280 | 30 | 52 | 1,318 | 1,265 |

The last five columns compare CDSL with the fixed-input ensemble **among different partitions only**. Agreement is up to relabeling. Matching partitions give identical error counts and full-signal MSE within numerical precision. In the other 1,362 fits, 44 have higher six-condition mean MSE under CDSL. The main tables include all fits.

The full ensemble on normalized, scaled data (`ALP_scaled_unit_24`) is a **different comparator**. Its labels on the reference indices match CDSL in 3,773 of the 4,000 fits. Among the other 227, CDSL has lower mean MSE in 187 and higher in 40. The full ensemble assigns other training rows itself, so matching reference labels here imply matching predictions through the shared recovery rule, but need not imply identical clustering errors.

![Per-coordinate reduction in mean squared error over two matched pooling controls](../figures/previews/recovery.png)

For each bar, subtract the full CDSL error from the indicated control error on the same test signals. Whiskers show pointwise 95% Monte Carlo intervals. With 64 measured coordinates and anisotropic noise the reduction relative to pooling the classes is 0.0544 per coordinate (11.4%). The other control pools only noise powers and gives a reduction of 0.0204. [Plot data](../figures/matlab/data/recovery.csv) · [Editable native chart](../figures/native/recovery.fig) · [MATLAB code](../figures/matlab/fig6_recovery.m)

[Design, sensors and baselines](compression.md) · [All methods, average and hidden-component errors](../tables/recovery_methods.csv) · [Means by cell](../tables/recovery_cells.csv) · [Training checks](../results/compression_fits.csv) · [Paired MSE records](../results/compression.csv)

The [simultaneous intervals](../tables/simultaneous_recovery.csv) for six ALPCAHUS controls and twelve settings use paired training draws. All 72 lower endpoints are positive. For the closest comparator, the reductions are small and range from 0.33% to 1.24%.

## Intermediate noise powers

Each row in Table 6 averages 500 fits at the same power ratio and noise profile. The fits at different ratios share latent draws. Raw and scaled unit refer to the two ALPCAHUS inputs. The full graph is labeled All. Recovery pairs the scaled unit ensemble labels with the CDSL reference indices and prediction rules. Bold identifies the lowest error, including ties at displayed precision. Exact requires all twelve lower-power rows with no extras.

| Noise profile | Power ratio | Split (%) | Exact (%) | Raw CE | Scaled unit CE | All CE | CDSL CE | Scaled unit MSE | All MSE | CDSL MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isotropic | 1 | 0.0 | — | 0.19 | 0.15 | **0.05** | **0.05** | 0.0225 | **0.0214** | **0.0214** |
| Isotropic | 2 | 0.0 | 0.0 | 0.22 | 0.20 | **0.10** | **0.10** | 0.0388 | **0.0373** | **0.0373** |
| Isotropic | 5 | 84.8 | 81.6 | 0.39 | **0.26** | 0.30 | 0.28 | **0.0849** | 0.0858 | 0.0851 |
| Isotropic | 10 | 96.6 | 88.6 | 0.71 | **0.45** | 1.17 | 0.53 | **0.1447** | 0.1675 | 0.1457 |
| Isotropic | 20 | 99.8 | 95.0 | 1.58 | 1.19 | 3.34 | **1.03** | 0.2414 | 0.3134 | **0.2404** |
| Isotropic | 50 | 100.0 | 99.4 | 5.69 | 4.31 | 18.24 | **3.83** | 0.4269 | 0.6166 | **0.4266** |
| Isotropic | 75.75 | 100.0 | 100.0 | 9.45 | 7.78 | 35.62 | **6.88** | 0.5237 | 0.8053 | **0.5205** |
| Anisotropic | 1 | 0.0 | — | 0.12 | **0.01** | **0.01** | **0.01** | **0.0183** | **0.0183** | **0.0183** |
| Anisotropic | 2 | 0.0 | 0.0 | 0.26 | 0.12 | **0.10** | **0.10** | 0.0324 | **0.0322** | **0.0322** |
| Anisotropic | 5 | 80.2 | 76.0 | 0.55 | 0.11 | 0.20 | **0.07** | **0.0696** | 0.0714 | 0.0704 |
| Anisotropic | 10 | 93.4 | 86.2 | 0.90 | **0.23** | 0.46 | 0.29 | **0.1211** | 0.1357 | 0.1222 |
| Anisotropic | 20 | 99.2 | 92.6 | 1.62 | **0.50** | 1.52 | 0.57 | **0.1974** | 0.2559 | 0.1984 |
| Anisotropic | 50 | 100.0 | 98.4 | 6.50 | 1.91 | 5.77 | **1.76** | **0.3558** | 0.5106 | 0.3566 |
| Anisotropic | 75.75 | 100.0 | 99.6 | 11.15 | 3.60 | 15.96 | **3.21** | 0.4457 | 0.6750 | **0.4448** |

[Paired CE and MSE](../tables/noise_transition_pairs.csv) · [Ranking and fitted graphs](../tables/ranking_graph.csv) · [Stability](../tables/selection_radius.csv) · [Complete checks](selection.md)

## Original notebook settings

| Design | Paired runs | ALPCAHUS | CDSL | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Notebook pairing, grid | 1,250 | 15.07 | **12.95** | 2.12 |
| Notebook pairing, count | 750 | **13.33** | 13.36 | -0.03 |
| Original pools, 400 per group | 50 | 11.32 | **1.56** | 9.76 |
| Original pools, 200 per group | 100 | 8.31 | **2.21** | 6.11 |
| Original Indian Pines split | 10 | 59.00 | **50.09** | 8.92 |

The synthetic notebook rows average all powers at dimension 50, with 50 draws per cell in the first design and 25 in the second. They keep the original generator's ordering and seed conventions. The last row varies ten fitting seeds on one fixed training set with class centering. Historical error tensors are audited separately from paired reruns.

[Paired synthetic cases](../tables/released_cells.csv) · [Summary](../tables/released_pairs.csv) · [Matched real inputs](../tables/upstream_pairs.csv) · [Stored sample indices](../results/source_indices.csv) · [Historical audit code](../tools/upstream_audit.py)
