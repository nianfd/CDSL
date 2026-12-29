# When does a smaller graph help?

The [design record](design_checks.md) fixes the two draw schemes and the variance ratios. No outcome is used to tune the selector. CDSL always requires an eligible adjacent ratio of at least 1.5. A separate rule for using local curvature as a band proxy stays at 0.75. The original benchmarks remain in [the protocol](protocol.md).

## Reproduce the checks

Follow the [installation and cache instructions](reproduction.md). Then run the commands from the project root. The smoke test uses a few seeds per design. The selection run performs all 14,400 additional ALPCAHUS fits. Each fit is an ensemble, with the last fit and reassignment enabled. The two commands create separate working directories. The full selection run writes seven records and eight summaries under `outputs/selection/`. It does not read the historical study. Thus the historical `archived_ce` field stays empty in the new feature summary. The main-grid error bound and the original recovery intervals use the complete archive via `python reproduce.py tables`.

```bash
python reproduce.py selection-smoke --workers 1
python reproduce.py selection --workers 4
```

Use `--output` on a drive with adequate space. Fewer workers reduce memory use. To regenerate all numerical tables from the supplied records, run `python reproduce.py tables`. To audit the archived partitions and all three noise-sweep decoders against fresh data from the recorded seeds, run

```bash
python tools/check_selection.py --replay-mse
```

The check uses a local data cache. With the authors' numerical environment, `--strict-inputs` also verifies the bytes of regenerated floating-point inputs. On other platforms, matrix factorizations can differ in the low bits. The original archive hashes are always tested by `python reproduce.py hashes`.

## Measured spectra and instrumental quality

Both [quasar inputs](../results/selection_qso.csv) use the same two archives, 2,500-row pools and 50 draw seeds. Each draw contains 400 objects per class. Its two centering conventions share all 800 row identities. The original protocol samples from the whole pool. The separate quality comparison fixes class counts in the two outer quartiles of the pooled `vfull` distribution. Pool counts are 204 and 1,046 below the lower limit and 1,001 and 249 above the upper limit. Each draw samples 200 per stratum in each class without replacement. Repeated draws necessarily share objects. The rows are shuffled before fitting. Each Julia input contains only the spectral array.

The proxy uses the original wavelength window and shares the flux normalization. It is used to define the stratified design and to check rankings. The [original analysis](../tables/quasar_quality.csv) reports two within-redshift correlations. The [paired differences](../tables/quasar_quality_pairs.csv) include all 50 draws, with uncertainty conditional on these pools. The `sample=split` records explain how membership changed the fit. They are descriptive subsets with no additional independent observations. The two conventions also share objects.

The full-graph control fixes the estimated band scales. For the other controls use as many nodes as CDSL selected. Draw the random subset with seed `40000000 + seed` or take the lowest total energies. For a proper subset, keep energy ordering, the graph and the subsequent likelihood update identical. The energy control receives CDSL's selected size. Its autonomous choice under the same ratio rule is recorded separately in `energy_nref`.

## Stability and feature weighting

[Selection stability](../results/selection_stability.csv) stores the largest eligible ratio, a sharp multiplicative radius and a membership check after permuting the input to the score calculation. The columns `gap` and `next_gap` are the two largest eligible ratios, including ties. `peak` gives the first maximizing index, and `rival` gives the competitor index only when it sets the radius. A perturbation of at most ten percent in every score has distortion at most $11/9$. The [summary](../tables/selection_radius.csv) includes counts guaranteed stable for this entire box. The other cutoff columns count gaps passing each value. No estimator was retuned. The [fitted-graph check](../tables/reference_bound.csv) reports the guaranteed zero and at-most-one error counts alongside actual errors. The original cross-class weights and powers use matching input digests. The score replay checks the same seed, group size, reference count, gap and distortion across platforms.

A separate [order check](../results/permutation.csv) repeats each measured-data fit after five permutations. Repetition zero uses the original input. Repetitions 1 to 5 add 52, 53, 54, 55 or 56 million to the draw seed for shuffling and keep the graph seed fixed. Only training rows are reordered. Membership, scales, labels and all-sample CE are evaluated after undoing the permutation. The first repetition also appears in [the original image check](../results/selection_order.csv) and the quasar records. The [order summary](../tables/order_effects.csv) uses all five repetitions. These robustness checks leave the primary experiments unchanged.

For [the feature diagnostics](../tables/feature_geometry.csv) the five fixed graph variants are replayed on identical original inputs. The [records](../results/geometry.csv) contain the fitted graph's mean cross-class weight, degree residual, feature digest, all labels and CE. The primary column `ce` uses the same platform as the matching ALPCAHUS inputs in Table 4. The `archived_ce` column retains the earlier Linux measurements. The geometry replay uses no true label to choose a graph.

## Fixed variance ratios

[Clustering](../results/selection_grid.csv) and [recovery](../results/selection_mse.csv) use 500 independent training draws crossed with seven ratios and two noise profiles. The same base draws supply the different ratios and both profiles. A fit has six paired sensing outcomes. Thus 42,000 records represent 7,000 configurations of 500 draws. Supervised information appears only after fitting. No result is discarded at weak separation or on a missed split.

- [Transition table](../tables/noise_transition.csv) reports the split rate, perfect ordering, exact selection, CE and per-coordinate MSE. Exact selection requires the complete set of twelve quieter observations with no extras. At equal powers this target is undefined. The two agreement counts compare reference partitions up to permutation. The full graph uses a different prediction rule after a split, so equal labels on selected rows can still give distinct MSE. The scaled unit ensemble transfers its labels into the identical CDSL predictor. Agreement then gives equal MSE to numerical precision.
- [Paired effects](../tables/noise_transition_pairs.csv) give comparator minus CDSL. MSE averages six configurations within a fit before estimating the standard error from five independent size cells. The control using every node invokes the no-split decoder. It tests the combined effect of selection and refinement. The scaled, normalized ALPCAHUS comparison uses the same selected indices, estimates and decoder construction with its own labels.
- [Graph and ranking diagnostics](../tables/ranking_graph.csv) distinguish accuracy on references from accuracy on the entire sample. The median spectral quantity is evaluated only where a numerical gap is present. Known powers and true classes are diagnostics and never enter any fit.

## Recovery intervals

[The simultaneous intervals](../tables/simultaneous_recovery.csv) correspond to Table 5 and the original 4,000 fits. The paired difference is computed before averaging in each of twenty cells with one hundred draws per cell. The `lo` and `hi` columns are pointwise. The `lo12` and `hi12` columns cover twelve settings for a fixed method. The article reports the wider `lo72` and `hi72` intervals for six ALPCAHUS controls across all twelve settings. These use a two-sided normal multiplier of 3.391763. A fit is the statistical unit even when several sensors reuse it. Bonferroni adjustment does not require independent sensors.
