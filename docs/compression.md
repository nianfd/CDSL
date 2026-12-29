# Recovering a new signal from fewer readings

This is a downstream test of the fitted clustering model. The training set is complete and noisy. A new row supplies only its linear readings. No fitted quantity is updated at test time.

For [Table 5 confidence intervals and the Table 6 no-split prediction rule](selection.md), see the additional design notes. All fits are retained for the intermediate-power comparison.

The [recovery API](equations.md#two-recovery-controls) exposes the class-pooling and power-pooling controls separately. Use real, nonempty arrays and a full-row-rank sensor with fewer rows than signal coordinates.

## Fixed design of Table 5

- Reuse all 20 unequal-power cells of the 100-dimensional grid with six lower-noise observations per class and the paired grid with feature-dependent noise, with 100 trials per cell. Use the fits recomputed for the matched-input comparison in the same numerical environment.
- In each trial retain the training bases. Redraw the uniform coefficients, Gaussian noise and row permutation using a new generator. Use the same sample counts by class and noise level as in training. Both feature profiles share the new latent signals, white noise and sensors.
- Draw a permutation of the 100 coordinates and a Haar frame with 64 orthonormal rows independently of the fitted model. The first 16, 32 and 64 rows give nested budgets within each sensor family. Add noise in signal space before measurement. Recovery targets are the latent, noiseless signals on **all 100 coordinates**, including the sampled coordinates. The archive also gives the unobserved-component error on the orthogonal complement of the readings.
- Each fit has a new test batch of $2(6+N_2)$ test vectors with $N_2$ equal to 6, 80, 153, 226 or 300. Four unequal variance ratios and 100 fits per cell give 636,000 test spectra per profile, sensor and budget. The two profiles share latent signals. The posterior uses fitted class and level proportions. In three fits the reference set has size 11 although the quieter group has size 12.
- The primary statistic is mean squared error per coordinate, averaged over test rows, trials and then cells, giving equal weight to every cell. A paired standard error uses trial differences within cells. A relative reduction divides the difference of means by the comparator mean. Subgroup and sensor averages use the same trials and never serve as additional independent replicates.

## Fits

All methods see the same training sample and the same test readings. Test classes, true powers, feature variances, full test rows and clean targets are unavailable to the predictors.

1. **CDSL** reuses the class covariances, proportions, two noise powers and level proportions fitted by clustering. The predictor averages the Gaussian conditional means over the class and power of each query. The training coefficients are uniform, so this is a working Gaussian model.
2. **ALPCAHUS with the shared readout** supplies full-sample labels from the public 128-start ensemble with cutoff 24 and 20 inner iterations. We pass the labels of the same reference indices to exactly the CDSL moment fit, likelihood update and decoder. The native comparison uses unscaled observations and identity feature weights. In the matched comparison both methods use the same estimated feature scales across all steps. We also use the full-sample scaled and length-normalized labels, then evaluate the reference-only partitions on the scaled unit directions ($B_0$) and the transformed directions ($B_1$). Length normalization and the common-direction transform affect the clustering step. All matched fits estimate the signal and noise moments from the same amplitude-preserving scaled training samples. These prediction rules extend ALPCAHUS, whose original output consists of subspaces and assignments.
3. **HePPCAT** fits a single rank-six model with the same estimated noise groups and feature scales, and integrates over the fitted noise groups at test time. The additional rank matches the sum of the two class ranks. The [implementation](../experiments/grouped.py) uses one deterministic probabilistic PCA initialization. The two initial noise powers equal the mean trailing covariance eigenvalue subject to the variance floor. Each expectation–maximization cycle updates the factor and then the grouped variances, recomputing the conditional moments between updates. With per-row mean log likelihood $\mathcal L_j$ after iteration $j$, the stopping condition is $\mathcal L_j-\mathcal L_{j-1}\le 10^{-6}(1+|\mathcal L_{j-1}|)$, with a cap of 20,000. All [4,000 fits](../results/compression_fits.csv) converged in 8 to 811 iterations, with median 48. Test prediction is the same conditional mean as for CDSL with a single class and the empirical proportions of the two estimated groups.
4. **Controls on the fitted CDSL prior** replace the two class covariances with their prior-weighted mean (rank at most six), replace the two noise powers with their mean, or choose the highest posterior component instead of averaging. The covariance-matched control and the mixture have identical signal covariance and different higher moments.

Each condition is evaluated with both sensing families. Unscaled ALPCAHUS and the scaled version coincide when the estimated profile is constant. The readout is the conditional mean under the fitted mixture.

The main comparison includes every draw. When an initial partition assigns fewer than three references to one class, the leading three eigenvectors include an orthonormal completion. To check the impact of this case, `reference_ids` and `min_support` in [the partitions](../results/preprocess.csv) record the selected training indices in order and the smallest number assigned to a class. Indices are zero based. On the measured data, `training` denotes the complete training set.

For each ALPCAHUS comparison, the `supported_*` fields in [the recovery table](../tables/recovery_methods.csv) also summarize the subset where each method assigns at least three references per class. We keep equal weights for the 20 design cells and report the number of paired fits. This subset varies by method. Use the unfiltered columns for direct comparisons across methods.

## When do the classes improve prediction?

The pooled-class predictor keeps the fitted mixture of noise powers. Holding the model fixed, retaining the classes gives a strictly smaller expected squared error precisely when at least two projected signal covariances differ. The proof in the article uses orthogonality of the conditional mean and the largest-variance component along a ray of readings. This statement concerns risk under the fitted distribution. Table 5 tests the prediction on new signals whose coefficients follow the uniform law of the clustering benchmark.

For the two classes in these runs, write $A_k=P\Sigma_kP^{\mathsf{T}}$. The [independent solver](../tools/check_prediction.py) reports the minimum of $\|A_1-A_2\|_F/(\|A_1\|_F+\|A_2\|_F)$ across the 24,000 model and sensor combinations. Its value is 0.45756. The [unit tests](../tests/test_recovery.py) also cover equal projected covariances with different hidden correlations, unequal class weights, tied noise powers and nonorthogonal sensing rows.

## Independent numerical check

The [second solver](../tools/check_prediction.py) rebuilds the fits from the saved partitions. It works in the latent coordinates after whitening the noise in the readings. Given a covariance factor $F_k$, factor $P\widehat D P^{\mathsf{T}} = LL^{\mathsf{T}}$ and write $L^{-1}PF_k=U\operatorname{diag}(s)V^{\mathsf{T}}$. Put $a=L^{-1}z$ and $h=U^{\mathsf{T}}a$. For power $\nu$ the component estimate is

$$
F_k V \operatorname{diag}\left(\frac{s_j}{s_j^2+\nu}\right) h .
$$

The squared Mahalanobis distance is $\sum_j h_j^2/(s_j^2+\nu)+\|a-Uh\|_2^2/\nu$. The log determinant, up to a common constant, is $\sum_j\log(s_j^2+\nu)+(m-\dim h)\log\nu$. Combining the component estimates with their posterior probabilities checks the reading-space implementation without calling its prediction routine. The audit also computes the error on unmeasured directions by subtracting observed error energy from total error energy.

Run the checks below with the [matching numerical environment](reproduction.md). Use the first command to check one draw from every cell and the second to check the complete archive. A digest mismatch means the locally generated floating-point input differs. In that case use the results from a fresh full run on the same host, adding the option `--results outputs/full/results`.

```bash
python tools/check_prediction.py
python tools/check_prediction.py --trials 100 --workers 2
```

