# From unlabeled samples to a partition and subspace bases

The inputs are a real matrix `X` of shape `(n, p)`, the number of groups `k` and a working signal dimension `r`. A row of `X` is one observation. No class labels or noise variances are supplied. The code expects finite, complete rows with at least three coordinates, `2 <= k < n` and `1 <= r < p`. At least one reference direction must be nonzero.

![From projected residuals to a reference graph and an assignment](../figures/previews/framework.png)

## Why the graph uses a subset

For an independent pair, the expected squared inner product of normalized directions depends on both class-conditional second moments. The expected energy projected onto a known subspace depends on just one. In the symmetric coefficient model of the paper, going from a lower noise power to a higher one retains a fraction $a$ of the mean projection contrast. When both endpoints are noisy, the corresponding fraction for a squared inner product is $a^2$.

This calculation motivates using reliable directions for the graph. The fitted graph uses absolute inner products followed by balancing. The [edge diagnostic](../experiments/edge_diagnostic.py) measures the fraction of fitted edge weight crossing the planted boundary and checks the corresponding two-class spectral bound.

## One residual matrix, two estimates

The assumed noise covariance for observation $i$ is $\sigma_i^2 D$ with a positive diagonal $D$ of mean diagonal entry one. Each of eight blocks, or one block per row for smaller samples, is held out in turn. The leading directions of normalized observations in the other blocks estimate the joint span. In the paper's column convention, let $R$ project onto its orthogonal complement. Then

$$
H=R\odot R,\qquad \eta_i=H^{-1}(Ry_i)^{\odot 2},\qquad
s_i=\mathbf 1^{\mathsf{T}}\eta_i/p,\qquad
\widetilde d=n^{-1}\sum_i\eta_i .
$$

The inverse in the notation is a linear solve in the code. For each block, the two right-hand sides are $\mathbf 1/p$ and the sum of the squared residuals. The rank of the span is reduced until its largest leverage is below $1/2-10^{-9}$. This gives positive weights for the sample score. Any signal outside the fitted span remains in the residual. The [diagnostics](../tables/projector_checks.csv) give the captured signal energy, fitted dimensions, largest leverages, conditioning, score bias and block-count sensitivity.

* The **sample score** ranks the observations. The split is made at the largest admissible ratio of consecutive sorted scores when it reaches 1.5. When no split qualifies, every row enters the graph.
* The **feature profile** changes angles. The default estimate pools the corrected residuals. When the smoothness statistic falls below 0.75, the estimator switches to a median of squared second differences along the given feature order. This rule is active for both measured data sets. All 5,000 main synthetic fits and all 7,000 fits in the power sweep use the residual profile. A nearly flat estimate reverts to equal weights. Let $d_{\mathrm{norm}}$ denote the resulting mean-one profile. Equation (7) sets $\widehat d_j=((d_{\mathrm{norm}})_j+0.025)/1.025$.

## Reference graph and assignment

1. Scale the features by $\widehat D^{-1/2}$ and normalize each reference. Attenuate directions that are strong across the reference set. A common scalar makes the average squared length one.
2. Use absolute inner products for the similarities, so each comparison is invariant to reversing either direction. Project the regularized similarities onto the symmetric nonnegative matrices with unit row sums and zero diagonal. The sparse working set grows until every omitted edge has nonpositive reduced weight. Equation (10) distinguishes the optimal graph $W_\star$ from the numerical graph $W$. The implementation checks $\lVert W\mathbf 1-\mathbf 1\rVert_\infty\leq 10^{-4}$.
3. Collect eigenvectors for the $K$ largest algebraic eigenvalues of $I_\ell-L_W$, where $\ell$ is the reference count and $L_W$ is the graph Laplacian. Divide each row by its Euclidean norm floored at $10^{-30}$, so a zero row stays zero. Run `KMeans` with 20 starts and keep the reference labels fixed.
4. After a split, floor the reference noise estimate before computing the second group power and the common signal strength. Both noise powers are thus positive and ordered. Compute class probabilities from the initial bases for the remaining rows. Hold these probabilities fixed for one likelihood-weighted update. After division by the reference coefficient, each remaining sample contributes weight $\rho_{ik}\chi_2/\chi_1$ to the update for class $k$ in Eq. (16). Here $\rho_{ik}$ is the posterior class probability and $\chi_2/\chi_1$ is the relative precision factor. The updated bases determine the final assignments and signal covariances. With all rows retained, the graph partition is final.

### Repeated eigenvalues

For a computed graph $W$ we use $I_\ell-L_W$ with $L_W=\operatorname{diag}(W\mathbf 1)-W$. At unit degree this matrix equals $W$. Its unit eigenvectors include the normalized indicators of the connected components. Store these in the columns of $Z_0$. When there are exactly $k$ components, the resulting embedding is already complete. With fewer components, subtract $3Z_0 Z_0^{\mathsf{T}}$ during the sparse eigensolve for the remaining directions. This places the known modes at $-2$, below the spectrum of a unit-degree symmetric nonnegative graph, without moving the other modes. With more components than groups, select a $k$-dimensional subspace within the tie using the leading eigenvectors of $Z_0^{\mathsf{T}}QZ_0$, where $Q$ is the original absolute affinity matrix.

### How much can a ranking change?

For scores above the numerical denominator floor, write $\Gamma_{\max}$ and $\Gamma_{\mathrm{next}}$ for the two largest eligible ratios including ties. A change from positive scores $s$ to $s'$ has distortion $\max_i(s_i'/s_i)/\min_i(s_i'/s_i)$. The infimum of the distortions that change membership is

$$
\operatorname{rad}(s)=
\begin{cases}
1.5/\Gamma_{\max},&\Gamma_{\max}<1.5,\\
\min\{\Gamma_{\max}/1.5,\sqrt{\Gamma_{\max}/\Gamma_{\mathrm{next}}}\},& \Gamma_{\max}\ge 1.5.
\end{cases}
$$

Drop the competing-gap term if only one candidate exists. With no eligible gap the set is constant. This is a score-only result. The same membership keeps the fitted graph, updated labels and decoder fixed at given data, scales, input order and random seed, assuming distinct reference energies after a split. [Boundary witnesses](../experiments/reference_checks.py) change the selected size just past the bound on 12,200 fits.

### Checking the returned reference labels

Theorem 2 links the scaled reference directions to the fitted affinities and spectral embedding. In a comparison graph, all references in a given class send the same total weight to each target class. Individual edge weights can differ. The class indicators span the leading eigenspace if the gap in Eq. (26) is positive. Equation (27) bounds the change in this space after graph optimization. [The algebra checks](../tests/test_analysis.py) include unequal edges and both regimes of the two-level affinity formula.

The graph diagnostic in Section 5.2 uses Proposition 1 and the measured eigengap. It uses class labels only after fitting. For two classes let $L_W$ be the graph Laplacian, $\zeta_2,\zeta_3$ its second and third eigenvalues, and $\omega$ the mean cross-class edge weight, averaged equally over the two classes. With $\zeta_3>\zeta_2$, the [two-class check](../experiments/edge_diagnostic.py) uses the clipped complement of $\delta_W$ in Eq. (28)

$$
\left[1-\delta_W\right]_+=\left[\frac{\zeta_3-2\omega}{\zeta_3-\zeta_2}\right]_+ .
$$

For a gap of at most $10^{-8}$ the diagnostic returns zero for the clipped complement. We use $\mathcal R_{\mathrm{km}}$ for the Frobenius norm of the row-normalized embedding after subtracting each fitted cluster mean. For $\delta_W<1$ and class counts between $\ell_{\min}$ and $\ell_{\max}$, Eq. (29) guarantees exact labels if

$$
\mathcal R_{\mathrm{km}}+\sqrt{2\sqrt{\ell\,\ell_{\max}}(1-\sqrt{1-\delta_W})}
 <\sqrt{\frac{2\ell_{\min}}{\ell_{\min}+1}} .
$$

The check keeps a numerical margin of $10^{-8}$ and does not assume a globally optimal K-means solution. The paper gives the general case for $K$ classes. A failed inequality is inconclusive. The archive reports the number meeting the sufficient condition separately from the total number of exact partitions.

Squaring the left side gives $B_W$. For $\delta_W<1$ and $B_W<\ell_{\min}$, the number of reference errors after label matching is at most $\ell_{\min} B_W/(2\ell_{\min}-B_W)$. This test also bounds errors when it cannot establish exact labels. See [the measured counts](../tables/reference_bound.csv) and the [integer checks](../tests/test_selection.py).

### Cross-class edges in the fitted graph

The structural comparison in Theorem 2 uses the fitted affinities. For the actual partitions, Section 5.2 uses the observed graph and the spectral gap in Proposition 1. Among the 3,086 partitions certified by Eqs. (28) and (29), 3,012 graphs contain positive weight between classes. The median cross-class weight over all 3,086 certified cases is 0.033.

Run the following from the repository root to reproduce the counts from [the stored edge diagnostics](../results/edges.csv).

```python
import csv
from statistics import median

with open("results/edges.csv", encoding="utf-8-sig", newline="") as stream:
    rows = [row for row in csv.DictReader(stream)
            if row["method"] == "CDSL" and float(row["ratio"]) > 1]

certified = [row for row in rows if int(row["certified"])]
cross = [float(row["cross"]) for row in certified]
assert len(rows) == 4000
assert sum(float(row["error"]) == 0 for row in rows) == 3952
assert len(certified) == 3086 and all(float(row["error"]) == 0 for row in certified)
assert sum(weight > 0 for weight in cross) == 3012
assert round(median(cross), 3) == 0.033
```

## API

For a self-contained example with `X` and `X_new` defined, see the [quick start](../README.md#fit-and-predict). The [equation index](equations.md) links each stage to its implementation and tests.

```python
import numpy as np
from cdsl import fit

labels, classify, prior, info = fit(X, k=2, r=3, seed=7)
new_labels = classify(X_new)
bases = [np.linalg.qr(factor, mode="reduced")[0] for factor in prior.F]
```

Each element of `bases` spans a fitted subspace in the original coordinates. For zero-based class index `k`, `prior.F[k]` contains the $p$ by $r$ covariance factor $\widehat D^{1/2}\widehat U_k\Theta_k^{1/2}$ from Section 6.1 (the manuscript numbers classes from one). The diagonal signal powers have a positive floor, so the thin QR factorization above preserves the span. The labels and bases are available without a sensing matrix.

`labels` contains zero-based integers in input order. Use the **same preprocessing** on `X_new`, including any training mean. With a split, `classify` uses the second group's class rule. Without a split, it projects graph weights onto a probability simplex and extends the fitted embedding. For this extension, $\Lambda_{\rm reg}$ replaces eigenvalues of magnitude less than $10^{-8}$ with positive $10^{-8}$ before inversion. Reapplying that extension to training rows need not reproduce their original transductive labels.

| Object | Field | Meaning |
|---|---|---|
| `info` | `idx` | Zero-based row indices, in the order used to form the graph |
| `info` | `graph_input_sha256` | Digest of the row-major little-endian float64 matrix entering the absolute Gram calculation |
| `info` | `rank` | Fitted joint dimension in each held-out block |
| `info` | `gap` | Largest candidate score ratio, or one for an empty search |
| `info` | `smooth` | Whether local second differences were used |
| `info` | `diagonal_error` | Maximum residual of the constant-diagonal solve |
| `info` | `dual_error` | Maximum absolute row-sum error of the fitted graph |
| `prior` | `d` | Estimated mean-one feature profile |
| `prior` | `F`, `pi` | Class covariance factors and probabilities |
| `prior` | `nu`, `mass` | Working noise levels and their mixture weights |

## Recover a signal from linear measurements

With two estimated groups, use the returned `prior` directly after fitting. The rows of `P` define the sensor and must be linearly independent. For example, with a coordinate sampler and a common training mean already removed, use

```python
import numpy as np

coordinates = np.arange(0, X.shape[1], 3)
P = np.eye(X.shape[1])[coordinates]
readings = X_new[:, coordinates]
estimate = prior.decode(readings, P)
```

The output has one row per test observation and one column per original feature. The prediction call uses only the readings, the sensor and the class model. In Eq. (40), $w_{kb}(z)$ is a posterior probability over class $k$ and noise group $b$ given a reading vector $z$. These weights sum to one across all class and noise pairs. The projection weights in Eq. (16) apply only during fitting. If the full data were centered, center the readings by the corresponding projected training mean before prediction and add the mean back to the output.

For a completely simulated example use `python reproduce.py recover`. Table 5 uses the [original two-power grid](compression.md). In [Table 6](selection.md), all training sets enter the recovery comparison. With a full graph the software sorts the assigned residual powers into two nearly equal bins. The class factors use the within-class eigenvalues after subtraction of the mean fitted noise power. These empirical estimates affect prediction only. Graph membership and cluster labels remain fixed.

See the [public interface](../cdsl/model.py), [numerical implementation](../cdsl/_learning.py), [small example](../examples/cluster.py) and [mathematical checks](../tests/).
