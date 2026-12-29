# From the equations to the code

[Quick start](../README.md#quick-start) · [Method and API](method.md) · [Trial protocol](protocol.md) · [Result files](results.md)

The paper writes each observation $y_i$ as a column. Python uses row $i$ of `X` for $y_i^\mathsf{T}$. Thus `X` contains the **noisy observations**. The latent $x_i$ is available only in the simulation and evaluation code. Python labels and indices start at zero.

## Algorithm 1

Start at [`cdsl.fit`](../cdsl/model.py). The numerical routines below are in [`cdsl/_learning.py`](../cdsl/_learning.py).

| Paper | Routine | Quantity to inspect |
|:---|:---|:---|
| (1)–(2) | [`design`](../experiments/landscape.py) | The two synthetic profiles use the same latent signals, standardized noise and row permutation. Equation (2) is the conditional variance of the raw inner product. |
| (3)–(5) | `orthogonal_scores` | In one held-out block, `L` is $R$, `M` is $H=R\odot R$ and `squared` contains the squared residuals. Symmetry of $H$ permits two solves per block, independent of the number of rows. |
| (6) | `select` | The slice starts at $K(r+1)$ and stops before $\lfloor 0.6n\rfloor$. A ratio of exactly 1.5 triggers a split. The first maximizing gap determines membership. Energy then sets the order of the selected rows. |
| (7) | `parameters`, `scale`, `_normalize_profile` | `prior.d` contains the diagonal of $\widehat D$. If the data pass the smoothness test, the profile uses local second differences. Otherwise `parameters` uses the positive part of the corrected pooled estimate. |
| (8) | `global_graph` | `features` contains the transformed reference rows, in a rotated coordinate system. Its digest in `info["graph_input_sha256"]` is computed at the Gram matrix. |
| (9)–(10) | `balance` | The input is the absolute Gram matrix. The solver adds missing active pairs and returns a symmetric graph, node potentials and the maximum degree residual. |
| (11) | `graph_modes`, `global_graph` | These routines keep the connected-component eigenspace, resolve ties and run 20 seeded K-means starts. The no-split prediction path uses `simplex` and the fitted embedding. |
| (12)–(14) | `moments` | `low` and `high` estimate the two noise powers after a split. `theta` is the fitted signal power per active direction. |
| (15)–(16) | `moments` | Initial class probabilities produce fixed responsibilities `rho`. The multiplier `ratio` equals $\chi_2/\chi_1$. Only the nonreference labels are assigned after the single basis update. |

**Check the two implementations of Eq. (5).** [`test_cdsl.py`](../tests/test_cdsl.py) solves separately for every $\eta_i$ and checks both its sample and feature averages against the two right-hand sides used for each block.

**Check the matched partition comparison.** If $B_0B_0^\mathsf{T}=V\Lambda V^\mathsf{T}$, then the row-oriented implementation of Eq. (8) produces $B_1^\mathsf{T}V$. Right rotation leaves the Gram matrix unchanged. [`test_interface.py`](../tests/test_interface.py) computes this Gram matrix by a linear solve. In [`preprocess.py`](../experiments/preprocess.py), the training rows supplied to ALPCAHUS must have the same digest as the rows used by the CDSL graph. The Julia driver also checks the input file before fitting. For Indian Pines the last 7,749 rows enter prediction only. For the synthetic $B_1$ comparison both partitions feed the same [`moments` update](../experiments/landscape.py).

## Analysis and evaluation

| Paper | Where to look | Role |
|:---|:---|:---|
| (17)–(24) | [`contrasts.py`](../experiments/contrasts.py), [`test_identities.py`](../tests/test_identities.py) | Directional moments and contrast attenuation for pairs and projections. |
| (25)–(27) | [Angular identities](../tests/test_identities.py), [edge diagnostics](../experiments/edge_diagnostic.py) | The bounds for learned edges, the anisotropic expansion and the absolute kernel concern interpretation. Actual edge weights use (9)–(10). |
| (28)–(31) | [Block diagnostics](../experiments/score_checks.py), [quadratic-form tests](../tests/test_cdsl.py) | Diagonal correction, leverage, weighting and residual signal leakage. |
| (32)–(34) | [`allocation.py`](../experiments/allocation.py), [`reference_checks.py`](../experiments/reference_checks.py) | Pair contrast at fixed size and the distortion needed to change membership. |
| (35)–(36) | [`edge_diagnostic.py`](../experiments/edge_diagnostic.py), [`test_graph.py`](../tests/test_graph.py) | Subspace alignment and the certificate for the actual rounding. These diagnostics use labels after fitting. |
| (37) | [`binary_errors`](../experiments/landscape.py), [`match`](../experiments/spectra.py) | Evaluate both label permutations for two classes or use the Hungarian assignment for general $K$. |
| (38)–(39) | `Prior.decode`, [`compression.py`](../experiments/compression.py), [`check_prediction.py`](../tools/check_prediction.py) | Conditional signal mean given a new measurement vector. The independent solver whitens the noise and works in latent coordinates. |
| (40) | Appendix, [selection checks](selection.md) | A high-probability bound on score deviation. Computing the bound is not a step in `fit`. |

## Two recovery controls

The API returns `prior.F[k]` such that $\Sigma_k=F_kF_k^\mathsf{T}$. In `prior.decode(readings, P)` the rows of `readings` are the $z^\mathsf{T}$ of Section 6. To reproduce the two pooling operations in Table 5, continue from the [standalone example](../README.md#fit-and-predict).

```python
readings = X_new @ P.T
separate = prior.decode(readings, P)
pooled_classes = prior.pool_classes().decode(readings, P)
pooled_powers = prior.decode(readings, P, variant="one_power")
```

- `single_class` in the trial CSVs uses $\sum_k\pi_k\Sigma_k$ and keeps both noise powers. This is the comparator in the recovery proposition.
- `one_power` averages the two noise powers using `prior.mass` and keeps the classes separate. The earlier argument `variant="pooled"` is an alias for this operation.

Run `python reproduce.py test` for the matrix identities and interface checks. The [reproduction guide](reproduction.md) covers rerunning the estimators and auditing the saved results.
