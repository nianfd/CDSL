# Which part of the clustering rule transfers?

## Scores and feature variances

The residual estimator in Eq. (5) has two outputs. The scalar score determines graph membership. The vector average determines feature scales in the residual branch of Section 3.2. The comparisons use the same draws, dimensions and seeds.

| Comparison | Changed quantity | Fixed quantity | Evidence |
|---|---|---|---|
| Table 2(b), ordinary residual energy | Score for ranking each sample | Corrected feature scales | [4,900 score comparisons](../analysis/score_stability.csv) |
| Table 2(a), uncorrected residual variances | Profile used for scaling | Reference indices | [Paired errors](../tables/residual_pairs.csv) |
| Theorem 4 | Scaling by corrected or ordinary residual variances | All sample scores, signal directions and interference | [Threshold identities](../tests/test_analysis.py) |

Theorem 3 certifies the same selected samples in 4,887 unequal-power trials. In 4,899 trials the sets actually agree, and the final binary partitions agree in all 4,900. To isolate the effect of feature scaling, compare `residual` and `CDSL` in [the original ablation records](../results/ablation.csv). Divide the counts by the sample size in [the design](../results/landscape_cases.csv), then average trial differences within each cell. Each cell carries equal weight.

Under anisotropic noise, replacing the ordinary profile with the corrected one gives the following CE reductions in percentage points. The intervals describe Monte Carlo uncertainty in the specified simulations.

| Unequal-power cells | Ordinary CE (%) | Corrected CE (%) | Paired reduction [95% interval] |
|---|---:|---:|---:|
| All 20 | 10.15 | **10.02** | 0.13 [0.08, 0.19] |
| 16 cells with more than six noisy samples per class | 10.87 | **10.65** | 0.22 [0.18, 0.27] |
| Four cells with six noisy samples per class | **7.26** | 7.50 | −0.24 [−0.46, −0.02] |

With equal leverage the two scores coincide by Eq. (32). Even so, an ordinary squared residual mixes the variances of different features. Equation (34) gives the difference in squared estimation error for one held-out Gaussian block before clipping and normalization. In the 20 anisotropic settings with unequal noise powers, the average profile error $\lVert\widehat d-d\rVert_2/\sqrt p$ falls from 0.273 to 0.206 after correction.

### How the feature weights change the labels

In Theorem 4 the two class directions share a common component. The data also have an orthogonal interference component whose sign varies inside each class. The transformed graph ranks links according to the scaled energies in the class and interference directions. In Eq. (37) correction lowers the squared amplitude needed to separate the classes by $2\varrho^2/[(p_0-2)(2+0.025)]$. Appendix C follows the selected split through the weighted basis update.

Run `python -m unittest discover -s tests -p test_analysis.py -v` to verify the matrix and rational identities in Sections 4.2–4.4 with fixed inputs. The [projection tests](../tests/test_profile_transfer.py) also check the equal-leverage identity independently of the graph.

## Assignment of new observations

**Quasars.** Fig. 4 evaluates labels on the 800 training spectra in each draw. Table 3(a) uses a separate set of 400 queries. The same panel of 200 per class was reserved in [the original study code](../experiments/spectra.py) for evaluating subspace estimates. Its rows are outside both 2,500-object sampling pools. The training pools, order and draw seeds are unchanged. The panel generator uses seed 31842000. The centered input subtracts the mean of each cropped spectrum separately.

* `ALP64_refit` and `CDSL_refit` start with the two archived partitions. Both use the same rank-three LR-ALPCAH bases from [the projector comparison](../experiments/spectra.jl), computed with 1,000 alternating updates. The projection rule assigns each training spectrum and each independent query. The original reference-template distances are checked after prediction. The test templates never enter the predictors.
* `CDSL` applies Nyström extension to the fixed training graph. Reconstructing that graph uses only the 800 training rows. The code checks input signatures, feature scales and agreement with every archived training partition. No class or instrument information enters the fit.
* Fit a label permutation to each predictor's 800 training assignments. Transfer that permutation to the panel, including errors above 50% if a predictor reverses more than half the labels. The test labels are used only to score the results. `train_map` lists the cluster ID matched to each class, in class order. A leading `p` protects the hex label strings in the CSV files.
* [Paired intervals](../tables/quasar_transfer.csv) resample the 50 training draws and independently resample 200 panel entries with replacement in each class. Each replicate shares the draw and object indices across methods. We use the 2.5th and 97.5th percentiles of 20,000 differences with seed 31842001. The repeated decisions describe a single survey panel.

**Indian Pines.** Table 3(b) holds out 7,749 pixels from each 2,500-pixel fit and fixes the label permutation on training pixels. The two LR-ALPCAH rows use ten updates, following the original scene protocol. A second calculation on [the very same predictions](../results/partitions.csv) removes any test pixel with a horizontal, vertical or diagonal training neighbor. The ground-truth image is reconstructed from panel 1 of [the plotted data](../figures/matlab/data/pines_runs.csv). No coordinates enter the fit. The resulting intervals quantify variation across ten random splits of this scene.

[Predictions on the quasar panel](../analysis/heldout_qso.csv) · [Indian Pines by split](../tables/pines_heldout_splits.csv) · [Paired pixel results](../tables/pines_transfer.csv)

## Reproduction

Install the experiment dependencies in the [reproduction guide](reproduction.md). The first two commands use saved results and the included image mask. The last three commands regenerate the new records from the original partitions and cached inputs. Run them from the repository root.

```bash
python tools/paired_evidence.py
python reproduce.py tables
python tools/score_stability.py --out outputs/check/analysis/score_stability.csv
python experiments/heldout_qso.py --cache cache --workers 4 --out outputs/check/analysis/heldout_qso.csv
python tools/paired_evidence.py --analysis outputs/check/analysis --dest outputs/check/tables
```

The two replay commands require the Python experiment stack. The quasar command also uses the frozen Julia project, both spectral archives and the unmodified upstream routines. With the original Linux environment, the replay verifies all 100 training partitions and 200 refitted subspace errors. Use `--field-work` to compare against the intermediate directory from the same full run when available.

A fresh `python reproduce.py full` builds its own `analysis/` folder beside `results/`. When supplying `--results` to the table builder, keep the paired analysis records beside that folder. The 33 files from the original benchmark and their checksums remain intact. The two prediction and stability records have their own [manifest](../analysis/SHA256SUMS).
