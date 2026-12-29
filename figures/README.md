# Figures for CDSL subspace clustering and compressive recovery

The six editable MATLAB figures, the vector files used by the manuscript and their numerical inputs are grouped by figure number below. The inputs are small CSV files, so rebuilding the artwork does not require the original spectra or a repeat of the clustering study.

| Fig. | Content | MATLAB source | Editable | Publication | Preview |
| --- | --- | --- | --- | --- | --- |
| 1 | Contrast of pairs and assignments | [fig1_contrast.m](matlab/fig1_contrast.m) | [FIG](native/contrast.fig) · [SVG](figs/contrast.svg) | [PDF](figs/contrast.pdf) | [PNG](previews/contrast.png) |
| 2 | From a reference graph to all labels and fitted subspaces | [fig2_framework.m](matlab/fig2_framework.m) | [FIG](native/framework.fig) · [SVG](figs/framework.svg) | [PDF](figs/framework.pdf) | [PNG](previews/framework.png) |
| 3 | Paired comparison with ALPCAHUS | [fig3_landscape.m](matlab/fig3_landscape.m) | [FIG](native/landscape.fig) · [SVG](figs/landscape.svg) | [PDF](figs/landscape.pdf) | [PNG](previews/landscape.png) |
| 4 | Quasar spectra before and after centering | [fig4_quasars.m](matlab/fig4_quasars.m) | [FIG](native/quasars.fig) · [SVG](figs/quasars.svg) | [PDF](figs/quasars.pdf) | [PNG](previews/quasars.png) |
| 5 | Indian Pines label maps and clustering errors | [fig5_pines.m](matlab/fig5_pines.m) | [FIG](native/pines.fig) · [SVG](figs/pines.svg) | [PDF](figs/pines.pdf) | [PNG](previews/pines.png) |
| 6 | Recovery gains from keeping classes and noise powers distinct | [fig6_recovery.m](matlab/fig6_recovery.m) | [FIG](native/recovery.fig) · [SVG](figs/recovery.svg) | [PDF](figs/recovery.pdf) | [PNG](previews/recovery.png) |

## Rebuild and verify

Set the MATLAB working directory to [matlab](matlab). The publication build uses MATLAB R2012a on Windows. No additional toolbox, image file or TeX installation is needed.

```matlab
make_figures(1:6,true,false)
assert(verify_figures(true))
```

The first command saves native graphics under `out`. MATLAB reopens each saved figure to generate its PDF and SVG from the current object properties. The second command works in `out/verification`. It regenerates the vectors, compares both formats byte for byte with the references in [figs](figs), edits and reopens a temporary native copy and independently exports the distributed [FIG files](native). A different MATLAB release or changes to numeric formatting may change the bytes. Inspect any difference before replacing an original. The native FIG format itself contains session metadata.

## Edit a panel

```matlab
f = open_editable(2);
plotedit(f,'on')
% Select a label or line with MATLAB's property editor, then save a copy.
sp_save_figure(f,fullfile(pwd,'framework_edit.fig'))
sp_export_figure(f,fullfile(pwd,'framework_edit'))
```

`open_editable` prefers an existing version under `matlab/out`, then the archived native figure. To export a specific file directly, call `sp_export_figure(fullfile('..','native','framework.fig'),'framework_copy')`. The exporter supports the lines, patches, data axes and baseline-aligned text used here. Edit these objects in place. For a new panel, a changed axis layout, additional labels or new data, edit the associated drawing routine and rebuild. The page and object indices stored in FIG appdata determine export order.

## Numerical inputs

All [CSV files](matlab/data) have a header row. In the full code distribution, `tools/plot_data.py` regenerates them from trial records and the cached inputs. The individual figures read these files.

| Fig. | Input files |
| --- | --- |
| 1 | `angular.csv`, `angular_exact.csv`, `angular_diagonal.csv` |
| 2 | `reference.csv`, `profile.csv`, `graph.csv` |
| 3 | `heatmap.csv` |
| 4 | `quasar.csv` |
| 5 | `pines_runs.csv`, `pines_scores.csv` |
| 6 | [recovery.csv](matlab/data/recovery.csv) |

In Fig. 1(a), the two percentages at the variance ratio 75.75 are predictions from `angular_exact.csv`. The markers are independent Monte Carlo estimates. In Fig. 1(b), each multiplier divides the estimated-weight contrast by the equal-weight contrast at the same ratio, using the unrounded values.

In Fig. 2, the graph and its label strip are ordered by fitted cluster. The **Clustering output** strip displays all 24 assignments in order of increasing noise score. The first 12 entries correspond to the references. Both strips use the labels inferred in the same trial. The blue bars denote reference membership, independently of the colors that identify the two clusters. Panel (e) is a separate use of the fitted model.

In Fig. 3 the mean below each column uses the four variance ratios greater than one. The calculation uses the unrounded errors and gives each ratio equal weight. Boldface includes ties at the displayed precision.

In Fig. 5 the maps and labels refer to the first split. The corresponding table in the paper aggregates ten splits.

For Fig. 6, profile 1 denotes isotropic noise and 2 denotes anisotropic noise. Sensor 1 uses dense projections and 2 uses coordinate sampling. The column `m` counts readings. Contrast 1 pools the signal covariances and 2 pools the noise powers. Each bar shows the control MSE minus the CDSL MSE on identical data, averaged over 20 cells with 100 independent trials each. The last two columns are pointwise 95% Monte Carlo bounds. These effects come from separate comparisons and need not add up.

The two annotations at 64 sampled coordinates under anisotropic noise give the reductions relative to the two pooling controls. The bar vertices use the MSE axis units. This example reads the reduction for anisotropic noise, 64 measured coordinates and the pooled-class control.

```matlab
f = open_editable(6,false);
h = findall(f,'Type','patch','Tag','Gain 2 2 64 1');
v = get(h,'Vertices');
disp(max(v(:,2)))
close(f)
```

Pass a separate input directory as the fifth argument to try a new run without replacing the checked inputs.

```matlab
make_figures(1:6,true,false,fullfile(pwd,'rerun'),fullfile(pwd,'data'))
```

The [STIX font files and metrics](matlab/fonts) are included under their [license](matlab/fonts/LICENSE_STIX). The supplied PDF and SVG files embed the typefaces. PNG previews are for screen viewing.

### Quasar comparison in Fig. 4

Both panels use the same 50 draws, each with 400 observations from each redshift group. The thin interval is the range, the thick segment the interquartile range and the open marker the mean. The two panels use the same scale. The verification script reopens the FIG and checks the 24 means and 48 quartile endpoints against the underlying draws.
