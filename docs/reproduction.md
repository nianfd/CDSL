# Reproduction guide

Start in the root of this repository. The short route starts from the saved trial records. The full route refits the models from their inputs. New results go under `outputs/` by default. The [equation index](equations.md) connects the two routes to the estimators and tables.

## Check the headline results

With Python 3.11 or later, run the following from the project root. These commands read the six named CSV files after verifying their SHA-256 digests. They use the Python standard library, make no network requests and write no files.

```bash
python reproduce.py summary
python reproduce.py summary --details
```

The [summary script](../tools/paper_summary.py) computes mean errors from the individual records. The detailed view prints the 40 partition differences and both mean squared errors for each of 12 sensing settings.

| Paper | Inputs under `results/` | Calculation |
|---|---|---|
| Table 1(a) | [Design](../results/landscape_cases.csv), [CDSL](../results/landscape.csv), [ALPCAHUS](../results/matched.csv) | Join the main runs by profile and seed. Use `ALP20` for the original input with cutoff 24 and 20 inner iterations. |
| Table 1(b) | [Design](../results/landscape_cases.csv), [paired partitions](../results/preprocess.csv) | Pair `ALP_B1_24` with `CDSL` from this same file. Verify the input and representation hashes, reference indices and sample counts. Average each method over 100 trials before comparing settings. |
| Table 3(a) | [Quasar queries](../analysis/heldout_qso.csv) | [Rebuild paired test intervals](transfer.md#reproduction) from the 50 training draws and one test panel. |
| Fig. 4 and Table 3(b) | [Measured data](../results/spectra.csv) | Pair `ALP64` and `CDSL` on 50 quasar draws per preprocessing rule. Use `training_mean` and `scope=all` with `ALP` and `CDSL` on ten Indian Pines splits. |
| Table 5 | [Recovery trials](../results/compression.csv) | For each profile, sensor and budget, average the two full-signal losses over the same 2,000 fits. Divide the difference of the means by the pooled mean (`single_class`). |

The two parts of Table 1 are evaluated within their respective runs. Both use the same 20 unequal-power designs per noise profile. For each trial the clustering error is 100 times the number of wrong assignments divided by the sample count. The reported gain is the difference **before rounding**. For example, the centered quasar comparison uses 8,505 and 3,234 mistakes across 50 draws of 800 spectra. Their difference is 13.1775 percentage points, reported as 13.18.

## 1. Install the analysis environment

The primary benchmark ran on 64-bit Linux with CPython 3.11.7. The projector checks, matched preprocessing comparisons, compressed-signal predictions and the seven selection files ran on 64-bit Windows with CPython 3.11.16. Both use the same pinned Python packages and Julia 1.10.10. Every paired comparison is run in one environment. Python is enough for the saved-result route. Use a virtual environment on a drive with space for the working arrays.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python reproduce.py demo
python reproduce.py recover
python reproduce.py test
python reproduce.py hashes
```

On Windows, replace the `source` line with `.\.venv\Scripts\Activate.ps1` in PowerShell or `.venv\Scripts\activate.bat` in Command Prompt. If shell activation is unavailable, invoke `.\.venv\Scripts\python.exe` in place of `python` in each subsequent command. The package itself can be installed with `python -m pip install .`. The pinned requirements include the extra packages used by the tests and the tabulation scripts.

The demo uses the first trial of the first unequal-power cell. Both input profiles give 12 references among 24 rows. The recovery demo keeps one trained model for both sensors and all three budgets. The unit tests exercise the variance identities, the graph, the spectral alignment inequality, the likelihood update, transfer to new observations, Gaussian conditioning, variance pooling, sensor nesting and evaluation. The hash check verifies all 33 result CSVs, including their names, offline.

## 2. Recreate the tables from saved runs

```bash
python reproduce.py tables
python tools/compare_outputs.py --tables-only
```

Inspect `outputs/tables/` and `outputs/paper_tables.txt`. The latter contains the six table environments, including the display precision, ties and rows excluded from unsupervised rankings. To compare these environments character for character with the manuscript source when available, use `python tools/paper_tables.py --tables outputs/tables --manuscript /path/to/signal_processing_v3.tex`. The per-class decomposition of the Indian Pines error also needs the public class map. After fetching it, run `python reproduce.py tables` again to generate that decomposition.

| Scientific question | Rebuilt table |
|---|---|
| How do methods compare across the primary grid? | [Method means](../tables/simulation_methods.csv) and [each cell](../tables/cell_errors.csv) | 
| How are the two group sizes and the two powers reflected in the paper? | [Printed column groups](../tables/size_comparisons.csv) and [errors by power](../tables/group_errors.csv) |
| How precise are the mean differences? | [Paired intervals and counts](../tables/paired_errors.csv) |
| Does the affinity cutoff affect the smallest sample size? | [Same starts at 6, 12 and 24 entries](../tables/cutoff_paired.csv) and [each cell](../tables/cutoff_cells.csv) |
| What changes when the reference set or estimator changes? | [Ablations](../tables/simulation_controls.csv), [reference diagnostics](../tables/reference_checks.csv), [ranking](../tables/initialization.csv) |
| Does projection improve set recovery? | [Controls and exact sets](../tables/selection_controls.csv) and [held-out spans and conditioning](../tables/projector_checks.csv) |
| How do the same input transformations affect both algorithms? | [Matched controls and paired differences](../tables/matched_preprocessing.csv) |
| Can the same class model predict a new signal? | [All sensors and budgets](../tables/recovery_methods.csv) and [individual noise conditions](../tables/recovery_cells.csv) |
| Does the predicted attenuation carry through the graph? | [Ranking bound](../tables/contrast_bounds.csv) and [fitted graph check](../tables/graph_alignment.csv) |
| What happens when the lower-power group grows? | [Count grid](../tables/quantity_cells.csv) and [paired summaries](../tables/quantity_paired.csv) |
| How sensitive are the results to the notebook configuration? | [Notebook grid](../tables/released_cells.csv), [paired means](../tables/released_pairs.csv) and [fixed pools](../tables/upstream_pairs.csv) |
| How do the measured spectra compare? | [Means and standard deviations](../tables/field_methods.csv) and [paired counts](../tables/field_pairs.csv) and [effect of scaling within each graph](../tables/metric_interaction.csv) |
| Which classes account for the scene error? | [Class contributions](../tables/pines_difference.csv), [per-class means](../tables/pines_class_means.csv) and [per-split scores](../tables/pines_classes.csv) |
| What changes with measured quality? | [Quasar draws](../tables/quasar_quality.csv) and [paired effects](../tables/quasar_quality_pairs.csv) |
| Do feature weights affect actual cross-class edges? | [Graph diagnostics](../tables/feature_geometry.csv) and [input-order checks](../tables/order_effects.csv) |
| How stable is selection and what does the graph certify? | [Score radii](../tables/selection_radius.csv) and [reference error bounds](../tables/reference_bound.csv) |
| How do intermediate powers affect both tasks? | [Table 6](../tables/noise_transition.csv), [paired differences](../tables/noise_transition_pairs.csv) and [rank-to-graph checks](../tables/ranking_graph.csv) |
| What is the simultaneous uncertainty in Table 5? | [All 72 ALPCAHUS comparisons](../tables/simultaneous_recovery.csv) |

To verify how often changing the reference partition changes both errors, run [the partition check](../tools/partition_transfer.py) with `python tools/partition_transfer.py`. It uses the included trial records and requires only Python. The [paired comparison](results.md#what-changes-when-the-partition-changes) defines the denominators and fit-level averages.

## 3. Check individual labels and source data

Download the two Julia source files and four measured-data inputs from the [pinned GitHub revision](../experiments/fetch.py). The fetcher tries GitHub’s raw-file and Contents endpoints for that commit. It checks each file against its recorded SHA-256 digest before saving. It also checks existing files and refuses to replace a mismatch.

```bash
python reproduce.py fetch
python reproduce.py check
python reproduce.py tables
python reproduce.py figdata
python tools/compare_outputs.py
```

The [output comparison](../tools/compare_outputs.py) checks the six printed tables at manuscript precision, including bold ties. It compares all 11 plotting CSVs in order at relative and absolute tolerance $10^{-10}$. For the illustrative graph the absolute tolerance is $10^{-8}$ and the edge set must match. The command exits with a nonzero status if any displayed table or plot input differs beyond these rules. For a fresh run, use `python tools/compare_outputs.py --run outputs/full` or substitute the directory containing the rebuilt `tables/` and `matlab/data/` folders.

`check` reconstructs the class and group labels from the seeds, checks the sample and method joins, rematches partitions, and checks the full and training-fixed label permutations. `tables` also verifies the contrast and rounding bounds. Both checks run in Python. The checks also verify the reference inputs, regenerated test signals, sensor digests, and the split between full and unobserved-coordinate errors. The optional byte checks below require the regenerated floating-point matrices to match the corresponding reference platform. BLAS, LAPACK and QR sign conventions can change those bytes and some labels. The archived file hashes are checked exactly on all platforms.

A message such as `local input byte differences` counts regenerated floating-point arrays that differ from the reference platform. A differing byte sequence need not change a label. The default route separately checks the stored labels, errors and pairing keys. Use the strict commands on the matching reference platform to require byte identity as well. A failed archive checksum always needs investigation.

```bash
# Linux reference platform
python tools/check_results.py --strict-inputs --only grid quantity field source
# Windows reference platform
python tools/check_results.py --strict-inputs --only controls
python tools/check_selection.py --strict-inputs --replay-mse
```

### Offline transfer

Run `python reproduce.py fetch` once on a connected machine, copy `cache/` intact and verify it on the compute host. Julia packages must also be installed on the compute host or made available through a compatible Julia depot.

```bash
python experiments/fetch.py --offline --cache ./cache
```

The Julia files belong in `cache/raw/` and the data in `cache/public/`. The class-centered Indian Pines control is reconstructed from `original_data.mat` and `truth.mat` and checked against a separate array digest. To download the optional precomputed `data.jld` as well, use `python experiments/fetch.py --data-only`. The primary comparison uses the training mean.

### Original published numbers

The following optional check reads the public ALPCAHUS error tensors. They are separate from the input files used for the paired fits.

```bash
python experiments/fetch.py --history-only
python tools/upstream_audit.py
```

## 4. Repeat all fits

The full benchmark runs on Linux. Install the [Python environment](#1-install-the-analysis-environment), run `python reproduce.py fetch` or [transfer the cache](#offline-transfer) and put Julia 1.10.10 on your path.

Use the [selection guide](selection.md) to run only the measured quality, variance sweep and order checks. The full command below also includes those checks.

Install the pinned Julia project first. The use of one Julia and one BLAS thread per worker is deliberate. Multiple workers process independent trials.

```bash
julia --project=experiments/julia -e 'using Pkg; Pkg.instantiate()'
python reproduce.py smoke --workers 2
python reproduce.py full --workers 4 --dry-run
python reproduce.py full --workers 4
python reproduce.py summary --results outputs/full/results --details
```

The smoke route tests the Julia and Python calls on a small set of both synthetic and measured inputs. It checks 18 result files. The additional `python reproduce.py selection-smoke` route checks the seven selection files. The archived study contains 33 primary result files and 42 derived tables. The full route executes every primary comparison, control and paired replay in sequence, including the two real-data conventions. It uses the CPU. Allow several hours or longer depending on the hardware, and reserve at least 25 GB for input copies and working files.

```text
outputs/
  smoke/   work and small validation outputs
  full/
    work/          trial inputs and sufficient statistics
    results/       newly fitted labels, metrics and SHA256SUMS
    tables/        new numerical summaries
    paper_tables.txt  six LaTeX environments
    matlab/data/   inputs for all six plots
```

Choose `--output /path/to/run` for a fresh run. The driver refuses to reuse a nonempty run directory. `--julia` accepts a Julia executable, `--project` a Julia project directory and `--cache` an input cache. Put `--dry-run` on the action to list the exact stage commands. All paths can include spaces when quoted.

Use `--results` whenever you want to read a new run. Omitting it selects the archived trials. These commands recalculate all summaries from the newly fitted CSVs without starting the fits again.

```bash
python reproduce.py hashes --results outputs/full/results
python reproduce.py check --results outputs/full/results
python reproduce.py tables --results outputs/full/results --output outputs/rebuilt
python reproduce.py figdata --results outputs/full/results --output outputs/rebuilt
python tools/partition_transfer.py --results outputs/full/results
```

Each completed run records its own file digests. They detect subsequent file changes. Runtime columns, numerical libraries and class permutations can prevent byte equality with the archive. The primary paired inputs are allocated before fitting. Python and Julia each check the sample matrices. Random seeds, centering, algorithm budgets and differences between the article and the source notebooks are documented in the [protocol](protocol.md). Use the paired metrics to compare independent runs.

### Numerical differences across platforms

Use `python reproduce.py check --results outputs/full/results` to verify the internal consistency of one run. To compare the printed tables and plot inputs with the release, use `python tools/compare_outputs.py --run outputs/full`. This stricter check returns a nonzero exit status when the table text changes or a plot input exceeds its tolerance.

In a Linux-only rerun, the mean reductions in Table 1(b) were 3.98 and 3.45 percentage points, compared with 4.03 and 3.46 in the Windows archive. CDSL had lower mean error in the same 40 settings. In Table 5 all 72 simultaneous lower bounds on the paired MSE differences remained positive. The single-platform run matched the 11 figure inputs within tolerance. Tables 1, 4, 5 and 6 had some different printed entries. Follow the platform split below for matching the original records.

In the [Table 6 sweep](../tables/noise_transition.csv), all 7,000 CDSL label vectors agreed. The largest change in a control method's mean clustering error over the 14 rows was below 0.058 percentage points. Matching labels need not give identical bases. At seed 34600061 (anisotropic noise, power ratio 5), one of the two reference classes had two samples for a rank-three fit. The eigensolver supplies the remaining direction as described before Eq. (12). Its choice can vary between platforms and affect recovery.

### Reference platform split

A full run on one machine suffices for an independent replication. To follow the original numerical environments, keep the Linux `outputs/full/results` directory intact. On Windows, after the same installation and fetch steps, run

```bash
python reproduce.py controls --workers 4
python reproduce.py selection --workers 4
```

Copy the three finished result directories, including their manifests, to the paths below on one machine. The [assembly tool](../tools/trial_archive.py) checks every file and uses fixed blocks of trials.

| Source directory | CSVs used | Coverage |
|---|---:|---|
| `outputs/full/results` | 21 | Main grid, published settings, measured data, baseline budgets and ablations |
| `outputs/controls/results` | 5 | Residual projectors, matched graph inputs and Table 5 recovery |
| `outputs/selection/results` | 7 | Quasar quality, order, feature geometry, score stability and Table 6 |

```bash
python tools/trial_archive.py combine --full outputs/full/results --controls outputs/controls/results --selection outputs/selection/results --dest outputs/combined/results
python reproduce.py check --results outputs/combined/results
python reproduce.py summary --results outputs/combined/results
python reproduce.py tables --results outputs/combined/results --output outputs/combined
python reproduce.py figdata --results outputs/combined/results --output outputs/combined
python tools/compare_outputs.py --run outputs/combined
```

The combined output goes to a new directory. The assembly step copies all records in each block and keeps the source directories unchanged. The printed tables use the corresponding paired runs, including separate CDSL estimates for panels (a) and (b) of Table 1.

### Compare every trial with the archive

A checksum verifies a file against its own manifest. To compare a complete rerun with the release, run

```bash
python tools/trial_archive.py compare --results outputs/combined/results
```

This optional check verifies both manifests and compares 386,556 rows in 33 files. It ignores row order and the `seconds` column. Repeated rows keep their multiplicity. All other fields, including labels, input digests and the full decimal representation of each error, must match. To check just the five control files or the seven selection files, use `--group controls` or `--group selection` with the corresponding results directory. Use the [printed table and figure check](../tools/compare_outputs.py) when the question concerns the precision used in the paper.

## 5. Generate and edit the figures

Use the [MATLAB guide](../figures/README.md). To redraw the reference figures, no downloads or Python runs are needed. To redraw the data regenerated in step 3 or 4, run the following in MATLAB from the repository root.

```matlab
addpath(fullfile(pwd,'figures','matlab'))
make_figures(1:6,true,false,fullfile(pwd,'outputs','new_figures'), ...
             fullfile(pwd,'outputs','matlab','data'))
```

For new fits, replace the input directory with `fullfile(pwd,'outputs','full','matlab','data')`. The saved `.fig` files, MATLAB source, vector PDF and live-text SVG are all included for every figure.

On Windows with the pinned environment, regenerating the input CSVs changed the positive graph weights in the illustrative fit by at most $3.71\times10^{-9}$ and left the edge set unchanged. MATLAB R2012a produced byte-identical PDF and SVG files for all six figures from these recomputed inputs and from the archived inputs.
