# ENMG 616 Product Recommendation

This repository contains an experimental product recommendation system built
around hybrid matrix factorization. This guide describes the checked-in
implementation and the saved result layout; it distinguishes working commands
from experiments whose current scripts are incomplete.

## 1. Project Overview

The project ranks products for users from historical reviews and product text.
For user \(u\) and product \(i\), the model combines a user vector \(p_u\), an
ordinary-product interaction vector \(q_i\), a learned text projection \(Wz_i\),
and an item bias \(b_i\):

\[
s(u,i)=p_u^\mathsf{T}(q_i+Wz_i)+b_i.
\]

Cold-start products have no learned \(q_i\) or \(b_i\); their score uses the
projected text features. Training minimizes a regularized pairwise logistic
loss over positive-versus-comparison triplets.

| Method | Implementation |
| --- | --- |
| SGD | Mini-batch stochastic gradient descent, with optional experimental line searches in the SGD package. |
| SAM | Computes a sharpness perturbation from each mini-batch, then applies the perturbed gradient to the original parameters. |
| SALR | Uses local ascent/descent sharpness probes to adapt the mini-batch learning rate relative to historical median sharpness. |
| BCD | Alternates full-training-triplet solves for user factors `P` and the coupled product/text/bias block `Q/W/b`; supports GD, Armijo and damped Newton. |

## 2. Repository Structure

The following is the current layout, not a proposed target architecture:

```text
recommendation_system/
├── configs/                         # YAML settings and SGD sweep grids
├── data/                            # Downloaded inputs; ignored by Git
├── experiments/
│   ├── sam/                         # SAM decay and regularization experiments
│   └── sgd/                         # SGD training and sweep entry points
├── figures/                         # Existing generated plots
├── results/                         # Existing and future run outputs; ignored by Git
├── src/recommendation_system/
│   ├── data.py                      # Dataset loading; test relevance is opt-in
│   ├── evaluation.py                # Ranking metrics, baselines, selected-model evaluation
│   ├── experiments.py               # Initialization, monitoring and validation checkpoint selection
│   ├── model.py / objective.py      # Hybrid scores, pairwise loss and derivatives
│   ├── optimizer.py                 # Shared optimizer and counted-work interfaces
│   ├── sam.py                       # SAM implementation
│   ├── sgd/                         # SGD and line-search implementations
│   ├── optimizers/SALR/             # SALR implementation
│   ├── optimizers/BCD/              # BCD implementation and legacy factories
│   ├── tuning/configurations.py     # Optimizer registry and shared settings
│   ├── tuning/analyze_regularization.py
│   ├── tune.py                      # SALR/BCD and common-regularization tuning CLI
│   ├── train.py                     # Unified final-training CLI
│   ├── plots.py                     # Tuning, final-training and evaluation plots
│   ├── ordinary_recommendation.py   # Legacy BCD-demo recommendations
│   └── cold_start_recommendation.py # Legacy BCD-demo cold-start recommendations
├── tests/                           # Unit and integration tests
├── Makefile                         # POSIX Make helpers, including SGD sweep targets
└── pyproject.toml                   # Package metadata and dependencies
```

There is no checked-in shared `evaluate_training.py` under `experiments/`.
The SGD and SAM experiment scripts currently import it, so those scripts fail
at startup in this checkout; see [Hyperparameter Tuning](#7-hyperparameter-tuning).

## 3. Installation and Setup

Python 3.10 or later is required. From the repository root in Windows
PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The project dependencies, including pytest, are declared in `pyproject.toml`.
If script execution policy prevents activating the environment, call
`.\.venv\Scripts\python.exe` instead of `python` in the commands below.

Download and unpack the course data using PowerShell:

```powershell
$archive = Join-Path $env:TEMP 'recommendation-system-data.zip'
$staging = Join-Path $env:TEMP ('recommendation-system-data-' + [guid]::NewGuid())
Invoke-WebRequest `
  -Uri 'https://github.com/maya-fakih/recommendation_system/releases/download/course-data-v1/data.zip' `
  -OutFile $archive
Expand-Archive -Path $archive -DestinationPath $staging
New-Item -ItemType Directory -Force data | Out-Null
$files = @(
  'validation.csv', 'products.csv', 'train_triplets.csv',
  'validation_triplets.csv', 'test.csv', 'train.csv',
  'evaluation.csv', 'product_features.npz'
)
foreach ($file in $files) {
  Copy-Item (Join-Path $staging "data\$file") (Join-Path 'data' $file)
}
```

The archive and `Makefile` identify the expected eight files. Do not commit the
downloaded data. On systems with Make, curl and unzip, `make install` and
`make setup_data` are the corresponding repository helpers; the Makefile uses
POSIX shell and a `bin/python` virtual-environment path, so the PowerShell
commands above are the Windows-native alternative.

## 4. Verification and Tests

With the environment active and data installed, run either test runner:

```powershell
python -m pytest -q
python -m unittest discover -s tests -v
```

Some tests load the training and validation portions of the dataset. The
Hessian verification module also runs numerical checks when imported. Training
and tuning use `load_data(..., include_test=False)`; only final evaluation
explicitly loads test relevance.

## 5. Initial Recommendation Baselines

The baseline evaluator compares:

* **Popularity:** ranks ordinary products by positive training-review count.
* **Random:** averages randomly ordered ordinary catalogs (default 1,000 repeats,
  seed 616).
* **Description similarity:** scores cold-validation products by cosine
  similarity to each user's mean positive-review text vector.

Run all baselines, or an individual method:

```powershell
python -m recommendation_system.evaluation --mode baseline
python -m recommendation_system.evaluation --mode baseline --baseline popularity
python -m recommendation_system.evaluation --mode baseline --baseline random
python -m recommendation_system.evaluation --mode baseline --baseline description
```

Add `--user 12` to print recommendations for just customer 12; omit it to print
all customers. Add `--seed 616` to change the random baseline seed. Validation
CSV files are written to `results/baselines/` (`popularity_validation.csv`,
`random_validation.csv`, `random_stability.csv`, and
`description_validation.csv`). A timestamped text report is also written in
`results/`. Existing baseline outputs are present in this checkout.

Next, review the validation baseline CSVs and plots before comparing tuned
models. The baseline outputs are also regenerated as part of selected-model
final evaluation, for both validation and test splits.

## 6. Regularization Tuning

The common grid contains 49 \((\lambda_f,\lambda_w)\) pairs formed from
`1e-4`, `2e-4`, `5e-4`, `1e-3`, `2e-3`, `5e-3` and `1e-2`. Each optimizer/pair
run uses seed 616 and a budget of 200 gradient-equivalent full-data passes.
This is a one-seed screening experiment, not a three-seed final comparison.
Tuning loads training and validation data only.

Run one optimizer or all four:

```powershell
python -m recommendation_system.tune --optimizer SGD --stage regularization --output results\regularization\sgd_grid
python -m recommendation_system.tune --optimizer SAM --stage regularization --output results\regularization\sam_grid
python -m recommendation_system.tune --optimizer SALR --stage regularization --output results\regularization\salr_grid
python -m recommendation_system.tune --optimizer BCD --stage regularization --output results\regularization\bcd_grid
python -m recommendation_system.tune --optimizer all --stage regularization --output results\regularization\common_all
```

The all-optimizer run is the intended route to a common selection. It evaluates
each pair with all four methods. Do not use the same nonempty output directory
for a fresh run. To continue an interrupted run, pass its original output path
and `--resume`:

```powershell
python -m recommendation_system.tune --optimizer all --stage regularization --output results\regularization\common_all --resume
```

Resume reads the source and writes a new sibling directory named
`common_all_resume_<id>`; subsequent resumes must use that continuation path.
Do not resume an actively changing run.

Analyze one combined results directory:

```powershell
python -m recommendation_system.tuning.analyze_regularization --input results\regularization\common_all --output results\regularization\common_all_analysis
```

The analyzer writes `configuration_summary.csv`, either
`selected_pair.json` or `provisional_best_pair.json`, and optimizer/common
heatmaps under `plots/`. A pair is complete only when every optimizer active
in the supplied inputs succeeded for that pair at seed 616. The selection
maximizes mean ordinary-validation NDCG@10, then prefers lower validation loss.
It is **official** only if the complete input includes SGD, SAM, SALR and BCD;
otherwise it is provisional. The analyzer rejects duplicate optimizer/pair/seed
records, so do not pass overlapping result directories.

Previously saved directories include several optimizer-specific and partial
regularization searches under `results/regularization/`. A partial or
single-optimizer result cannot establish an official common pair. Once the
analysis produces `selected_pair.json`, use it as the regularization input for
official SALR/BCD tuning where requested. Then inspect the heatmaps and proceed
to hyperparameter tuning.

## 7. Hyperparameter Tuning

### SGD

The checked-in SGD sweep definitions are:

* `configs/sgd_experiments.yaml`: rates `0.01`, `0.03`, `0.1`, `0.3`, `1.0`,
  200 epochs, regularization `(0.001, 0.001)`.
* `configs/sgd_experiments_v2.yaml`: rates `1`, `2`, `3`, plus minibatch,
  full and sampled line-search comparisons; up to 1,000 epochs with gradient
  tolerance `1e-4`.

The intended sweep commands are:

```powershell
python -m experiments.sgd.sweep
python -m experiments.sgd.sweep --sweep configs/sgd_experiments_v2.yaml --results results/sgd/sweep_v2
```

The first writes under `results/sgd/sweep`; the second under
`results/sgd/sweep_v2`. Runs save JSON histories and selected `.npz` parameters
under each configuration's `training_data/`, plus per-seed plots and
`summary.json`. The sweep script recognizes completed matching runs if it is
rerun with unchanged configuration; it does not expose a `--resume` flag.
Inspect `summary.json` and compare `mean_ndcg` (and each run's selected
checkpoint) to choose a candidate. The existing selected SGD candidate uses
learning rate 2.

**Current limitation:** both the checked-in SGD sweep and training modules
import `evaluate_training`, which is absent from this repository. In this
checkout, the commands above terminate with `ModuleNotFoundError` before
training. The unified `recommendation_system.tune` CLI also has no SGD
hyperparameter strategy; `--stage hyperparameters` for SGD reports that no
strategy is registered. SGD regularization screening is available separately
through Section 6. The selected candidate values below are included for final
training, but the missing SGD sweep dependency must be restored before
reproducing the SGD search locally.

### SAM

`experiments/sam/decay.py` compares a constant-rate control with delayed
exponential learning-rate decay, using learning rate 2, radius 1, 100 epochs
by default, and seeds 616, 617 and 618. It tests decay starts 40 or 50 and
factors 0.99, 0.98 or 0.95. Its default output is `local_results/sam/decay`;
pass a new empty directory to `--output` to keep runs separate:

```powershell
python -m experiments.sam.decay --data data --output results\sam\decay
```

It records per-run histories and parameters, `runs.csv` and a schedule-ranked
`summary.json`. The script refuses a nonempty output directory and has no
resume option. The selected candidate used for final training is learning rate
2, radius 1, decay start 50, factor 0.99 and 100 epochs.

`experiments/sam/regularization.py` is a separate five-pair regularization
screen (three seeds, default 100 epochs, learning rate 2 and radius 0.05).
Its command is:

```powershell
python -m experiments.sam.regularization --data data --output results\sam\regularization
```

It writes per-run histories and parameters plus `summary.json`; it will reject
an output containing earlier runs and has no resume option. This experiment's
radius and regularization settings are not the final candidate settings.

**Current limitation:** both SAM scripts also import the absent
`evaluate_training` module and therefore fail at startup in this checkout.
SAM is registered for common regularization screening, but no SAM
hyperparameter tuner is registered with `recommendation_system.tune`. The
selected schedule candidate is available from the `sam-results` report branch;
the checked-in decay experiment has not been made self-contained.

### SALR

The unified tuner supports stages in this order:

1. `learning-rate`
2. `probe-step`
3. `probe-count`
4. `probe-frequency`
5. `refinement`
6. `boundary`

The search includes rates `0.1`, `1`, `5`, `10`, `20`, `50`; probe steps
`0.001`, `0.005`, `0.01`, `0.05`; counts `1`, `3`, `5`; and intervals `1`,
`2`, `5`, `10`, followed by local refinement/boundary checks. Each
configuration uses seeds 616, 617 and 618, 500 maximum epochs, no fixed
gradient-work budget, and validation early stopping after at least 200
gradient-equivalent passes with patience 100 passes.

Run all stages with the explicit provisional pair:

```powershell
python -m recommendation_system.tune --optimizer SALR --stage hyperparameters --provisional --output results\salr_tuning_provisional_new
```

Or, after the common-pair analysis is official, supply its file:

```powershell
python -m recommendation_system.tune --optimizer SALR --stage hyperparameters --regularization results\regularization\common_all_analysis\selected_pair.json --output results\salr_tuning_official
```

The standalone `probe-count` experiment is intentionally provisional and fixes
rate 20, probe step 0.01, interval 2, counts `(1,1)`, `(3,3)`, `(5,5)`, and
regularization `(0.001, 0.002)`. For example:

```powershell
python -m recommendation_system.tune --optimizer SALR --stage probe-count --provisional --output results\salr_probe_count
```

The default SALR tuning output is `results/salr_tuning`; provisional defaults
to `results/salr_tuning_provisional`. Each run writes an `all_runs.csv` and
`all_runs.json`, configuration summary, `best_configuration.json`, tuning cost,
per-run histories/parameters, stage plans and stage plots. The best
configuration is ranked by mean ordinary-validation NDCG@10 across the three
seeds, with validation loss as tie-breaker. Inspect the root summary and
`best_configuration.json` before using its candidate in final training.

To resume, pass the same output path and `--resume`:

```powershell
python -m recommendation_system.tune --optimizer SALR --stage hyperparameters --provisional --output results\salr_tuning_provisional_new --resume
```

The continuation is written to a new sibling path printed by the command; use
that path on the next resume. Individual later stages require saved stage plans
or completed prerequisite stages. Do not change settings while resuming or
resume a running directory.

### BCD

The unified BCD tuner proceeds through `coarse`, `refinement`, two rounds of
`boundary`, `asymmetric`, `sensitivity`, then `asymmetric-refinement`. The
coarse grid covers:

| Solver | Step values | Inner iterations |
| --- | --- | --- |
| GD | `0.1, 1, 10, 50, 100, 200, 500` | `1, 3, 5, 10, 20` |
| Armijo | `1, 10, 50, 100, 200, 500` | `1, 3, 5, 10, 20` |
| Newton | `0.1, 0.25, 0.5, 0.75, 1` | `1, 3, 5, 10` |

Later stages refine step and iteration settings, test asymmetric `P` and
`Q/W/b` settings, and vary tolerances, line-search and conjugate-gradient
parameters. The tuner uses at most 1,000 sweeps, a minimum of 50
gradient-equivalent passes, validation patience of 50 passes, and objective
stabilization over 20 passes at tolerance `1e-6`.

Run the complete search with the current provisional regularization result:

```powershell
python -m recommendation_system.tune --optimizer BCD --stage hyperparameters --output results\bcd_tuning_v2_reproduction --regularization results\regularization\extended_grid_analysis\provisional_best_pair.json
```

The default output is `results/bcd_tuning_v2`. A completed search writes
`best_configuration.json`, `configuration_summary.csv`, `all_runs.csv`,
search configuration/history, tuning cost, per-configuration/per-seed histories
and sensitivity plots. `best_configuration.json` contains the solver and
separate block settings; the file is written only after at least one eligible
three-seed configuration is found. Its `provisional` flag reflects the search
stage, solver coverage and regularization status.

If a BCD search was interrupted, first ensure its process is no longer active,
then resume the exact source directory:

```powershell
python -m recommendation_system.tune --optimizer BCD --stage hyperparameters --output results\bcd_tuning_v2 --resume
```

Resume writes a new sibling continuation; use its printed directory for a
subsequent resume. A nonempty output cannot be used for a fresh run. Existing
`results/bcd_tuning_v2/` currently contains run tables and histories but no
`best_configuration.json`; therefore it cannot yet drive final BCD training.

## 8. Tuning Results and Plots

SALR tuning exports run tables (`all_runs.csv` and `all_runs.json`), stage
plans, configuration summaries, selected configuration JSON, tuning-cost
metadata, histories, selected `.npz` parameters and stage plots. BCD writes
analogous run/configuration summaries, saved block histories, selected
configuration JSON, tuning cost and inner-solver sensitivity plots. The common
regularization runner writes `configurations.json`, `all_runs.csv`,
`tuning_cost.json`, per-run histories and selected parameters; the separate
analyzer writes a configuration summary, selected/provisional pair JSON and
heatmaps.

Generate tuning heatmaps, available hyperparameter sensitivity plots and
archived convergence plots:

```powershell
python -m recommendation_system.plots --stage tuning
```

The default inputs are `results/`; output goes to `figures/regularization/`,
`figures/sensitivity/` and `figures/archived/`. It scans saved CSV/JSON files,
skips smoke directories for archived runs, and writes PNGs. It does not train
or tune models. Inspect generated figures alongside their CSV/JSON summaries;
then proceed to final training using the selected candidate configurations.

To see all supported plot paths and overrides:

```powershell
python -m recommendation_system.plots --help
```

## 9. Final Training

The final-training CLI uses:

| Setting | Value |
| --- | --- |
| Regularization | \(\lambda_f=\lambda_w=0.001\) |
| Latent dimension | 32 |
| Seeds | 616, 617, 618 |
| Stochastic batch size | 256 (BCD uses full training data per block solve) |
| Checkpoint monitoring | Every 5,436 triplet-gradient evaluations, at the next accepted update |
| Selection | Highest ordinary-validation NDCG@10; earliest checkpoint on ties |

The selected hyperparameters are candidates under the common regularization
pair; SGD/SAM/SALR/BCD searches included different regularization settings.
Current candidates:

| Method | Candidate and stopping |
| --- | --- |
| SGD | Learning rate 2, plain mini-batch SGD, full-gradient tolerance `1e-4`, gradient-work limit 10,872,000. |
| SAM | Learning rate 2, radius 1, 100 epochs, decay starts at epoch 50 with factor `0.99`; configured gradient-work limit 1,087,200. |
| SALR | Rate 20, probe step `0.01`, 3 ascent and 3 descent steps, probe interval 5; maximum 500 epochs, minimum 200 passes and validation patience 100 passes; no fixed work budget. |
| BCD | Solver and block settings loaded from completed v2 `best_configuration.json`; maximum 1,000 sweeps, minimum/patience 50 passes, stabilization window 20 passes and tolerance `1e-6`. |

Run one optimizer or all four:

```powershell
python -m recommendation_system.train --optimizer SGD
python -m recommendation_system.train --optimizer SAM
python -m recommendation_system.train --optimizer SALR
python -m recommendation_system.train --optimizer BCD
python -m recommendation_system.train --optimizer all
```

BCD and `all` require a completed eligible v2 selection containing three
successful seed runs. The current `results/bcd_tuning_v2/best_configuration.json`
is absent. After the BCD tuning run produces it, the default command will load
it. To specify another valid selection:

```powershell
python -m recommendation_system.train --optimizer BCD --bcd-configuration "path\to\best_configuration.json"
```

The CLI validates the BCD configuration before loading data. It loads training
and validation data only (`include_test=False`); no evaluation test labels are
used. Each invocation creates a unique execution directory under
`results/final_training/executions/final_training/`, with `execution.json`,
method/seed directories, full JSON histories, selected `.npz` parameters,
checkpoint losses/metrics, gradient-work/time costs and optimizer diagnostics.
Inspect each run JSON's `success`, `failure`, `stopping_reason`, `checkpoints`
and `selected` fields before evaluation. Continue to comparative plots only
after all four methods have successful runs for all three seeds.

At the time this guide was checked, saved successful final-training histories
were present for SGD, SAM and SALR (all three seeds each). BCD final training
and final test evaluation had not been completed in the current result tree.

## 10. Training Results and Comparative Plots

Each checkpoint records cumulative triplet-gradient work, update counts,
training and validation pairwise loss, regularization penalty, ordinary
validation Recall@10/NDCG@10, elapsed time and training time excluding
monitoring. The selected record additionally exposes the validation-to-training
loss generalization gap. Per-run JSON records the final stopping reason and
total work/runtime. SALR histories retain applied learning rates and probe
diagnostics; BCD includes accepted block solves and, for Newton, Hessian/HVP
accounting. BCD gradient work is not an SGD epoch count. SGD and SAM checkpoint
records include their actual training data passes.

Generate Section 10 comparative plots after all four methods have successful
histories for seeds 616, 617 and 618 with regularization `(0.001, 0.001)`:

```powershell
python -m recommendation_system.plots --stage 10
```

Plots are written to `figures/section10/`, including training and validation
loss versus gradient work, validation NDCG@10 versus gradient work and elapsed
time, generalization gap, selected/total metric comparisons, and SALR applied
learning rate with valid/invalid probe markers. The plotter requires exactly
one complete successful run for each optimizer and seed; otherwise it reports
that Section 10 was skipped. It does not generate plots for incomplete runs.

## 11. Final Evaluation

Final evaluation loads the saved selected `.npz` files and explicitly opts in
to test relevance. It evaluates ordinary and cold-start validation/test
metrics, and adds popularity and random baselines for ordinary products plus
description-similarity for cold products. **Never use test data or test metrics
to tune regularization, hyperparameters, stopping, or checkpoint selection.**
Use validation for all those decisions; run test evaluation once model
selection is finished.

The evaluator requires one selected model for each of seeds 616, 617 and 618
per method. This PowerShell snippet locates the newest successful saved run
for each method/seed, builds the repeated `--model METHOD SEED PATH` options,
and runs evaluation:

```powershell
$trainingRoot = 'results\final_training\executions\final_training'
$output = 'results\final_evaluation'
if ((Test-Path $output) -and (Get-ChildItem $output -Force)) {
  throw "Choose a new, empty evaluation output directory: $output"
}
$evalArgs = @('-m', 'recommendation_system.evaluation', '--mode', 'selected',
              '--output', $output)
foreach ($method in @('SGD', 'SAM', 'SALR', 'BCD')) {
  foreach ($seed in @(616, 617, 618)) {
    $stem = "$($method.ToLower())-$seed"
    $candidates = foreach ($historyPath in Get-ChildItem $trainingRoot -Recurse -File -Filter "$stem.json") {
      $history = Get-Content $historyPath.FullName -Raw | ConvertFrom-Json
      $modelPath = [System.IO.Path]::ChangeExtension($historyPath.FullName, '.npz')
      if ($history.success -and $history.selected -and (Test-Path $modelPath)) {
        [PSCustomObject]@{ Model = $modelPath; Modified = $historyPath.LastWriteTime }
      }
    }
    $chosen = $candidates | Sort-Object Modified -Descending | Select-Object -First 1
    if (-not $chosen) { throw "No successful selected model found for $method seed $seed" }
    $evalArgs += @('--model', $method, [string]$seed, $chosen.Model)
  }
}
& python @evalArgs
```

The command writes `evaluation.csv` and `evaluation_summary.csv` in
`results/final_evaluation/`. It refuses a nonempty output directory. Generate
Section 11 validation/test Recall@10 and NDCG@10 comparisons with:

```powershell
python -m recommendation_system.plots --stage 11 --evaluation results\final_evaluation\evaluation.csv
```

Section 11 PNGs are written to `figures/section11/`. The evaluator reports the
baseline metrics alongside the selected models; the plotter requires three
seed records for trained methods and one record per baseline.

## 12. Product Recommendations

The checked-in ordinary and cold-start recommendation commands are **legacy
BCD-demo tools**. They load the latest BCD model from
`results/bcd_demo/<solver>/` (or its legacy `trained_parameters.npz`) and do
not load models from `results/final_training/`. No unified recommendation CLI
for the final SGD/SAM/SALR/BCD selected files is currently implemented.

For the legacy BCD demo models:

```powershell
python -m recommendation_system.ordinary_recommendation
python -m recommendation_system.cold_start_recommendation
```

Both default to all customers and all three BCD solvers (`gd`, `armijo`,
`newton`). Add `--user 12` for one customer, or `--solver armijo` (also `gd`,
`newton`, or `all`) to choose solver(s). Each command prints product
recommendations and writes a uniquely named text report under `results/`.
These commands will fail if their legacy BCD-demo parameter files are absent.

For current final selected models, Section 11's evaluator is implemented, but
recommendation generation directly from those `.npz` files is not. Do not
mistake `python -m recommendation_system.evaluation --mode bcd` for unified
final evaluation: that mode also loads legacy `results/bcd_demo/` models.

## 13. Reproducibility, Team Contributions and References

* The shared experiment runner initializes from a reproducible seed and uses
  independent initialization and shuffle random streams. Final runs use seeds
  616, 617 and 618.
* Tuning and final training use ordinary validation only for checkpoint and
  configuration selection. Final evaluation is the only workflow that loads
  test relevance.
* Save the execution JSON, selected configuration, per-run histories,
  diagnostics and selected parameter arrays together. Tuning `--resume` writes
  to a new sibling directory; preserve the source directory and its manifest.
* The project data archive is published at
  [course-data-v1](https://github.com/maya-fakih/recommendation_system/releases/tag/course-data-v1).

| Contributor | Assigned optimizer work |
| --- | --- |
| Maya | Mini-batch SGD and SAM |
| Layla | SALR and BCD |

### References

* Foret et al., [Sharpness-Aware Minimization for Efficiently Improving Generalization](https://arxiv.org/abs/2010.01412).
* Yue, Nouiehed and Al Kontar, [SALR: Sharpness-Aware Learning Rate Scheduler for Improved Generalization](https://arxiv.org/abs/2011.05348).
* Google Research, [SAM reference implementation](https://github.com/google-research/sam).
* Goodfellow et al., [Deep Learning, Chapter 8: Optimization for Training Deep Models](https://www.deeplearningbook.org/contents/optimization.html) (SGD background).
