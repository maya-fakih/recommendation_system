# Product recommendation

ENMG 616 project on hybrid matrix factorization for product recommendation.

## Setup

From the repository root, with Python 3.10+, Make, curl, and unzip installed:

```sh
make install
make setup_data
source ../recommendation-system-venv/bin/activate
python -m unittest discover -s tests -v
```

`make install` creates `../recommendation-system-venv` and installs the editable
package and dependencies declared in `pyproject.toml`. `make setup_data` downloads
the published `course-data-v1` archive and places its eight dataset files in
`data/`. Rerunning it refreshes those files.

## Training

See [TASKS.md](TASKS.md) for optimizer ownership and references. Build the shared
model from `load_data("data")`, construct a `PairwiseObjective`, then pass it and
an optimizer instance to `recommendation_system.experiments.run`. Use the same
seeds and gradient-work checkpoint interval when comparing optimizers.
Each run records the untrained model's losses and validation metrics at zero
gradient work. This baseline is informational and is not eligible for trained
checkpoint selection.

The unified final-training entry point supports each candidate or all four:

```powershell
python -m recommendation_system.train --optimizer SGD
python -m recommendation_system.train --optimizer SAM
python -m recommendation_system.train --optimizer SALR
python -m recommendation_system.train --optimizer BCD
python -m recommendation_system.train --optimizer all
```

These commands have not been run as part of this change. They use seeds 616,
617 and 618, 32 latent factors, regularization (0.001, 0.001), a 256-triplet
stochastic batch, and monitoring every 5436 triplet-gradient evaluations
(at the next accepted update). BCD uses full batches. The best trained
checkpoint is selected by ordinary-validation NDCG@10, with earliest ties.
Test labels are not used. Each invocation writes a unique directory under
`results/final_training/executions/final_training/`, containing per-seed
histories, selected parameters, timing, work and optimizer diagnostics.

SGD uses rate 2, full-gradient tolerance 0.0001 and a 10,872,000 triplet
gradient-work limit. SAM uses rate 2, radius 1, 100 epochs and a decay factor
of 0.99 beginning at epoch 50. SALR uses rate 20, step 0.01, 3 ascent and 3
descent steps, interval 5, up to 500 epochs and validation patience 100
gradient-equivalent passes after a minimum of 200. BCD uses the stopping
strategy described below. These are candidate settings: some were selected
under different regularization and require verification under the common pair.

BCD and `all` require a completed, eligible
`results/bcd_tuning_v2/best_configuration.json`; they stop before loading
data if it is missing or lacks three successful seed runs. A selection made
with provisional regularization remains a candidate. Use `--bcd-configuration PATH` to
specify another completed v2 selection. A currently running or incomplete
tuning search must not be used as a completed selection.

## Ordinary recommendations

After training the selected BCD models, run
`python -m recommendation_system.ordinary_recommendation` to print recommendations
for every customer with all three solvers. Use `--user 12` for one customer and
`--solver armijo` (or `gd` or `newton`) for a single trained model. Customers
without ordinary validation labels still receive recommendations. Each execution
also saves its output to a uniquely named `.txt` file in `results/`.

## Cold-start recommendations

Run `python -m recommendation_system.cold_start_recommendation` to recommend
cold-validation products for every customer using all three trained solvers.
Use `--user 12` for one customer or `--solver armijo` (or `gd` or `newton`) for
one solver. Customers without cold-validation labels still receive recommendations.
Each run saves a separate `.txt` report in `results/`.

## Recommendation baselines

Run `python -m recommendation_system.evaluation --mode baseline` to evaluate popularity,
random and cold-start description-similarity baselines. It displays popularity
and description recommendations for every customer; use `--user 12` for one.
Use `--baseline popularity`, `--baseline random`, or `--baseline description`
to run just one baseline. Aggregate validation metrics cover only users with
labels for the relevant task and are saved as CSV files in `results/baselines/`.
Each run also saves its complete output to a separate `.txt` report in `results/`.

## Sharpness-aware learning rate

`SALR` implements mini-batch SGD with the sharpness-aware learning-rate
schedule from [Yue et al.](https://arxiv.org/abs/2011.05348). For each probe,
it averages individually normalized per-triplet gradients for ascent and
descent, then scales the base rate by the measured sharpness divided by the
running median. Both probe directions and the SGD update use the same batch
and regularized objective.

```python
from recommendation_system.optimizers.SALR import SALR

optimizer = SALR(learning_rate=1.0, probe_step_size=0.01, max_epochs=10)
```

`ascent_steps`, `descent_steps` and `probe_interval` configure the probe.
Every probe gradient contributes to gradient work; applied learning rates and
sharpness are recorded in the training diagnostics. A negative sharpness
estimate or zero median is reported as a numerical failure rather than
silently substituting a learning rate.

A failed training run saves its failure details without a selected model.

Experiment runs retain structured checkpoint histories, selected parameters,
configuration and work/timing information; they do not create duplicate text
training reports. SALR's saved per-update diagnostics contain the applied rate,
probe status, sharpness and work needed for its learning-rate plot. BCD histories
record block solves and second-order costs; its gradient work is not an epoch
count. Existing result formats remain readable and resumable.

For final evaluation only, pass the already selected parameter files without
retraining (repeat `--model METHOD SEED PATH` for all three seeds of each
method):

```powershell
python -m recommendation_system.evaluation --mode selected --model SALR 616 <seed-616.npz> --model SALR 617 <seed-617.npz> --model SALR 618 <seed-618.npz> --output <new-evaluation-directory>
```

This explicitly loads test labels and reports ordinary and cold metrics,
including the appropriate baselines. Do not use its test results for selection.

## Tuning

The unified entry point runs hyperparameter stages for a single optimizer, or
the common regularization grid. It loads training and validation data only.
For example:

```powershell
# Start a full SALR search using the official common regularization pair.
python -m recommendation_system.tune --optimizer SALR --stage hyperparameters --output results\salr_tuning_new
# Continue the above experiment.
python -m recommendation_system.tune --optimizer SALR --stage hyperparameters --output results\salr_tuning_new --resume

# Start and continue a BCD search using a provisional pair.
python -m recommendation_system.tune --optimizer BCD --stage hyperparameters --lambda-f 0.001 --lambda-w 0.002 --output results\bcd_tuning_new
python -m recommendation_system.tune --optimizer BCD --stage hyperparameters --lambda-f 0.001 --lambda-w 0.002 --output results\bcd_tuning_new --resume

# Resume an individual SALR stage.
python -m recommendation_system.tune --optimizer SALR --stage probe-frequency --provisional --output results\salr_tuning_provisional --resume
```

Each `--resume` reads its source without modifying it, then writes a new sibling
directory named `<source>_resume_<id>`. The command prints its path. To resume
again, use that new path as `--output`; BCD follows its continuation lineage
to find older histories and selected parameters. No model arrays are copied.
The experimental settings, data fingerprints when available, and stage plans
must match. Never resume an actively changing experiment.

SALR stages are `learning-rate`, `probe-step`, `probe-count`,
`probe-frequency`, `refinement`, and `boundary`. A later individual stage
reuses its saved plan or requires completed prerequisite stages. Standalone
`probe-count` uses provisional regularization (0.001, 0.002), learning rate
20, probe step 0.01, interval 2, and counts 1, 3, 5 for seeds 616–618.
BCD stages are `coarse`, `refinement`, `boundary`, `asymmetric`, `sensitivity`,
and `asymmetric-refinement`. Its coarse stage jointly searches solver, step
size, and inner iterations; later stages require an eligible prior configuration.

`--stage regularization --optimizer SALR` (or `BCD`) runs that optimizer's
grid, and `--resume` continues it. SGD and SAM are registered for the common
regularization grid using their candidate settings.
The separate regularization analysis labels a pair provisional unless all four
optimizers are eligible.

The tuning methodologies intentionally differ: SALR hyperparameter tuning uses
500 maximum epochs, no fixed gradient budget, and validation patience of 100
gradient-equivalent passes after a minimum of 200. BCD uses a maximum of 1,000
sweeps, minimum and patience of 50 passes, and an additional objective
stabilization rule (20-pass window, tolerance 1e-6). The common regularization
grid instead uses seed 616 and a budget of 200 gradient-equivalent passes.
These settings are not interchangeable.

SGD and SAM hyperparameter tuning strategies are not registered with the
unified tuning CLI; their existing experiment scripts remain separate.

## Block coordinate descent

Final BCD training uses the solver and block settings from the completed tuning
selection, not the old demo settings.

`BlockCoordinateDescent` alternates between `P` and the joint `Q/W/b` block.
Pass one inner optimizer callable for each block; for example, Newton uses the
provided block Hessian for `P` and Hessian-vector products for `Q/W/b`:

```python
from recommendation_system.optimizers.BCD import BlockCoordinateDescent
from recommendation_system.optimizers.newton import newton

optimizer = BlockCoordinateDescent(
    p_optimizer=newton,
    qwb_optimizer=newton,
    max_sweeps=10,
)
```

The built-in factories define BCD with fixed-step GD, Armijo GD, or Newton:

```python
from recommendation_system.optimizers.BCD.configurations import (
    make_bcd_gd, make_bcd_armijo, make_bcd_newton,
)

bcd_gd = make_bcd_gd()
bcd_armijo = make_bcd_armijo()
bcd_newton = make_bcd_newton()
```

The BCD inner-optimizer interface also has adapters for fixed-step and Armijo
gradient descent. Each block candidate is accepted only if it does not
increase the full training objective; otherwise the previous block is retained.
Each attempted block solve still yields a training state. See
`BlockCoordinateDescent` for the callback and settings contract.
For BCD, `updates` counts attempted block solves, `accepted_block_updates`
counts candidates whose loss did not increase (including equal-loss candidates),
and `completed_sweeps` counts completed pairs of block solves. `data_passes`
is gradient work divided by the number of training triplets (5,436 for a
training set of that size), including gradient work on rejected candidates.

### BCD optimization details

The regularized pairwise objective is not jointly convex, but positive
regularization makes each block subproblem strongly convex. BCD solves `P`
first with `Q/W/b` fixed, then solves `Q/W/b` with the updated `P` fixed.
An inner iteration is one solver step; a sweep attempts both blocks. Fixed-step
GD, Armijo GD, and damped Newton (block-diagonal Hessian for `P`, Newton-CG
using Hessian-vector products for `Q/W/b`) share the same initialization and
training triplets.

Each inner solver stops on its gradient-norm tolerance or iteration limit;
numerical and line-search failures are reported. A block candidate must have
finite parameters and a finite full regularized objective no greater than the
previous objective: the acceptance tolerance is **zero**. Rejected blocks do
not become checkpoints. Budget exhaustion during a block keeps a feasible
intermediate candidate when available. Function-only line-search probes are
counted separately from gradient calls.
In exported BCD results, `function_evaluations` counts loss-only calls;
`total_function_evaluations` also includes the objective values returned by
gradient calls.
