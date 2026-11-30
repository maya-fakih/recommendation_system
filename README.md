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

Run `python -m recommendation_system.evaluate_baseline` to evaluate popularity,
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

Run `python -m recommendation_system.train_salr` to train with seed 616 and the
same regularization, checkpoint interval, and gradient-work budget as the BCD
demo. Each execution saves its settings, checkpoint history, diagnostics, and
selected parameters in a separate directory under `results/salr_demo/`. A
failed run saves its failure details without a selected model.

Experiment runs retain structured checkpoint histories, selected parameters,
configuration and work/timing information; they do not create duplicate text
training reports. SALR's saved per-update diagnostics contain the applied rate,
probe status, sharpness and work needed for its learning-rate plot. BCD histories
record block solves and second-order costs; its gradient work is not an epoch
count. Existing result formats remain readable and resumable.

After selecting configurations on ordinary validation, generate comparable
plots from the individual selected histories in a new directory:

```powershell
python -m recommendation_system.selected_comparison --history "SALR seed 616" <salr-history.json> --history "BCD seed 616" <bcd-checkpoints.csv> --output <new-plot-directory>
```

Repeat `--history` for each selected method and seed. The plots use shared axes
and mark selected checkpoints; the SALR plot marks valid and invalid probes.
For final evaluation only, pass the already selected parameter files without
retraining (repeat `--model METHOD SEED PATH` for all three seeds of each
method):

```powershell
python -m recommendation_system.evaluate_selected --model SALR 616 <seed-616.npz> --model SALR 617 <seed-617.npz> --model SALR 618 <seed-618.npz> --output <new-evaluation-directory>
```

This explicitly loads test labels and reports ordinary and cold metrics,
including the appropriate baselines. Do not use its test results for selection.

To inspect cleanup candidates for a **completed**, inactive experiment without
changing anything, run:

```powershell
python -m recommendation_system.cleanup_results <completed-experiment-directory> --dry-run
```

The report lists each field or file and a plan hash. Never clean an active
experiment. Cleanup requires explicit approval of that exact unchanged plan:
`--apply --confirm-completed --approve <plan-hash>`. Historical result fields
remain intact until an approved cleanup; resuming an old experiment may therefore
retain legacy columns. For old runs without recorded total tuning wall time,
the tuning-cost report flags the unavailable earlier time.

The SALR learning-rate pilot uses `results/salr_lr_pilot/`. If that directory is
not empty, subsequent runs use numbered directories such as
`results/salr_lr_pilot_2/`, preserving the previous results.

Run the standalone probe-count experiment with:

```sh
python -m recommendation_system.tuning.tune_salr --stage probe-count --provisional --resume
```

It uses the provisional regularization pair (0.001, 0.002), learning rate 20,
probe step size 0.01, probe interval 2, and seeds 616, 617, and 618. It compares
equal ascent/descent counts of 1, 3, and 5, reusing completed runs from the
existing provisional tuning directory. Omit `--resume` for a new empty
directory, or specify another directory with `--output`. An incompatible
saved probe-count plan requires a new output directory.

## Block coordinate descent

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
