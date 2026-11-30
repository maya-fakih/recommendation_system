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

After implementing an optimizer, expose a zero-argument factory that returns
a configured `Optimizer`. Pass its import path to the evaluator. Repeat
`--optimizer` to compare several methods in the same run.

Each invocation of the training, BCD tuning, analysis, or diagnostic command
creates its output directory if needed and saves a separate snapshot under
`executions/<command>/<UTC timestamp>-<unique ID>/` inside that command's
results directory. The command prints the snapshot path. `execution.json`
records its arguments; existing latest-result paths remain available.
On Windows, snapshot paths may be printed with the `\\?\` extended-length
prefix to support long paths.
Tuning snapshots contain the result tables and best configuration for that
invocation; their history paths refer to the uniquely named, preserved files
in the shared `histories/` directory. This retains resume behavior without
duplicating checkpoint files. A diagnostic `--summary-only` snapshot contains
the refreshed summary and selected-checkpoint table.

```sh
python evaluate_training.py --optimizer sgd=your_module:make_sgd
```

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

The built-in experiment factories can be compared with:

```sh
python evaluate_training.py \
  --optimizer bcd-gd=recommendation_system.optimizers.BCD.configurations:make_bcd_gd \
  --optimizer bcd-armijo=recommendation_system.optimizers.BCD.configurations:make_bcd_armijo \
  --optimizer bcd-newton=recommendation_system.optimizers.BCD.configurations:make_bcd_newton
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

The evaluator writes a JSON history and, when validation selects a checkpoint,
a NumPy `.npz` with arrays `P`, `Q`, `W`, and `b` under
`results/training_data/`. The JSON includes cumulative gradient triplet work,
function and Hessian evaluations, Hessian-vector products, and Hessian and
Hessian-vector-product triplet work at each checkpoint, the selected checkpoint,
and the end of the run (including failed runs). These counters describe
optimizer work, not checkpoint monitoring; BCD records loss-only evaluations
separately from gradient calls. Checkpoints and plots remain indexed by gradient
work. Use the name `salr` and the diagnostic key
`learning_rate` for the SALR learning-rate plot.
The run-level `data_passes` includes all gradient work, even after the last
checkpoint or on failure. Run-level BCD sweep and acceptance counts reflect the
last yielded state and are null if no state was yielded.

## BCD hyperparameter tuning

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

The default budget is 200 full-gradient equivalents: `200 * len(train_triplets)`
triplet-gradient units. A gradient call is refused before it would exceed the
budget. `gradient_evaluations` counts calls; `gradient_work` counts triplets;
`data_passes` is their work divided by training-set size. Hessian evaluations,
Hessian-vector products and their triplet work are reported separately because
gradient work alone understates Newton's cost. Histories also record each block,
actual inner iterations, acceptance, and stopping reason. Equal-loss candidates
are accepted; an interrupted block does not complete a sweep. Budget exhaustion
is a normal stop, while numerical failures make a run ineligible for selection.

Run the smoke test before a full search:

```sh
python -m recommendation_system.tuning.tune_bcd --smoke --output results/bcd/smoke
python -m recommendation_system.tuning.analyze_results --output results/bcd/smoke
```

The smoke test uses seed 616, one configuration and, by default, three full
gradient equivalents. Its selected configuration is explicitly provisional.
For the full Armijo coarse search, then refinement and one-factor sensitivity:

```sh
python -m recommendation_system.tuning.tune_bcd --solver armijo --stage coarse
python -m recommendation_system.tuning.tune_bcd --solver armijo --stage refined
python -m recommendation_system.tuning.tune_bcd --solver armijo --stage sensitivity
python -m recommendation_system.tuning.analyze_results
```

The coarse Armijo grid spans initial steps 1, 10, 50 and inner iteration limits
1, 5, 10, 20, with tolerance `1e-5`: 12 configurations across seeds 616, 617,
and 618. Fixed-step GD uses steps 0.1, 1, 10, 50; Newton uses iteration limits
1, 2, 5, 10 and CG tolerances `1e-2`, `1e-3`, `1e-4`. These deliberately span
conservative to aggressive steps and inexpensive to more accurate solves; they
are provisional, not validated optima. Refinement centers on the measured coarse
winner. Sensitivity varies one parameter at a time, including gradient
tolerances `1e-3`, `1e-5`, `1e-7`; Newton also varies CG tolerance. Boundary
selections are flagged with possible extensions, not claimed as global optima.
Examine the recorded stopping reasons: changing a tolerance is uninformative
when the iteration limit always stops the solver first.

Use `--solver gd` or `--solver newton` for the other searches. Useful overrides
include `--seeds 616 617 618`, `--lambda-f 0.01 --lambda-w 0.01`,
`--max-full-gradients 200`, `--max-gradient-work N` (alternative budget units),
`--max-sweeps 200`, `--work-interval N`, `--max-cg-iterations 50`, and repeatable
`--range`, for example `--range alpha_0=1,10,50` or, for Newton,
`--range max_cg_iterations=20,50,100`. A checkpoint interval larger than the
available work can leave a run without a selectable checkpoint. The default
regularization coefficients are provisional and must remain identical in a
comparison. Factories in `optimizers.BCD.configurations` also accept separate
`p_settings` and `qwb_settings` for later asymmetric experiments.

The runner writes `tuning_results.csv` incrementally, preserves every executed
attempt in `attempts.jsonl` and separate files under `histories/`, and writes
`configuration_summary.csv` and `best_configuration.json`. Reissue the same
command to resume; successful runs with intact history and checkpoint files are
reused, including across search stages, while failed runs are retried. IDs
include the training and ordinary-validation data, solver settings, budgets,
seeds, Python/NumPy versions and source fingerprint, so changed inputs or code
start a new experiment context. Do not run multiple writers in the same output
directory concurrently.

Selection requires every requested seed to succeed and maximizes mean ordinary
validation NDCG@10, breaking ties by lower mean unregularized validation loss.
Only the prescribed three-seed selection should be treated as final; other seed
sets are marked provisional. Test relevance is not loaded for tuning or
selection. Plots and `ranked_configurations.csv` use the current best context
(or `--context ID`) and show seed variation where multiple seeds are available.
Exploratory plots can vary other settings simultaneously; only the sensitivity
stage isolates one factor. No conclusions about robustness or optimality follow
until those runs have actually been performed.

### Progressive regularization search

The first stage compares the nine pairs of `lambda_f` and `lambda_w` from
`0.0005`, `0.001`, and `0.002`, holding both Armijo blocks at the previous
measured winner: initial step `0.25`, 3 inner iterations, tolerance `1e-5`,
`c=1e-4`, and `beta=0.5`. Run:

```sh
python -m recommendation_system.tuning.tune_regularization
```

By default this uses seeds 616, 617 and 618 and the existing 200-full-gradient
budget. Results, checkpoints, and per-invocation snapshots are kept under
`results/bcd/regularization/`; `regularization_summary.csv` ranks the complete
seed groups by mean ordinary validation NDCG and then validation loss. Failed
or incomplete groups remain visible and make the command return a nonzero
status. Rerunning resumes successful runs when their context matches.
`--data`, `--output`, `--seeds`, `--max-full-gradients`, `--max-sweeps`, and
`--work-interval` can be overridden. A nonstandard seed set is exploratory.
No test relevance is used.

The proposed later Armijo ranges are initial steps 100, 200, 400; inner
iteration limits 1, 2, 3, 5; and tolerances `1e-7`, `1e-5`. These ranges are
not evaluated by the regularization stage and are not established optima.
Select the next experiment after inspecting its results rather than launching
the full regularization/optimizer Cartesian product.

To run both proposed Armijo stages automatically at the selected
`lambda_f=0.0005`, `lambda_w=0.002`:

```sh
python run_armijo_search.py
```

The first stage compares the three proposed steps against the previous 0.25
baseline with 3 inner iterations and tolerance `1e-5`. The second tests the
proposed iteration limits and tolerances at the first-stage winner. It selects
by mean validation NDCG, then validation loss, requires every requested seed to
succeed, and stops if a stage is incomplete. Each stage generates analysis
plots; `progressive_armijo.json` records its grids and selected configurations.
The default seeds and work budget are the same as the regularization search.
This can require up to 33 runs, and adding the script changes the source
fingerprint, so the baseline may need to be rerun in the new context. Later
invocations with unchanged settings resume completed runs.

### Diagnosing BCD personalization

After a completed three-seed Armijo search, run:

```sh
python -m recommendation_system.tuning.diagnose_bcd
```

The diagnostic reads the recorded stage winners and selected parameter files,
then replays seed 616 for the best sensitivity configuration and coarse
configurations with one inner step and initial step sizes 1, 10 and 50. It
checks each replay against the saved checkpoint history and selected arrays;
the diagnostic fails explicitly if they do not match. These four replays add
no search configurations and do not load test relevance.
Use `python -m recommendation_system.tuning.diagnose_bcd --summary-only` to
refresh and print the summary from saved diagnostics without replaying
training. Both diagnostic commands print the configuration and regularization,
per-seed initial and selected parameter norms and checkpoint work, baseline
NDCG, and sampled objective/gradient-work evolution. The evolution shown in
the terminal is from the representative replay; complete trajectories remain
in the CSV and plots. The existing `evaluate_training.py` command above can
compare the GD, Armijo and Newton BCD factories without changing the diagnostic
or starting another hyperparameter search.

Outputs in `results/bcd/diagnostics/` include stage winners, selected
checkpoints, accepted Armijo steps and block outcomes, trajectory plots, score
components, rankings, baseline metrics and an evaluation audit. Training
curves show block gradient norms evaluated at each accepted state, not the
inner solver's stopping gradient at every iteration. Those full-data diagnostic
gradient evaluations are **additional monitoring work**, reported separately
in `replay_verification.csv`; they do not consume the optimizer's original
budget. The original `rejected_block_updates` counter counts all nonaccepted
solves, including a budget stop before a candidate; `block_diagnostics.csv`
distinguishes that case from an objective-rejected candidate.

The random, popularity, bias-only and untrained baselines use the same ordinary
validation candidates and review filtering as the trained model. Component
statistics use eligible user-product pairs; the separate common-catalog
personalization comparison deliberately uses identical products for every
user and is not an evaluation score. Regularization-to-data gradient ratios
are observational, not proof that changing regularization would improve
generalization. The diagnostic adds an Armijo observation hook, so the tuning
source fingerprint changes; previously recorded results remain available, but
new tuning commands use a new context.

## Training plots

| Plot | Expected path |
| --- | --- |
| Training and validation loss | `results/training_imgs/loss.png` |
| Validation NDCG@10 | `results/training_imgs/validation_ndcg.png` |
| SALR learning rate | `results/training_imgs/salr_learning_rate.png` |
