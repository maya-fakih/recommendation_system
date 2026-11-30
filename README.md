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

The BCD inner-optimizer interface also has adapters for fixed-step and Armijo
gradient descent. See `BlockCoordinateDescent` for the callback and settings
contract.

The evaluator writes a JSON history and, when validation selects a checkpoint,
a NumPy `.npz` with arrays `P`, `Q`, `W`, and `b` under
`results/training_data/`. Use the name `salr` and the diagnostic key
`learning_rate` for the SALR learning-rate plot.

## Training plots

| Plot | Expected path |
| --- | --- |
| Training and validation loss | `results/training_imgs/loss.png` |
| Validation NDCG@10 | `results/training_imgs/validation_ndcg.png` |
| SALR learning rate | `results/training_imgs/salr_learning_rate.png` |
