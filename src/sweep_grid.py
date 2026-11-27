"""Grid search over batch size x learning rate x dropout, logged to MLflow.

2 x 2 x 4 = 16 runs in the MLflow experiment "batch_lr_dropout_effect".
The best model of each run (by test accuracy) is saved as an MLflow artifact.
"""
import argparse
from itertools import product

import mlflow

from engine import (
    add_common_args,
    config_from_args,
    log_model_to_mlflow,
    run_experiment,
    start_mlflow_run,
)

TRAIN_BATCH_SIZES = [16, 32]
LEARNING_RATES = [1e-5, 1e-6]
DROPOUTS = [0.2, 0.3, 0.4, 0.5]

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.set_defaults(epochs=10)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    cfg = config_from_args(args)

    for batch_size, lr, p in product(TRAIN_BATCH_SIZES, LEARNING_RATES, DROPOUTS):
        cfg.train_batch_size, cfg.learning_rate, cfg.dropout = batch_size, lr, p
        with start_mlflow_run("batch_lr_dropout_effect", f"{batch_size}_{lr}_{p}", args.tracking_uri):
            mlflow.log_params(cfg.to_params())
            run_experiment(cfg, log_metrics=mlflow.log_metrics, on_new_best=log_model_to_mlflow)
