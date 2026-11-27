"""Train one model and log params, metrics and the best models to MLflow.

Example (with a local MLflow server: `mlflow server --port 5000`):
    python src/train_mlflow.py --train-data data/train_augmented --eval-data data/test \
        --tracking-uri http://localhost:5000
"""
import argparse

import mlflow

from engine import (
    add_common_args,
    config_from_args,
    log_model_to_mlflow,
    run_experiment,
    start_mlflow_run,
)

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--tracking-uri", default=None, help="for example http://localhost:5000")
    parser.add_argument("--experiment", default="models")
    args = parser.parse_args()
    cfg = config_from_args(args)

    run_name = f"{cfg.train_batch_size}_epoch_augmented"
    with start_mlflow_run(args.experiment, run_name, args.tracking_uri):
        mlflow.log_params(cfg.to_params())
        run_experiment(cfg, log_metrics=mlflow.log_metrics, on_new_best=log_model_to_mlflow)
