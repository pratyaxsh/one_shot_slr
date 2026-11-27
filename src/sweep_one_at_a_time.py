"""Greedy architecture search, one hyper-parameter at a time, logged to MLflow.

Order: encoder width -> encoder depth -> MLP-head width -> MLP-head depth.
For each one, try every value with the others fixed, keep the value with the best
test accuracy, then move to the next. One MLflow experiment per hyper-parameter
("<name>_effect"). 3 x 4 = 12 runs.
"""
import argparse

import mlflow

from engine import add_common_args, config_from_args, run_experiment, start_mlflow_run

SEARCH_SPACE = {
    "encoding_width": [128, 256, 512],
    "encoding_depth": [2, 4, 6],
    "fcc_width": [512, 1024, 2048],
    "fcc_depth": [2, 4, 6],
}


def sweep(base_cfg, tracking_uri):
    arch = {name: values[0] for name, values in SEARCH_SPACE.items()}
    for name, values in SEARCH_SPACE.items():
        best_value, best_accuracy = values[0], 0
        for val in values:
            arch[name] = val
            base_cfg.encoding_steps = [arch["encoding_width"]] * arch["encoding_depth"]
            base_cfg.fcc = [arch["fcc_width"]] * arch["fcc_depth"]
            with start_mlflow_run(f"{name}_effect", f"{name}_{val}", tracking_uri):
                mlflow.log_params({**arch, **base_cfg.to_params()})
                acc, *_ = run_experiment(base_cfg, log_metrics=mlflow.log_metrics)
            if acc > best_accuracy:
                best_accuracy, best_value = acc, val
        arch[name] = best_value
        print(f"Best {name}: {best_value} (test acc {best_accuracy})")
    return arch


if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.set_defaults(epochs=10, dropout=0.2, learning_rate=1e-5)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    print("Chosen architecture:", sweep(config_from_args(args), args.tracking_uri))
