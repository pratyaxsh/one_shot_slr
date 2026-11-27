"""Train one model without MLflow and save confusion-matrix plots.

Example:
    python src/train.py --train-data data/train --eval-data data/test
"""
import argparse

import torch

from engine import add_common_args, config_from_args, run_experiment

if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    # Defaults used by the original training.py
    parser.set_defaults(
        epochs=50, train_batch_size=32, dropout=0.3, learning_rate=1e-5, margin=0.3
    )
    parser.add_argument("--save-model", default=None, help="optional path for a state_dict (.pt)")
    args = parser.parse_args()
    cfg = config_from_args(args)

    _, model, train_metrics, test_metrics = run_experiment(cfg)
    train_metrics.plot("train_confusion.png")
    test_metrics.plot("test_confusion.png")
    if args.save_model:
        torch.save(model.state_dict(), args.save_model)
