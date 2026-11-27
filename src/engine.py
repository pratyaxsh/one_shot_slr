"""Training and evaluation loop shared by all training and sweep scripts.

Evaluation is one-shot nearest-neighbour:
  1. Gallery: embed ONE reference sample per class (first file in sorted order).
  2. Embed every sample and predict the class of the most similar gallery entry.
  3. Accuracy = correct / total.
Train accuracy uses the train gallery and all train samples. Test accuracy uses the
train gallery plus the test gallery (test entries replace train entries with the same
class id) and all test samples. In both cases the reference sample itself is also in
the query set, so it is always counted as correct.
"""
import argparse
from dataclasses import asdict, dataclass, field

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import (
    SiameseFeatureExtractorDataset,
    SiameseLandmarkDataloader,
    SiameseValidationDataset,
)
from loss import TripletLossFn
from metrics import MetricsComputer
from model import KeypointSiameseNetwork

FEATURE_DIM = 258  # 33*4 pose + 21*3 left hand + 21*3 right hand
MAX_SEQUENCE_LENGTH = 60  # frames per sample after preprocess.py


@dataclass
class TrainConfig:
    train_data: str
    eval_data: str
    epochs: int = 30
    train_batch_size: int = 16
    eval_batch_size: int = 64
    encoding_steps: list = field(default_factory=lambda: [512] * 4)
    fcc: list = field(default_factory=lambda: [2048] * 2)
    num_heads: int = 4
    expansion: float = 2
    dropout: float = 0.1
    learning_rate: float = 1e-6
    margin: float = 0.25
    use_positional_encoding: bool = False
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"

    def to_params(self):
        """Hyper-parameters to log (no paths, no device)."""
        params = asdict(self)
        for key in ("train_data", "eval_data", "device"):
            params.pop(key)
        return params


def add_common_args(parser: argparse.ArgumentParser):
    d = TrainConfig(train_data="", eval_data="")
    parser.add_argument("--train-data", required=True, help="<dir>/<class_id>/<sample>.npy")
    parser.add_argument("--eval-data", required=True, help="<dir>/<class_id>/<sample>.npy")
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--train-batch-size", type=int, default=d.train_batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    parser.add_argument("--encoding-steps", type=int, nargs="+", default=d.encoding_steps)
    parser.add_argument("--fcc", type=int, nargs="+", default=d.fcc)
    parser.add_argument("--num-heads", type=int, default=d.num_heads)
    parser.add_argument("--expansion", type=float, default=d.expansion)
    parser.add_argument("--dropout", type=float, default=d.dropout)
    parser.add_argument("--learning-rate", type=float, default=d.learning_rate)
    parser.add_argument("--margin", type=float, default=d.margin)
    parser.add_argument("--use-positional-encoding", action="store_true")
    parser.add_argument("--device", default=d.device)
    return parser


def config_from_args(args) -> TrainConfig:
    return TrainConfig(
        **{k: v for k, v in vars(args).items() if k in TrainConfig.__dataclass_fields__}
    )


def build_model(cfg: TrainConfig) -> KeypointSiameseNetwork:
    return KeypointSiameseNetwork(
        feature_dim=FEATURE_DIM,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        encoders=cfg.encoding_steps,
        fcc=cfg.fcc,
        num_heads=cfg.num_heads,
        expansion=cfg.expansion,
        dropout_p=cfg.dropout,
        use_positional_encoding=cfg.use_positional_encoding,
    ).to(cfg.device)


@torch.no_grad()
def create_feature_encoding(data_loc, model, device, batch_size):
    """Gallery: {class_id: embedding (D,)} from one reference sample per class."""
    dataset = SiameseFeatureExtractorDataset(data_loc)
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False)
    feature_embedding = {}
    for x, y in dataloader:  # x: (B, 60, 258)
        x, y = x.to(device), y.numpy()
        embedding = model(x).cpu().numpy()  # (B, D)
        for label, embed in zip(y, embedding):
            feature_embedding[label] = embed
    return feature_embedding


@torch.no_grad()
def evaluate(model, loader, gallery, device):
    """Classify every sample in `loader` by its nearest gallery entry."""
    metrics = MetricsComputer(feature_encoding=gallery)
    for x, y in loader:
        embed = model(x.to(device)).cpu().numpy()  # (B, D)
        metrics.update(y.numpy(), embed)
    return metrics


def run_epoch(loader, model, optimizer, device, margin):
    epoch_loss = []
    pbar = tqdm(loader)
    for set1, set2 in pbar:  # each (B, 60, 258); row i of set1 matches row i of set2
        optimizer.zero_grad()
        set1, set2 = set1.to(device), set2.to(device)
        set1_encoded, set2_encoded = model(set1, set2)  # each (B, D)
        loss = TripletLossFn(set1_encoded, set2_encoded, device, margin)
        loss.backward()
        optimizer.step()
        epoch_loss.append(loss.cpu().item())
        pbar.set_description(f"Training {round(epoch_loss[-1], 4)} >> ")
    return sum(epoch_loss) / len(epoch_loss)


def run_experiment(cfg: TrainConfig, log_metrics=None, on_new_best=None):
    """Train for cfg.epochs and evaluate after every epoch.

    log_metrics(dict, step): optional, called every epoch (for example mlflow.log_metrics).
    on_new_best(model, epoch_index, test_acc): optional, called when test accuracy improves.
    Returns (best_test_acc, model, train_metrics, test_metrics) of the last epoch.
    """
    device = torch.device(cfg.device)

    train_eval_loader = DataLoader(
        SiameseValidationDataset(data_loc=cfg.train_data),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
    )
    test_eval_loader = DataLoader(
        SiameseValidationDataset(data_loc=cfg.eval_data),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
    )
    train_loader = SiameseLandmarkDataloader(
        data_loc=cfg.train_data, batch_size=cfg.train_batch_size
    )

    model = build_model(cfg)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=cfg.learning_rate)
    best_test_acc = 0

    for i in range(cfg.epochs):
        model.train()
        loss = run_epoch(train_loader, model, optimizer, device, cfg.margin)

        model.eval()
        gallery = create_feature_encoding(cfg.train_data, model, device, cfg.eval_batch_size)
        train_metrics = evaluate(model, train_eval_loader, gallery, device)
        train_acc = train_metrics.compute_accuracy()

        gallery.update(
            create_feature_encoding(cfg.eval_data, model, device, cfg.eval_batch_size)
        )
        test_metrics = evaluate(model, test_eval_loader, gallery, device)
        test_acc = test_metrics.compute_accuracy()

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            if on_new_best is not None:
                on_new_best(model, i, test_acc)

        if log_metrics is not None:
            log_metrics(
                {"train_loss": round(loss, 4), "train_acc": train_acc, "test_acc": test_acc},
                step=i + 1,
            )
        print(
            f"Epoch {i+1} Loss {round(loss,4)} Train Accuracy {train_acc} Test Accuracy {test_acc}"
        )

    return best_test_acc, model, train_metrics, test_metrics


def start_mlflow_run(experiment_name, run_name, tracking_uri=None):
    """Create the experiment if needed and start a run. Use as a context manager."""
    import mlflow

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id
    return mlflow.start_run(experiment_id=experiment_id, run_name=run_name)


def log_model_to_mlflow(model, epoch_index, test_acc):
    """Save the whole model (pickled) as an MLflow artifact."""
    import inspect

    import mlflow

    # For example "epoch3_acc87p5". MLflow 3 does not allow "." in model names.
    name = f"epoch{epoch_index}_acc{test_acc}".replace(".", "p")
    kwargs = {}
    if "serialization_format" in inspect.signature(mlflow.pytorch.log_model).parameters:
        kwargs["serialization_format"] = "pickle"  # MLflow 3 default ("pt2") needs an input example
    mlflow.pytorch.log_model(model, artifact_path=name, **kwargs)
