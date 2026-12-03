"""Figure 4 MNIST checkpoint training and canonical GeNTK metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gentk.trace_estimation import trace_hupp_op

from research._io import (
    atomic_json,
    atomic_torch_save,
    clone_state_dict,
    file_sha256,
)

from .campaigns import ExternalRequirementError
from .estimators import exact_trace, historical_panel_m6_hutchpp
from .idx_data import load_idx_split
from .model_operator import parameter_jacobian
from .runtime import index_range, timed


MNIST_CONFIGS = {
    "smoke": {"budgets": (6,), "repeats": 1, "exact_chunk_size": 18,},
    "paper": {
        # Exact historical expression from the original source.
        "budgets": (60, 98, 161, 264, 432, 709, 1162, 1906, 3123, 5119),
        "repeats": 50,
        "exact_chunk_size": 64,
    },
}


@dataclass(frozen=True)
class MNISTTrainingConfig:
    """Checkpoint-training settings recovered from the Figure 4 source."""

    input_width: int
    hidden: int
    classes: int
    epochs: int
    learning_rate: float
    batch_size: int
    test_batch_size: int
    seed: int
    workers: int


MNIST_TRAINING_CONFIGS = {
    "smoke": MNISTTrainingConfig(
        input_width=6,
        hidden=5,
        classes=3,
        epochs=1,
        learning_rate=1e-2,
        batch_size=4,
        test_batch_size=8,
        seed=1337,
        workers=0,
    ),
    "paper": MNISTTrainingConfig(
        input_width=784,
        hidden=256,
        classes=10,
        epochs=5,
        learning_rate=1e-3,
        batch_size=128,
        test_batch_size=512,
        seed=1337,
        workers=2,
    ),
}


class MNISTMLP(nn.Module):
    """Actual source architecture: two 256-unit hidden layers, not one."""

    def __init__(self, input_width: int = 784, hidden: int = 256, classes: int = 10):
        super().__init__()
        # Preserve the historical checkpoint keys fc1/fc2/fc3.
        self.fc1 = nn.Linear(input_width, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.fc1(inputs.flatten(1)))
        hidden = torch.relu(self.fc2(hidden))
        return self.fc3(hidden)


def _configured_dataset_root(root: Optional[Path] = None) -> Path:
    value = root if root is not None else os.environ.get("GENTK_TRACE_MNIST_ROOT")
    if value is None or str(value).strip() == "":
        raise ExternalRequirementError(
            "Figure 4 requires GENTK_TRACE_MNIST_ROOT pointing to an existing "
            "raw MNIST IDX cache; no download is attempted."
        )
    resolved = Path(value).expanduser().resolve()
    if not resolved.is_dir():
        raise ExternalRequirementError(
            "GENTK_TRACE_MNIST_ROOT is not a directory: " + str(resolved)
        )
    return resolved


def load_mnist_split(root: Path, split: str, *, normalize: bool = True):
    """Load one normalized raw IDX split without torchvision or downloads."""

    return load_idx_split(
        root,
        dataset="MNIST",
        split=split,
        mean=0.1307,
        std=0.3081,
        normalize=normalize,
    )


def preflight_mnist_dataset(
    dataset_root: Optional[Path] = None, *, require_train: bool = False,
) -> Path:
    """Validate raw IDX inputs before an output directory is created."""

    root = _configured_dataset_root(dataset_root)
    test_images, test_labels = load_mnist_split(root, "test")
    if test_images.shape[0] < 512 or test_labels.shape[0] < 512:
        raise ExternalRequirementError(
            "Figure 4 requires at least 512 MNIST test examples"
        )
    if require_train:
        train_images, train_labels = load_mnist_split(root, "train")
        if train_images.shape[0] != train_labels.shape[0] or not train_images.shape[0]:
            raise ExternalRequirementError(
                "MNIST training split is empty or inconsistent"
            )
    return root


def preflight_mnist_inputs(
    dataset_root: Optional[Path] = None, checkpoint_root: Optional[Path] = None,
):
    """Validate Figure 4's external inputs without constructing operators."""

    root = preflight_mnist_dataset(dataset_root)
    checkpoint_value = (
        checkpoint_root
        if checkpoint_root is not None
        else os.environ.get("GENTK_TRACE_MNIST_CHECKPOINT_DIR")
    )
    if checkpoint_value is None or str(checkpoint_value).strip() == "":
        raise ExternalRequirementError(
            "Figure 4 paper mode requires GENTK_TRACE_MNIST_CHECKPOINT_DIR "
            "containing model_init_0.pt and model_final_0.pt, or use "
            "--train-figure4-checkpoints to regenerate them."
        )
    checkpoint_root = Path(checkpoint_value).expanduser().resolve()
    initial_path = checkpoint_root / "model_init_0.pt"
    final_path = checkpoint_root / "model_final_0.pt"
    for path in (initial_path, final_path):
        if not path.is_file():
            raise ExternalRequirementError(
                "Figure 4 checkpoint is missing: " + str(path)
            )
    return root, initial_path, final_path


def _paper_inputs_and_models(
    device: torch.device,
    dataset_root: Optional[Path] = None,
    checkpoint_root: Optional[Path] = None,
):
    dataset_root, initial_path, final_path = preflight_mnist_inputs(
        dataset_root, checkpoint_root
    )
    inputs = _load_mnist_test_inputs(dataset_root, 512)
    initial, final = MNISTMLP().to(device), MNISTMLP().to(device)
    initial.load_state_dict(
        torch.load(initial_path, map_location=device, weights_only=True)
    )
    final.load_state_dict(
        torch.load(final_path, map_location=device, weights_only=True)
    )
    return inputs.to(device), initial.eval(), final.eval()


def _load_mnist_test_inputs(root: Path, count: int) -> torch.Tensor:
    """Read the public IDX image file without depending on torchvision ABI."""

    images, _ = load_mnist_split(root, "test")
    if images.shape[0] < count:
        raise ExternalRequirementError(
            "MNIST test split has {} examples; Figure 4 requested {}".format(
                images.shape[0], count
            )
        )
    return images[:count]


def _smoke_inputs_and_models(device: torch.device):
    torch.manual_seed(404)
    inputs = torch.randn(6, 6, device=device)
    initial = MNISTMLP(input_width=6, hidden=5, classes=3).to(device)
    final = MNISTMLP(input_width=6, hidden=5, classes=3).to(device)
    final.load_state_dict(initial.state_dict())
    with torch.no_grad():
        for parameter in final.parameters():
            parameter.add_(0.02 * torch.randn_like(parameter))
    return inputs, initial.eval(), final.eval()


def _training_data(preset: str, dataset_root: Optional[Path]):
    if preset == "paper":
        root = preflight_mnist_dataset(dataset_root, require_train=True)
        train = load_mnist_split(root, "train")
        test = load_mnist_split(root, "test")
        return root, train, test
    if preset != "smoke":
        raise ValueError("preset must be 'smoke' or 'paper'")

    generator = torch.Generator().manual_seed(40404)
    weights = torch.randn(6, 3, generator=generator)
    train_inputs = torch.randn(12, 6, generator=generator)
    test_inputs = torch.randn(8, 6, generator=generator)
    train_labels = (train_inputs @ weights).argmax(dim=1)
    test_labels = (test_inputs @ weights).argmax(dim=1)
    return None, (train_inputs, train_labels), (test_inputs, test_labels)


@torch.no_grad()
def _accuracy(model, loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        correct += int((model(inputs).argmax(dim=1) == labels).sum())
        total += labels.numel()
    return correct / total


def train_mnist_checkpoints(
    *,
    preset: str,
    output_dir: Path,
    dataset_root: Optional[Path] = None,
    device: str = "cpu",
) -> Dict[str, object]:
    """Train or resume the Figure 4 initial/final checkpoint pair.

    The paper preset mirrors the source call in ``trace_paper/main.py``:
    seed 1337, a 784-256-256-10 MLP, Adam at ``1e-3``, batch size 128,
    and five epochs. The raw IDX cache is read locally and never downloaded.
    Progress is committed after every epoch so an interrupted paper run can
    resume without silently replacing its initialization.
    """

    if preset not in MNIST_TRAINING_CONFIGS:
        raise ValueError("preset must be 'smoke' or 'paper'")
    config = MNIST_TRAINING_CONFIGS[preset]
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is false")

    root, train, test = _training_data(preset, dataset_root)
    output_dir = Path(output_dir).expanduser().resolve()
    manifest_path = output_dir / "training_manifest.json"
    state_path = output_dir / "training_state.pt"
    initial_path = output_dir / "model_init_0.pt"
    final_path = output_dir / "model_final_0.pt"
    expected_config = asdict(config)
    expected_root = str(root) if root is not None else "synthetic-smoke"

    existing = None
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        if (
            existing.get("preset") != preset
            or existing.get("config") != expected_config
            or existing.get("dataset_root") != expected_root
            or existing.get("device", str(target)) != str(target)
            or existing.get("torch_version", torch.__version__) != torch.__version__
        ):
            raise ValueError(
                "existing Figure 4 training manifest has incompatible settings: "
                + str(manifest_path)
            )
        if existing.get("status") == "complete":
            for path, key in (
                (initial_path, "initial_sha256"),
                (final_path, "final_sha256"),
            ):
                if not path.is_file() or file_sha256(path) != existing.get(key):
                    raise ValueError(
                        "completed Figure 4 checkpoint is missing or changed: "
                        + str(path)
                    )
            return existing
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "refusing to train into a nonempty directory without a compatible "
            "training_manifest.json: " + str(output_dir)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if existing is None:
        # Establish ownership before the first checkpoint write. If the
        # process stops in the narrow initialization window, the next call
        # can safely recreate the same seed-1337 initialization.
        atomic_json(
            manifest_path,
            {
                "schema_version": 1,
                "paper": "arXiv:2511.10796v2 Figure 4",
                "preset": preset,
                "dataset_root": expected_root,
                "device": str(target),
                "torch_version": torch.__version__,
                "config": expected_config,
                "completed_epochs": 0,
                "resume_count": 0,
                "status": "running",
            },
        )
    train_loader = DataLoader(
        TensorDataset(*train),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        pin_memory=target.type == "cuda",
    )
    test_loader = DataLoader(
        TensorDataset(*test),
        batch_size=config.test_batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=target.type == "cuda",
    )

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model = MNISTMLP(
        input_width=config.input_width, hidden=config.hidden, classes=config.classes,
    ).to(target)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    completed_epochs = 0
    history = []
    resume_count = 0 if existing is None else int(existing.get("resume_count", 0)) + 1

    if state_path.is_file():
        state = torch.load(state_path, map_location=target)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed_epochs = int(state["completed_epochs"])
        history = list(state.get("history", []))
        torch.set_rng_state(state["torch_rng_state"])
        cuda_state = state.get("cuda_rng_state_all")
        if target.type == "cuda" and cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    elif existing is not None and int(existing.get("completed_epochs", 0)):
        raise ValueError(
            "training manifest records progress but training_state.pt is missing"
        )
    else:
        atomic_torch_save(initial_path, clone_state_dict(model))

    manifest = {
        "schema_version": 1,
        "paper": "arXiv:2511.10796v2 Figure 4",
        "preset": preset,
        "dataset_root": expected_root,
        "device": str(target),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "config": expected_config,
        "source_lineage": (
            "trace_paper/main.py train_once(idx=0, epochs=5, lr=1e-3, "
            "batch_size=128, hidden=256)"
        ),
        "loader_note": (
            "raw IDX TensorDataset; deterministic seeded shuffle; no torchvision "
            "transform or network download"
        ),
        "train_examples": len(train[0]),
        "test_examples": len(test[0]),
        "completed_epochs": completed_epochs,
        "history": history,
        "resume_count": resume_count,
        "initial_checkpoint": str(initial_path),
        "final_checkpoint": str(final_path),
        "training_state": str(state_path),
        "status": "running",
    }
    atomic_json(manifest_path, manifest)

    try:
        for epoch in range(completed_epochs, config.epochs):
            model.train()
            loss_sum = 0.0
            examples = 0
            for inputs, labels in train_loader:
                inputs = inputs.to(target, non_blocking=True)
                labels = labels.to(target, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs), labels)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * labels.numel()
                examples += labels.numel()
            history.append(
                {"epoch": epoch + 1, "mean_training_loss": loss_sum / examples}
            )
            completed_epochs = epoch + 1
            resumable = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "completed_epochs": completed_epochs,
                "history": history,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": (
                    torch.cuda.get_rng_state_all() if target.type == "cuda" else None
                ),
            }
            atomic_torch_save(state_path, resumable)
            manifest["completed_epochs"] = completed_epochs
            manifest["history"] = history
            atomic_json(manifest_path, manifest)

        atomic_torch_save(final_path, clone_state_dict(model))
        manifest["test_accuracy"] = _accuracy(model, test_loader, target)
        manifest["initial_sha256"] = file_sha256(initial_path)
        manifest["final_sha256"] = file_sha256(final_path)
        manifest["status"] = "complete"
        atomic_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        manifest["completed_epochs"] = completed_epochs
        manifest["history"] = history
        atomic_json(manifest_path, manifest)
        raise


def mnist_work_plan(
    *,
    preset: str,
    repeat_start=None,
    repeat_stop=None,
    budget_start=None,
    budget_stop=None,
) -> Dict[str, object]:
    """Resolve a Figure 4 shard without loading MNIST or checkpoints."""

    if preset not in MNIST_CONFIGS:
        raise ValueError("preset must be 'smoke' or 'paper'")
    config = MNIST_CONFIGS[preset]
    repeat_indices = list(
        index_range(config["repeats"], repeat_start, repeat_stop, "repeat")
    )
    budget_indices = list(
        index_range(len(config["budgets"]), budget_start, budget_stop, "budget")
    )
    selected_points = len(repeat_indices) * len(budget_indices)
    total_points = config["repeats"] * len(config["budgets"])
    return {
        "repeat_indices": repeat_indices,
        "budget_indices": budget_indices,
        "budgets": [config["budgets"][index] for index in budget_indices],
        "selected_points": selected_points,
        "total_points": total_points,
        "is_partial": selected_points < total_points,
    }


def run_mnist_metrics(
    *,
    preset: str,
    device: str = "cpu",
    dataset_root: Optional[Path] = None,
    checkpoint_root: Optional[Path] = None,
    repeat_start=None,
    repeat_stop=None,
    budget_start=None,
    budget_stop=None,
) -> Dict[str, object]:
    """Run Figure 4 from supplied or freshly generated paper checkpoints."""

    plan = mnist_work_plan(
        preset=preset,
        repeat_start=repeat_start,
        repeat_stop=repeat_stop,
        budget_start=budget_start,
        budget_stop=budget_stop,
    )
    config = MNIST_CONFIGS[preset]
    target = torch.device(device)
    if preset == "smoke":
        inputs, initial_model, final_model = _smoke_inputs_and_models(target)
    else:
        inputs, initial_model, final_model = _paper_inputs_and_models(
            target, dataset_root, checkpoint_root
        )
    chunk_size = config["exact_chunk_size"]

    initial_jacobian, _, _ = parameter_jacobian(initial_model, inputs, "logits")
    final_jacobian, _, _ = parameter_jacobian(final_model, inputs, "logits")
    initial_ntk = initial_jacobian.gram()
    final_ntk = final_jacobian.gram()
    products = {
        "final_squared_frobenius": final_ntk @ final_ntk.T,
        "initial_squared_frobenius": initial_ntk @ initial_ntk.T,
        "cross_frobenius": final_ntk @ initial_ntk.T,
    }
    exact_values = {}
    exact_times = {}
    for name, operator in products.items():
        exact_values[name], exact_times[name] = timed(
            lambda operator=operator: exact_trace(operator, chunk_size=chunk_size),
            target,
        )
    exact_values["final_trace"], exact_times["final_trace"] = timed(
        lambda: exact_trace(final_ntk, chunk_size=chunk_size), target
    )
    exact_metrics = {
        "squared_frobenius": exact_values["final_squared_frobenius"],
        "alignment": exact_values["cross_frobenius"]
        / (
            exact_values["final_squared_frobenius"]
            * exact_values["initial_squared_frobenius"]
        )
        ** 0.5,
        "effective_rank": exact_values["final_trace"] ** 2
        / exact_values["final_squared_frobenius"],
    }

    records = []
    for repeat in plan["repeat_indices"]:
        for budget in plan["budgets"]:
            torch.manual_seed(41000 + repeat * 1000 + budget)
            estimator = (
                (lambda operator: trace_hupp_op(operator, nsamp=budget))
                if preset == "smoke"
                else (lambda operator: historical_panel_m6_hutchpp(operator, budget))
            )
            values = {}
            seconds = {}
            for name, operator in products.items():
                values[name], seconds[name] = timed(
                    lambda operator=operator: estimator(operator), target
                )
            values["final_trace"], seconds["final_trace"] = timed(
                lambda: estimator(final_ntk), target
            )
            metrics = {
                "squared_frobenius": values["final_squared_frobenius"],
                "alignment": values["cross_frobenius"]
                / (
                    values["final_squared_frobenius"]
                    * values["initial_squared_frobenius"]
                )
                ** 0.5,
                "effective_rank": values["final_trace"] ** 2
                / values["final_squared_frobenius"],
            }
            records.append(
                {
                    "repeat": repeat,
                    "budget": budget,
                    "estimator": (
                        "current_equal_thirds_hutchpp"
                        if preset == "smoke"
                        else "historical_panel_m6_hutchpp"
                    ),
                    "metrics": metrics,
                    "seconds_by_trace": seconds,
                    "relative_error": {
                        name: abs(metrics[name] - exact_metrics[name])
                        / max(abs(exact_metrics[name]), torch.finfo(torch.float64).tiny)
                        for name in metrics
                    },
                }
            )
    return {
        "schema_version": 1,
        "preset": preset,
        "architecture": [inputs[0].numel(), 256, 256, 10]
        if preset == "paper"
        else [6, 5, 5, 3],
        "examples": inputs.shape[0],
        "state_dimension": final_ntk.shape_in.numel(),
        "panel_a_quantity": "squared Frobenius norm",
        "shard": plan,
        "exact_metrics": exact_metrics,
        "exact_seconds_by_trace": exact_times,
        "records": records,
    }
