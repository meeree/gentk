"""Configurations and aggregate renderers for the dependency-heavy figures."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

from research._io import file_sha256


class ExternalRequirementError(RuntimeError):
    """Raised when a paper campaign needs intentionally unbundled artifacts."""


@dataclass(frozen=True)
class CampaignPlan:
    figure: str
    title: str
    status: str
    configuration: Mapping[str, object]
    requirements: Sequence[str]
    expected_outputs: Sequence[str]


PYTHIA_SHARED = {
    "revision": "step143000",
    "prompt": (
        "Neural tangent kernels describe how parameter updates change the "
        "output of a neural network."
    ),
    "tokens": 16,
    "batch": 1,
    "state": "stack every block output, excluding initial embedding",
    "parameters": "all except vocabulary output projection",
    "dtype": "float32 actions; float64 exact-trace accumulation",
    "budgets": [6, 12, 24, 48, 96],
    "repeats": 20,
    "seed": 20260825,
    "exact_chunk_size": 8,
    "hutchpp_split": "q=floor(m/6), r=floor((m-q)/2)",
    "one_sided": "plain independent Rademacher probes",
}


VERIFY_AGGREGATE_HASHES_ENV = "GENTK_TRACE_VERIFY_AGGREGATE_HASHES"

HELENA_MATCHED_FIELDS = (
    "rank",
    "checkpoint_step_mean",
    "ntk_alignment_mean",
    "relative_recurrent_change_mean",
    "hidden_alignment_mean",
    "checkpoint_step_sem",
    "ntk_alignment_sem",
    "relative_recurrent_change_sem",
    "hidden_alignment_sem",
)
HELENA_TRAJECTORY_FIELDS = (
    "rank",
    "progress_level",
    "checkpoint_step_mean",
    "ntk_alignment_mean",
    "hidden_alignment_mean",
    "relative_recurrent_change_mean",
    "ntk_effective_rank_mean",
    "checkpoint_step_sem",
    "ntk_alignment_sem",
    "hidden_alignment_sem",
    "relative_recurrent_change_sem",
    "ntk_effective_rank_sem",
)
FASHION_SUMMARY_FIELDS = (
    "student_size",
    "lambda",
    "final_train_accuracy_mean",
    "final_train_accuracy_sem",
    "final_train_ce_mean",
    "final_train_ce_sem",
    "final_test_accuracy_mean",
    "final_test_accuracy_sem",
    "final_test_accuracy_delta_mean",
    "final_test_accuracy_delta_sem",
    "best_accuracy_mean",
    "best_accuracy_sem",
    "best_accuracy_delta_mean",
    "best_accuracy_delta_sem",
    "final_test_ce_mean",
    "final_test_ce_sem",
    "final_test_ce_delta_mean",
    "final_test_ce_delta_sem",
    "test_ce_overfit_mean",
    "test_ce_overfit_sem",
    "test_ce_overfit_delta_mean",
    "test_ce_overfit_delta_sem",
    "final_accuracy_gap_mean",
    "final_accuracy_gap_sem",
    "final_ce_gap_mean",
    "final_ce_gap_sem",
    "final_accuracy_gap_delta_mean",
    "final_accuracy_gap_delta_sem",
    "final_ce_gap_delta_mean",
    "final_ce_gap_delta_sem",
    "final_ntk_alignment_mean",
    "final_ntk_alignment_sem",
    "final_ntk_alignment_delta_mean",
    "final_ntk_alignment_delta_sem",
    "best_accuracy_epoch_mean",
    "best_accuracy_epoch_sem",
    "minimum_test_ce_epoch_mean",
    "minimum_test_ce_epoch_sem",
    "near_interpolation_epoch_mean",
    "near_interpolation_epoch_sem",
    "interpolation_epoch_mean",
    "interpolation_epoch_sem",
    "max_accuracy_gap_mean",
    "max_accuracy_gap_sem",
    "max_accuracy_gap_epoch_mean",
    "max_accuracy_gap_epoch_sem",
    "max_ce_gap_mean",
    "max_ce_gap_sem",
    "max_ce_gap_epoch_mean",
    "max_ce_gap_epoch_sem",
    "accuracy_win_fraction",
)
FASHION_FOCUS_FIELDS = (
    "student_size",
    "lambda",
    "epoch",
    "test_accuracy_mean",
    "test_accuracy_sem",
    "test_accuracy_delta_pp_mean",
    "test_accuracy_delta_pp_sem",
    "test_ce_mean",
    "test_ce_sem",
    "test_ce_delta_mean",
    "test_ce_delta_sem",
    "ce_gap_mean",
    "ce_gap_sem",
    "ce_gap_delta_mean",
    "ce_gap_delta_sem",
    "accuracy_gap_mean",
    "accuracy_gap_sem",
    "accuracy_gap_delta_pp_mean",
    "accuracy_gap_delta_pp_sem",
    "train_accuracy_mean",
    "train_accuracy_sem",
    "ntk_alignment_mean",
    "ntk_alignment_sem",
)

# These hashes identify the five compact aggregate files used for the v2
# figures.  Schema-compatible regenerated aggregates remain accepted by
# default; set VERIFY_AGGREGATE_HASHES_ENV to require these frozen identities.
FROZEN_AGGREGATES = {
    "helena_matched": {
        "bytes": 3309,
        "sha256": "fcde31fa9b092a6433d0284c6e0121f9b98577653cc3262837c2772c3906242a",
    },
    "helena_trajectories": {
        "bytes": 47675,
        "sha256": "0019f3e4bdd48f994c6316f6e2c60a208fb74c6baa7212b9b72c4b9e6a337946",
    },
    "fashion_logits": {
        "bytes": 28716,
        "sha256": "e1ed83c0627021136cc9430503be6e285501e46a9c5dc877ba135cb791c9ddc1",
    },
    "fashion_hidden": {
        "bytes": 13020,
        "sha256": "3b4fc20c32e64052955634a7fdd6cf6c80fc3bfa1ec1831b7a59fb858ed38dcf",
    },
    "fashion_focus": {
        "bytes": 101790,
        "sha256": "833dc25d5387ebcfd93efd6516a1985f775033200e00f6136e418d594cdcef9d",
    },
}


PLANS: Dict[str, CampaignPlan] = {
    "1": CampaignPlan(
        figure="1",
        title="Paper overview and MLP/GRU speedup",
        status="partial-source",
        configuration={
            "numeric_sources": ["figure-2", "figure-7"],
            "summary_repeats": 50,
            "speedup_tolerances": "1e-2 through 1e-5",
        },
        requirements=(
            "The editable overview schematic was not recovered; the official v2 PDF is a manual composite.",
        ),
        expected_outputs=("figure_1.json",),
    ),
    "2": CampaignPlan(
        figure="2",
        title="GRU hidden-state NTK trace validation",
        status="runnable",
        configuration={
            "batch": 50,
            "timesteps": 15,
            "input_width": 10,
            "hidden_width": 64,
            "state_dimension": 48000,
            "parameter_count": 14592,
            "repeats": 50,
        },
        requirements=(
            "CPU for smoke; accelerator strongly recommended for paper preset.",
        ),
        expected_outputs=("figure_2.json",),
    ),
    "3": CampaignPlan(
        figure="3",
        title="Pythia-410M all-block hidden-state NTK trace",
        status="blocked-on-final-source",
        configuration=dict(
            PYTHIA_SHARED,
            model="EleutherAI/pythia-410m-deduped",
            blocks=24,
            width=1024,
            state_dimension=393216,
            parameter_count=353822720,
            exact_trace=2.2869e10,
            exact_seconds=8328.58,
        ),
        requirements=(
            "Verified final all-block runner and result CSVs are missing locally; the recovered Aug. 27 archive selects only the final hidden state.",
            "Hugging Face checkpoint EleutherAI/pythia-410m-deduped at step143000.",
            "A large-memory GPU (the paper used an NVIDIA L40S).",
        ),
        expected_outputs=("figure_3.json",),
    ),
    "4": CampaignPlan(
        figure="4",
        title="MNIST NTK norm, alignment, and effective rank",
        status="runnable-with-external-artifacts",
        configuration={
            "architecture": "784-256-256-10 (two hidden layers in source)",
            "test_examples": 512,
            "state_dimension": 5120,
            "training_epochs": 5,
            "training_optimizer": "Adam, lr=1e-3, batch=128",
            "repeats": 50,
            "metric_panel_a": "squared Frobenius norm",
        },
        requirements=(
            "GENTK_TRACE_MNIST_ROOT: MNIST raw IDX cache.",
            "GENTK_TRACE_MNIST_CHECKPOINT_DIR: directory containing model_init_0.pt and model_final_0.pt, or pass --train-figure4-checkpoints to regenerate them below the explicit output root.",
        ),
        expected_outputs=("figure_4.json",),
    ),
    "5": CampaignPlan(
        figure="5",
        title="High-resolution rich/lazy sequential-MNIST campaign",
        status="runnable-with-external-data",
        configuration={
            "hidden_units": 300,
            "ranks": [
                5,
                7,
                10,
                12,
                15,
                20,
                25,
                30,
                35,
                45,
                60,
                70,
                80,
                100,
                125,
                150,
                175,
                200,
                250,
                300,
            ],
            "seeds": [8021, 8022, 8023],
            "training_steps": 10000,
            "checkpoints_per_run": 101,
            "ntk_state": "final pre-readout hidden state on 20 balanced anchors",
            "ntk_parameter": "W_rec",
            "hutchpp_probes": 24,
            "estimator_repeats": 3,
            "probe_action_batch_size": 2,
            "matched_accuracy": 0.95,
            "source_modes": ["frozen", "generate"],
        },
        requirements=(
            "Frozen mode: GENTK_TRACE_HELENA_DATA containing first_95pct_summary.csv and accuracy_first_crossings_summary.csv.",
            "Generation mode: GENTK_TRACE_MNIST_ROOT pointing to raw MNIST IDX files; paper execution requires an explicit deterministic shard and confirmation.",
            "Raw generation keeps only the latest resumable training boundary per job; data, checkpoints, aggregates, and figures remain outside the repository.",
        ),
        expected_outputs=("figure_5_helena.png", "figure_5.json"),
    ),
    "6": CampaignPlan(
        figure="6",
        title="Fashion-MNIST teacher/student NTK regularization",
        status="raw-campaign-and-aggregate-renderer-runnable",
        configuration={
            "teacher": "784-512-10 logits; 784-512-512-10 hidden",
            "student": "784-128-10 logits; 784-128-128-10 hidden",
            "sizes": [250, 500, 1000],
            "logit_seeds": [7, 17, 27, 37, 47, 57],
            "hidden_seeds": [7, 27, 47],
            "hutchpp_probes": 12,
            "logit_lambda": 0.7,
            "hidden_lambda": 0.5,
            "focus_lambda": 0.4,
        },
        requirements=(
            "GENTK_TRACE_FASHION_ROOT: root containing runs/long_sweep, runs/hidden_sweep, and runs/lambda04_2000 aggregate CSVs.",
            "Raw generation uses GENTK_TRACE_FASHION_DATA_ROOT plus hash-verified logits and hidden teacher checkpoints; no downloads are attempted.",
        ),
        expected_outputs=("figure_6_fashion.png", "figure_6.json"),
    ),
    "7": CampaignPlan(
        figure="7",
        title="Deep-MLP output NTK trace validation",
        status="runnable",
        configuration={
            "batch": 50,
            "input_width": 100,
            "layers": 15,
            "hidden_width": 64,
            "state_dimension": 3200,
            "parameter_count": 64704,
            "repeats": 50,
        },
        requirements=("CPU for smoke; paper preset is substantially slower.",),
        expected_outputs=("figure_7.json",),
    ),
    "8": CampaignPlan(
        figure="8",
        title="Pythia-14M all-block hidden-state NTK trace",
        status="blocked-on-final-source",
        configuration=dict(
            PYTHIA_SHARED,
            model="EleutherAI/pythia-14m",
            blocks=6,
            width=128,
            state_dimension=12288,
            parameter_count=7628800,
            exact_trace=1.6038e10,
            exact_seconds=101.06,
        ),
        requirements=(
            "Verified final all-block runner and result CSVs are missing locally; the recovered Aug. 27 archive selects only the final hidden state.",
            "Hugging Face checkpoint EleutherAI/pythia-14m at step143000.",
            "An accelerator is recommended for the exact state-basis reference.",
        ),
        expected_outputs=("figure_8.json",),
    ),
}


def plan_for_figure(figure: str) -> CampaignPlan:
    try:
        return PLANS[str(int(figure))]
    except (KeyError, ValueError):
        raise ValueError("figure must be an integer from 1 through 8")


def _verify_frozen_hashes() -> bool:
    value = os.environ.get(VERIFY_AGGREGATE_HASHES_ENV, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def _read_rows(path: Path, fields: Sequence[str]) -> List[Dict[str, str]]:
    if not path.is_file():
        raise ExternalRequirementError("required aggregate is missing: " + str(path))
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        observed = tuple(reader.fieldnames or ())
        if observed != tuple(fields):
            raise ExternalRequirementError(
                "aggregate schema mismatch in {}: expected {}, found {}".format(
                    path, list(fields), list(observed)
                )
            )
        return list(reader)


def _aggregate_record(path: Path, label: str) -> Dict[str, object]:
    expected = FROZEN_AGGREGATES[label]
    digest = file_sha256(path)
    matches = digest == expected["sha256"] and path.stat().st_size == expected["bytes"]
    if _verify_frozen_hashes() and not matches:
        raise ExternalRequirementError(
            "aggregate identity mismatch for {}: expected {} bytes / {}, "
            "found {} bytes / {}".format(
                path,
                expected["bytes"],
                expected["sha256"],
                path.stat().st_size,
                digest,
            )
        )
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "frozen_bytes": expected["bytes"],
        "frozen_sha256": expected["sha256"],
        "matches_frozen_v2": matches,
    }


def _numeric_key(row: Mapping[str, str], fields: Sequence[str], path: Path):
    try:
        return tuple(float(row[field]) for field in fields)
    except (KeyError, TypeError, ValueError) as error:
        raise ExternalRequirementError(
            "aggregate contains a non-numeric grid key in {}: {}".format(path, fields)
        ) from error


def _validate_grid(
    path: Path, rows: Sequence[Mapping[str, str]], fields: Sequence[str], expected,
) -> None:
    observed = [_numeric_key(row, fields, path) for row in rows]
    if len(observed) != len(set(observed)):
        raise ExternalRequirementError(
            "aggregate grid contains duplicate {} keys: {}".format(fields, path)
        )
    observed_set = set(observed)
    expected_set = set(expected)
    if observed_set != expected_set:
        missing = sorted(expected_set - observed_set)
        extra = sorted(observed_set - expected_set)
        raise ExternalRequirementError(
            "aggregate grid mismatch in {} for {}: missing {}, extra {}".format(
                path, fields, missing[:8], extra[:8]
            )
        )


def _number(row: Mapping[str, str], key: str) -> float:
    return float(row[key])


def _configured_root(variable: str, description: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise ExternalRequirementError(
            description + " Set " + variable + " to the external artifact root."
        )
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise ExternalRequirementError(variable + " is not a directory: " + str(root))
    return root


def _helena_data(root: Path = None):
    root = (
        _configured_root(
            "GENTK_TRACE_HELENA_DATA",
            "Figure 5 needs the high-resolution hidden-NTK aggregate CSVs.",
        )
        if root is None
        else Path(root).expanduser().resolve()
    )
    if not root.is_dir():
        raise ExternalRequirementError(
            "Figure 5 aggregate root is not a directory: " + str(root)
        )
    matched_path = root / "first_95pct_summary.csv"
    trajectories_path = root / "accuracy_first_crossings_summary.csv"
    matched = _read_rows(matched_path, HELENA_MATCHED_FIELDS)
    trajectories = _read_rows(trajectories_path, HELENA_TRAJECTORY_FIELDS)
    ranks = tuple(float(value) for value in PLANS["5"].configuration["ranks"])
    progress = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.96)
    _validate_grid(matched_path, matched, ("rank",), ((rank,) for rank in ranks))
    _validate_grid(
        trajectories_path,
        trajectories,
        ("rank", "progress_level"),
        ((rank, level) for rank in ranks for level in progress),
    )
    inputs = {
        "matched": _aggregate_record(matched_path, "helena_matched"),
        "trajectories": _aggregate_record(trajectories_path, "helena_trajectories"),
    }
    return root, matched, trajectories, inputs


def render_helena(output_dir: Path, aggregate_root: Path = None) -> Dict[str, object]:
    """Render Figure 5 from compact external aggregates, never checkpoints."""

    root, matched, trajectories, inputs = _helena_data(aggregate_root)

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ExternalRequirementError(
            "Figure 5 rendering requires matplotlib (install gentk[research])."
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
    display_ranks = (5, 30, 100, 300)
    figure, axes = plt.subplots(1, 3, figsize=(7.35, 2.55))

    ordered = sorted(matched, key=lambda row: _number(row, "rank"))
    ranks = [_number(row, "rank") for row in ordered]
    for metric, color, marker, label in (
        ("hidden_alignment", "#4C78A8", "o", "Hidden-state Gram"),
        ("ntk_alignment", "#E45756", "s", "Hidden-state NTK"),
    ):
        axes[0].errorbar(
            ranks,
            [_number(row, metric + "_mean") for row in ordered],
            yerr=[_number(row, metric + "_sem") for row in ordered],
            color=color,
            marker=marker,
            markersize=2.7,
            linewidth=1.2,
            capsize=1.4,
            label=label,
        )
    axes[0].set(xlabel="Initialization rank", ylabel="Cosine alignment", ylim=(0, 1.02))
    axes[0].legend(frameon=False, fontsize=7)

    for rank, color in zip(display_ranks, colors):
        selected = sorted(
            (row for row in trajectories if int(float(row["rank"])) == rank),
            key=lambda row: _number(row, "progress_level"),
        )
        x = [_number(row, "progress_level") for row in selected]
        for axis, metric in (
            (axes[1], "ntk_alignment"),
            (axes[2], "ntk_effective_rank"),
        ):
            y = [_number(row, metric + "_mean") for row in selected]
            sem = [_number(row, metric + "_sem") for row in selected]
            axis.plot(x, y, color=color, linewidth=1.3, label=str(rank))
            axis.fill_between(
                x,
                [value - spread for value, spread in zip(y, sem)],
                [value + spread for value, spread in zip(y, sem)],
                color=color,
                alpha=0.12,
                linewidth=0,
            )
    axes[1].set(xlabel="Test accuracy", ylabel=r"$\cos(K_0,K_t)$", ylim=(0, 0.5))
    axes[1].legend(title="Rank", frameon=False, fontsize=7, ncol=2)
    axes[2].set(xlabel="Test accuracy", ylabel=r"$r_{\rm eff}(K_t)$", ylim=(0, 70))
    for label, axis in zip("ABC", axes):
        axis.text(-0.16, 1.06, label, transform=axis.transAxes, fontweight="bold")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    destination = output_dir / "figure_5_helena.png"
    figure.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {
        "figure": 5,
        "source_root": str(root),
        "matched_rows": len(matched),
        "trajectory_rows": len(trajectories),
        "inputs": inputs,
        "image": str(destination),
    }


def _select(rows, *, size=None, weight=None):
    selected = rows
    if size is not None:
        selected = [row for row in selected if int(float(row["student_size"])) == size]
    if weight is not None:
        selected = [
            row for row in selected if abs(float(row["lambda"]) - weight) < 1e-9
        ]
    return selected


def _fashion_data(root: Path = None):
    root = (
        Path(root).expanduser().resolve()
        if root is not None
        else _configured_root(
            "GENTK_TRACE_FASHION_ROOT",
            "Figure 6 needs the Fashion-MNIST aggregate sweep CSVs.",
        )
    )
    long_path = root / "runs/long_sweep/long_summary.csv"
    hidden_path = root / "runs/hidden_sweep/hidden_summary.csv"
    focus_path = root / "runs/lambda04_2000/lambda04_trajectory_summary.csv"
    long_summary = _read_rows(long_path, FASHION_SUMMARY_FIELDS)
    hidden_summary = _read_rows(hidden_path, FASHION_SUMMARY_FIELDS)
    focus = _read_rows(focus_path, FASHION_FOCUS_FIELDS)
    sizes = (250.0, 500.0, 1000.0)
    _validate_grid(
        long_path,
        long_summary,
        ("student_size", "lambda"),
        (
            (size, weight)
            for size in sizes
            for weight in (0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
        ),
    )
    _validate_grid(
        hidden_path,
        hidden_summary,
        ("student_size", "lambda"),
        ((size, weight) for size in sizes for weight in (0.0, 0.1, 0.3, 0.5, 0.7)),
    )
    epochs = (1.0,) + tuple(float(value) for value in range(25, 2001, 25))
    _validate_grid(
        focus_path,
        focus,
        ("student_size", "lambda", "epoch"),
        (
            (size, weight, epoch)
            for size in (250.0, 500.0)
            for weight in (0.0, 0.4)
            for epoch in epochs
        ),
    )
    inputs = {
        "logits": _aggregate_record(long_path, "fashion_logits"),
        "hidden": _aggregate_record(hidden_path, "fashion_hidden"),
        "focus": _aggregate_record(focus_path, "fashion_focus"),
    }
    return root, long_summary, hidden_summary, focus, inputs


def preflight_aggregate_figures(figures: Sequence[str]) -> Dict[str, object]:
    """Validate every selected aggregate source before a renderer writes."""

    records = {}
    if "5" in figures:
        root, matched, trajectories, inputs = _helena_data()
        records["5"] = {
            "source_root": str(root),
            "matched_rows": len(matched),
            "trajectory_rows": len(trajectories),
            "inputs": inputs,
        }
    if "6" in figures:
        root, long_summary, hidden_summary, focus, inputs = _fashion_data()
        records["6"] = {
            "source_root": str(root),
            "long_rows": len(long_summary),
            "hidden_rows": len(hidden_summary),
            "focus_rows": len(focus),
            "inputs": inputs,
        }
    return records


def render_fashion(output_dir: Path, aggregate_root: Path = None) -> Dict[str, object]:
    """Render Figure 6 and recover its table from external aggregate CSVs."""

    root, long_summary, hidden_summary, focus, inputs = _fashion_data(aggregate_root)
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ExternalRequirementError(
            "Figure 6 rendering requires matplotlib (install gentk[research])."
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {250: "#0072B2", 500: "#D55E00", 1000: "#009E73"}
    markers = {250: "o", 500: "s", 1000: "^"}
    figure, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))
    for size in (250, 500, 1000):
        rows = sorted(
            (
                row
                for row in _select(long_summary, size=size)
                if float(row["lambda"]) < 1
            ),
            key=lambda row: float(row["lambda"]),
        )
        x = [_number(row, "lambda") for row in rows]
        y = [_number(row, "final_test_accuracy_delta_mean") for row in rows]
        sem = [_number(row, "final_test_accuracy_delta_sem") for row in rows]
        axes[0].plot(
            x, y, color=colors[size], marker=markers[size], label="N=" + str(size)
        )
        axes[0].fill_between(
            x,
            [value - spread for value, spread in zip(y, sem)],
            [value + spread for value, spread in zip(y, sem)],
            color=colors[size],
            alpha=0.14,
            linewidth=0,
        )
    axes[0].axhline(0, color="0.45", linewidth=1)
    axes[0].set(xlabel=r"NTK weight $\lambda$", ylabel="Test-accuracy gain vs. CE (pp)")
    axes[0].legend(frameon=False)

    for weight, label, color in (
        (0.0, "CE only", "#303030"),
        (0.4, r"CE + NTK ($\lambda=0.4$)", "#D55E00"),
    ):
        rows = sorted(
            _select(focus, size=500, weight=weight), key=lambda row: float(row["epoch"])
        )
        x = [_number(row, "epoch") for row in rows]
        y = [_number(row, "ntk_alignment_mean") for row in rows]
        sem = [_number(row, "ntk_alignment_sem") for row in rows]
        axes[1].plot(x, y, color=color, label=label)
        axes[1].fill_between(
            x,
            [value - spread for value, spread in zip(y, sem)],
            [value + spread for value, spread in zip(y, sem)],
            color=color,
            alpha=0.14,
            linewidth=0,
        )
    axes[1].set(
        xlabel="Epoch", ylabel="Teacher-student NTK alignment", ylim=(0.79, 1.005)
    )
    axes[1].legend(frameon=False)

    for size in (250, 500):
        rows = sorted(
            _select(focus, size=size, weight=0.4), key=lambda row: float(row["epoch"])
        )
        x = [_number(row, "epoch") for row in rows]
        y = [_number(row, "test_accuracy_delta_pp_mean") for row in rows]
        sem = [_number(row, "test_accuracy_delta_pp_sem") for row in rows]
        axes[2].plot(x, y, color=colors[size], label="N=" + str(size))
        axes[2].fill_between(
            x,
            [value - spread for value, spread in zip(y, sem)],
            [value + spread for value, spread in zip(y, sem)],
            color=colors[size],
            alpha=0.16,
            linewidth=0,
        )
    axes[2].axhline(0, color="0.45", linewidth=1)
    axes[2].set(xlabel="Epoch", ylabel="Test-accuracy gain vs. CE (pp)")
    axes[2].legend(frameon=False)
    for label, axis in zip("ABC", axes):
        axis.text(-0.15, 1.08, label, transform=axis.transAxes, fontweight="bold")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    destination = output_dir / "figure_6_fashion.png"
    figure.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    table = []
    for space, rows, weight, seeds in (
        ("logits", long_summary, 0.7, 6),
        ("hidden", hidden_summary, 0.5, 3),
    ):
        for size in (250, 500, 1000):
            selected = _select(rows, size=size, weight=weight)
            if len(selected) != 1:
                raise ExternalRequirementError(
                    "Fashion aggregate does not have one row for "
                    + repr((space, size, weight))
                )
            row = selected[0]
            table.append(
                {
                    "ntk_space": space,
                    "lambda": weight,
                    "examples": size,
                    "test_accuracy_gain_pp": _number(
                        row, "final_test_accuracy_delta_mean"
                    ),
                    "sem_pp": _number(row, "final_test_accuracy_delta_sem"),
                    "paired_wins": str(
                        int(round(seeds * _number(row, "accuracy_win_fraction")))
                    )
                    + "/"
                    + str(seeds),
                }
            )
    return {
        "figure": 6,
        "source_root": str(root),
        "inputs": inputs,
        "image": str(destination),
        "result_table": table,
    }


def blocked_pythia(figure: str) -> None:
    plan = PLANS[figure]
    raise ExternalRequirementError(
        "Figure "
        + figure
        + " is intentionally blocked: "
        + " ".join(plan.requirements)
        + " The exact configuration is emitted by --dry-run; do not substitute "
        + "the recovered final-layer-only archive for the v2 all-block state."
    )
