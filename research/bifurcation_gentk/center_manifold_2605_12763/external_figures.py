"""Source-only renderers for the bifurcation paper's external-data figures.

The large training runs stay outside this repository.  This module owns the
small amount of paper-specific loading and plotting needed to turn those runs
into raw numerical panels.  It never imports the historical experiment trees,
and it never writes beside the inputs.

Figures 1, 4, and 5 are source reconstructions: their numerical inputs are
frozen, while the final Inkscape composition is intentionally out of scope.
Figure 6 is an audit renderer because the published overlay compares two
different continuation parameters.  Its ``corrected-fixation`` mode uses the
post-paper fixation-input continuation and labels that lineage explicitly.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from research._io import file_sha256


class ExternalInputError(RuntimeError):
    """Raised when a documented external input is absent or has drifted."""


@dataclass(frozen=True)
class ExternalRoots:
    """Explicit locations of frozen paper runs.

    Provenance paths belong in ``FIGURE_MAP.md``; runtime callers must supply
    their own local paths through the reproduction CLI or its environment
    variables.
    """

    figure1: Path
    paired: Path
    figure6: Path


@dataclass(frozen=True)
class InputRequirement:
    path: Path
    role: str
    size: Optional[int] = None
    sha256: Optional[str] = None


def _requirement(
    root: Path,
    relative: str,
    role: str,
    size: Optional[int] = None,
    sha256: Optional[str] = None,
) -> InputRequirement:
    return InputRequirement(root / relative, role, size, sha256)


def _paired_history_requirements(root: Path) -> Tuple[InputRequirement, ...]:
    """Frozen three-stage SGD chain shared by Figures 4 and 5."""
    entries = (
        (
            "long_100k/equal_joint",
            161441,
            "94942c195acb92fcd2e161060d479a1a11d421cce3796ec0575efb65cd81a4cb",
            552368,
            "bf7b42dc9d2aa4b981ab07b5ea39819acd86992440383e2a7ec017f13d20bf9c",
        ),
        (
            "long_500k/equal_joint_continued_from_100k",
            64042,
            "6272ee03d9cb1d26cb506f87cbb3c1c4263c056a6d13511f083f06d71292743b",
            569648,
            "9f5b36ca52671b5629734215d9665d906e34be46b84664f402ae502532b4c404",
        ),
        (
            "long_2m/equal_joint_continued_from_500k",
            247846,
            "c137dce8c4248d993b565f9d6017621270a30263efb6690e2109ebce929f403d",
            569648,
            "650c6fd76a8dc82f54b320deeb39e4ec82ed8a2a56054d8628b000a4746daea6",
        ),
    )
    requirements = []
    for directory, log_size, log_hash, context_size, context_hash in entries:
        requirements.extend(
            (
                _requirement(
                    root,
                    directory + "/training_log.csv",
                    "chained SGD history",
                    log_size,
                    log_hash,
                ),
                _requirement(
                    root,
                    directory + "/run_context.pt",
                    "resume-chain metadata",
                    context_size,
                    context_hash,
                ),
            )
        )
    return tuple(requirements)


def requirements_for_figure(
    figure: int,
    roots: ExternalRoots,
    *,
    figure6_lineage: str = "paper-audit",
    include_heavy_pca: bool = False,
) -> Tuple[InputRequirement, ...]:
    """Return the minimal frozen-input contract for one external figure."""
    if figure == 1:
        snapshots = (
            (
                "snapshot_step_002860.pt",
                5094,
                "f66bce5002556df1e57adbe32f34b419edca982ee197a30d0552590ee496ba71",
            ),
            (
                "snapshot_step_002900.pt",
                5094,
                "487333c8e2b920186dbe6b1a44b4663ff24ba9993dc8f9636a304e430fde04ca",
            ),
            (
                "snapshot_step_002920.pt",
                6630,
                "b1317c699f2f29ecefd534e44c2b1227410f88d4024dea8b79819507aeb879dd",
            ),
            (
                "snapshot_step_002940.pt",
                6630,
                "f0e4e85d2c5a63483f4a31342bc4bd8b55e624ac9bf3dde27952f081507ed70c",
            ),
            (
                "snapshot_step_003000.pt",
                6630,
                "340f5e529b4ac87818f125dca4af61179ae9cccfaca68d3c2cb8951635ea1ea1",
            ),
            (
                "snapshot_step_007999.pt",
                11302,
                "daf617c0ed6749b853c41d895ed6b967e207182b8966a67ccd21f5b567c62f37",
            ),
        )
        return (
            _requirement(
                roots.figure1,
                "model_snapshots/run_context.pt",
                "student/teacher task and initial conditions",
                859824,
                "c29390105861c3027f428709650d867053045dfba6c4300ecf4b6b0ae4ccb4ec",
            ),
            _requirement(
                roots.figure1,
                "model_snapshots/snapshot_index.jsonl",
                "snapshot metrics and file index",
                96001,
                "30e1c1c1b3aa393da80195ddaad04b58c0b8b0a4da25069eda4c1c4eed1c797c",
            ),
        ) + tuple(
            _requirement(
                roots.figure1,
                "model_snapshots/" + filename,
                "phase/final snapshot used by the clean renderer",
                size,
                digest,
            )
            for filename, size, digest in snapshots
        )
    if figure == 4:
        checkpoints = (
            (
                "long_100k/equal_joint/snapshots/step_0000000.pt",
                19703,
                "1c53354a8668f13e02a566a1dd072b6ee727c7599386242796bc4b9185a12579",
            ),
            (
                "long_100k/equal_joint/snapshots/step_0008800.pt",
                19703,
                "7d77569bca50ce34cf75f441cc37f5dc669559be1808326d29ffab165f206a09",
            ),
            (
                "long_100k/equal_joint/snapshots/step_0075000.pt",
                19703,
                "078e259b7f65ea6eece7291036762d3b15111d0716c1bb79013c3f4a95518a38",
            ),
            (
                "diagnostic_replay_500k/snapshots/step_0150000.pt",
                19895,
                "dbe80da0ef8944b4bc4e300c6cf4c82197e6dddd2060a661a1cea13c9af3abeb",
            ),
            (
                "long_2m/equal_joint_continued_from_500k/snapshots/step_1999999.pt",
                19895,
                "3d37cb220f419c6af21190537409ee769ed253c2c6580c5540f9de15e321ec4a",
            ),
        )
        return (
            (
                _requirement(
                    roots.paired,
                    "run_context.pt",
                    "paired-motif task context",
                    552368,
                    "d28773906de0bebd09e10c2f8f14d79e8ff8d8e9494451cd8aab71d64d667b7e",
                ),
                _requirement(
                    roots.paired,
                    "paper_testable_criteria/operator_checkpoint_metrics.csv",
                    "operator measurements",
                    38134,
                    "73cfecf509b03cb5911d449051df6cda1ecc7f2f9218755a42b66b78faaff459",
                ),
                _requirement(
                    roots.paired,
                    "paper_testable_criteria/large_loss_events/operator_checkpoint_metrics.csv",
                    "local-prediction event measurements",
                    18265,
                    "c161ead6fde51de64769f63dcadeb8e5ee80af51fa352be88ee1d99dd40f9e30",
                ),
                _requirement(
                    roots.paired,
                    "bifurcation_continuation_full_2m/"
                    "fixed_point_branches_first_240k_resolved.csv",
                    "resolved fine fixed-point branches",
                    2136285,
                    "2355dba40dc47b58ca778a45a0a97155e3150258a0a9cab815adef961bb9ac0c",
                ),
            )
            + _paired_history_requirements(roots.paired)
            + tuple(
                _requirement(
                    roots.paired,
                    filename,
                    "dynamics checkpoint used by the clean renderer",
                    size,
                    digest,
                )
                for filename, size, digest in checkpoints
            )
        )
    if figure == 5:
        base = "low_rank_natgrad/orbit_jaggedness_diagnostics/" "true_residual_natgrad"
        return _paired_history_requirements(roots.paired) + (
            _requirement(
                roots.paired,
                base + "/rank_1/training_log.csv",
                "rank-one residual-Gauss--Newton log",
                496176,
                "d9a503ac2a992e63b38457eea347b3c536b2418e9d911b7680a83a7afa71210f",
            ),
            _requirement(
                roots.paired,
                base + "/rank_3/training_log.csv",
                "rank-three residual-Gauss--Newton log",
                515231,
                "a18d31b1cb1ac9577f02ad56e4bec6bd9d9a9f6ef67168313b9ae8fb57e131a9",
            ),
        )
    if figure == 6:
        base = roots.figure6 / "figures_fps_bifs"
        branch = (
            "memory_context_backward_all_loopdetect/backward_branches.npz"
            if figure6_lineage == "paper-audit"
            else "memorypro_fixation_loopdetect/fixation_loopdetect_branches.npz"
        )
        requirements = [
            _requirement(
                base,
                "all_tasks_context_fixation_ntk/all_tasks_context_fixation_ntk.npz",
                "all-task context-input GeNTK norms",
                12530,
                "049227086b9fba1f475ed5255a97b12234e2a6c0841f9c0df7644aa2b0917ef6",
            ),
            _requirement(
                base,
                branch,
                "fixed-point continuation branches",
                14195984 if figure6_lineage == "paper-audit" else 2463720,
                (
                    "5ac5c4cccfe84fa75c17d254cadc7952539f431672b5a9b5707ef36ac3edacca"
                    if figure6_lineage == "paper-audit"
                    else "5deac41a5b29e94a575ce3efb6f1712f45aa93abfa1276babdf2973e0fab3901"
                ),
            ),
            _requirement(
                base,
                "memorypro_trajectory_theta_gain/"
                "memorypro_trajectory_theta_gain.npz",
                "MemoryPro trajectory and GeNTK sweep",
                469920767,
                "d8ffb3fef23f9b4de1e9ac6724f19cd5676264a822a1096edd1b4d235f1d970f",
            ),
        ]
        return tuple(requirements)
    raise ValueError("external figure must be 1, 4, 5, or 6")


def inspect_requirements(
    requirements: Iterable[InputRequirement], verify_hashes: bool = False
) -> List[dict]:
    """Inspect inputs without loading scientific arrays or writing output."""
    records = []
    for requirement in requirements:
        path = requirement.path.expanduser().resolve()
        exists = path.is_file()
        actual_size = path.stat().st_size if exists else None
        size_ok = exists and (
            requirement.size is None or actual_size == requirement.size
        )
        actual_hash = None
        hash_ok = None
        if exists and verify_hashes and requirement.sha256:
            actual_hash = file_sha256(path)
            hash_ok = actual_hash == requirement.sha256
        records.append(
            {
                "path": str(path),
                "role": requirement.role,
                "exists": exists,
                "expected_size": requirement.size,
                "actual_size": actual_size,
                "size_ok": size_ok,
                "expected_sha256": requirement.sha256,
                "actual_sha256": actual_hash,
                "sha256_ok": hash_ok,
            }
        )
    return records


def validate_requirements(
    requirements: Iterable[InputRequirement], verify_hashes: bool = False
) -> List[dict]:
    records = inspect_requirements(requirements, verify_hashes=verify_hashes)
    failures = [
        record
        for record in records
        if not record["exists"] or not record["size_ok"] or record["sha256_ok"] is False
    ]
    if failures:
        details = "; ".join(
            "{} ({})".format(record["path"], record["role"]) for record in failures
        )
        raise ExternalInputError("missing or mismatched external input(s): " + details)
    return records


def _torch_load(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch before ``weights_only``.
        return torch.load(path, map_location="cpu")


def _numeric_csv(path: Path) -> Dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    data = np.atleast_1d(data)
    return {name: np.atleast_1d(data[name]) for name in data.dtype.names}


def _save_figure(fig, output_dir: Path, stem: str) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix, kwargs in (("png", {"dpi": 240}), ("pdf", {})):
        path = output_dir / (stem + "." + suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        written.append(path)
    return written


def _style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _rollout(weight: np.ndarray, bias: np.ndarray, initial: np.ndarray, steps: int):
    state = np.asarray(initial, dtype=np.float64).copy()
    trajectory = []
    for _ in range(steps):
        state = np.tanh(state) @ weight.T + bias
        trajectory.append(state.copy())
    return np.stack(trajectory, axis=1)


def _snapshot_rows(root: Path) -> List[dict]:
    directory = root / "model_snapshots"
    rows = []
    with (directory / "snapshot_index.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                row["step"] = int(row["step"])
                path = Path(row["path"])
                row["path"] = path if path.is_absolute() else directory / path
                rows.append(row)
    return sorted(rows, key=lambda row: row["step"])


def _nearest_row(rows: Sequence[dict], step: int) -> dict:
    return min(rows, key=lambda row: abs(int(row["step"]) - int(step)))


def _figure1_bifurcation_step(rows: Sequence[dict]) -> int:
    """Locate the first fixed-point count change in a frozen or new run."""

    if not rows:
        raise ExternalInputError("Figure 1 snapshot index is empty")
    initial = (
        int(rows[0].get("n_stable", 0)),
        int(rows[0].get("n_unstable", 0)),
    )
    for row in rows[1:]:
        counts = (
            int(row.get("n_stable", 0)),
            int(row.get("n_unstable", 0)),
        )
        if counts != initial:
            return int(row["step"])
    # Tiny smoke runs need not cross the paper bifurcation.  A centered panel
    # still exercises the same renderer without claiming a scientific event.
    return int(rows[len(rows) // 2]["step"])


def _phase_field(weight, bias, limit=2.5, points=25):
    values = np.linspace(-limit, limit, points)
    x_grid, y_grid = np.meshgrid(values, values)
    hidden = weight.shape[0]
    states = np.zeros((points * points, hidden), dtype=np.float64)
    states[:, 0] = x_grid.reshape(-1)
    states[:, 1] = y_grid.reshape(-1)
    change = np.tanh(states) @ weight.T + bias - states
    return (
        x_grid,
        y_grid,
        change[:, 0].reshape(points, points),
        change[:, 1].reshape(points, points),
    )


def reproduce_figure1(root: Path, output_dir: Path) -> List[Path]:
    """Reconstruct the source-driven numerical content behind Figure 1."""
    import matplotlib.pyplot as plt

    _style()
    rows = _snapshot_rows(root)
    context = _torch_load(root / "model_snapshots/run_context.pt")
    bifurcation_step = _figure1_bifurcation_step(rows)
    final = _torch_load(rows[-1]["path"])

    fig = plt.figure(figsize=(14.5, 7.2), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=(1.0, 0.92))
    top = outer[0].subgridspec(1, 3, wspace=0.22)

    steps = np.array([row["step"] for row in rows])
    loss = np.array([row.get("loss", np.nan) for row in rows], dtype=float)
    entropy_rank = np.array(
        [row.get("Theta_erank", np.nan) for row in rows], dtype=float
    )
    ax = fig.add_subplot(top[0, 0])
    ax.plot(steps, loss, color="#252525", lw=2.0)
    ax.axvline(bifurcation_step, color="#7B2CBF", ls="--", lw=1.2)
    ax.set(yscale="log", xlabel="SGD step", ylabel="MSE", title="Student training")
    ax.text(-0.12, 1.05, "A", transform=ax.transAxes, fontweight="bold", fontsize=14)

    ax = fig.add_subplot(top[0, 1])
    ax.plot(steps, entropy_rank, color="#2878B5", lw=2.0)
    ax.axvline(bifurcation_step, color="#7B2CBF", ls="--", lw=1.2)
    ax.set(
        xlabel="SGD step",
        ylabel=r"entropy effective rank $\exp H$",
        title="GeNTK concentration",
    )
    ax.text(-0.12, 1.05, "B", transform=ax.transAxes, fontweight="bold", fontsize=14)

    initial = context["h0"].detach().cpu().numpy()
    teacher = context["H_teacher"].detach().cpu().numpy()
    student = _rollout(
        final["W"].detach().cpu().numpy(),
        final["b"].detach().cpu().numpy(),
        initial,
        teacher.shape[1],
    )
    ax = fig.add_subplot(top[0, 2])
    for index in np.linspace(0, len(initial) - 1, 18, dtype=int):
        ax.plot(
            teacher[index, :, 0],
            teacher[index, :, 1],
            color="#159D72",
            alpha=0.25,
            lw=0.8,
        )
        ax.plot(
            student[index, :, 0],
            student[index, :, 1],
            color="#7B2CBF",
            alpha=0.25,
            lw=0.8,
        )
    ax.plot([], [], color="#159D72", label="teacher")
    ax.plot([], [], color="#7B2CBF", label="trained student")
    ax.set(xlabel=r"$h_1$", ylabel=r"$h_2$", title="Matched trajectories")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False)
    ax.text(-0.12, 1.05, "C", transform=ax.transAxes, fontweight="bold", fontsize=14)

    bottom = outer[1].subgridspec(1, 5, wspace=0.18)
    targets = [
        bifurcation_step - 60,
        bifurcation_step - 20,
        bifurcation_step,
        bifurcation_step + 20,
        bifurcation_step + 80,
    ]
    used = []
    for column, target in enumerate(targets):
        row = _nearest_row(rows, target)
        snapshot = _torch_load(row["path"])
        used.append(int(snapshot["step"]))
        weight = snapshot["W"].detach().cpu().numpy()
        bias = snapshot["b"].detach().cpu().numpy()
        x_grid, y_grid, u, v = _phase_field(weight, bias)
        ax = fig.add_subplot(bottom[0, column])
        ax.streamplot(
            x_grid, y_grid, u, v, density=0.85, linewidth=0.65, arrowsize=0.65
        )
        for fixed_point in snapshot.get("fps", []):
            point = np.asarray(fixed_point["point"])
            marker = "o" if fixed_point.get("kind") == "stable" else "x"
            ax.scatter(point[0], point[1], c="black", marker=marker, s=28)
        ax.set(
            xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), title="step {}".format(snapshot["step"])
        )
        ax.set_aspect("equal", adjustable="box")
        if column == 0:
            ax.set_ylabel(r"$h_2$")
            ax.text(
                -0.2, 1.08, "D", transform=ax.transAxes, fontweight="bold", fontsize=14
            )
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(r"$h_1$")

    fig.suptitle(
        "Figure 1 numerical reconstruction (v8 manual composition unavailable)"
    )
    written = _save_figure(fig, output_dir, "figure_1_source_reconstruction")
    plt.close(fig)
    manifest = output_dir / "figure_1_source_reconstruction.json"
    manifest.write_text(
        json.dumps(
            {
                "lineage": "last code-generated v7 numerical source",
                "source_root": str(root.resolve()),
                "paper_composite": "manual v8; not reconstructed byte-for-byte",
                "bifurcation_step": bifurcation_step,
                "phase_snapshot_steps": used,
                "effective_rank_definition": "exp(spectral entropy)",
            },
            indent=2,
        )
        + "\n"
    )
    return written + [manifest]


def _resolve_resume_source(root: Path, parent: str) -> Path:
    candidate = Path(parent)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    parts = candidate.parts
    if root.name in parts:
        index = parts.index(root.name)
        candidate = root.joinpath(*parts[index + 1 :])
    else:
        candidate = root / candidate
    return candidate


def _history_chain(root: Path, source: Path) -> Dict[str, np.ndarray]:
    chain = []
    current = source
    seen = set()
    while current not in seen:
        seen.add(current)
        log = current / "training_log.csv"
        if not log.is_file():
            raise ExternalInputError("missing chained training log: " + str(log))
        chain.append(_numeric_csv(log))
        context_path = current / "run_context.pt"
        if not context_path.is_file():
            break
        parent = _torch_load(context_path).get("resume_source")
        if not parent:
            break
        current = _resolve_resume_source(root, str(parent))
    chain.reverse()
    history = chain[0]
    for newer in chain[1:]:
        keep = history["step"] < newer["step"][0]
        history = {
            key: np.concatenate((history[key][keep], newer[key]))
            for key in set(history).intersection(newer)
        }
    return history


def _paired_checkpoint_paths(root: Path) -> Dict[int, Path]:
    directories = (
        "long_100k/equal_joint/snapshots",
        "long_500k/equal_joint_continued_from_100k/snapshots",
        "long_2m/equal_joint_continued_from_500k/snapshots",
        "diagnostic_replay_500k/snapshots",
    )
    paths: Dict[int, Path] = {}
    for relative in directories:
        for path in (root / relative).glob("step_*.pt"):
            match = re.search(r"step_(\d+)\.pt$", path.name)
            if match:
                paths[int(match.group(1))] = path
    return paths


def _nearest_checkpoint(paths: Mapping[int, Path], step: int):
    selected = min(paths, key=lambda value: abs(value - step))
    checkpoint = _torch_load(paths[selected])
    return selected, checkpoint


def _plot_paired_task(ax, context) -> None:
    fixed_color, orbit_color = "#7B2CBF", "#159D72"
    h0 = context["h0"].detach().cpu().numpy()
    target = context["target"].detach().cpu().numpy()
    fixed = np.flatnonzero(context["fp_mask"].detach().cpu().numpy().astype(bool))
    orbit = np.flatnonzero(context["orbit_mask"].detach().cpu().numpy().astype(bool))
    for index in fixed[:2]:
        path = np.vstack((h0[index, :2], target[index, :, :2]))
        ax.plot(path[:, 0], path[:, 1], color=fixed_color, alpha=0.55)
    for index in orbit[:8:2]:
        path = np.vstack((h0[index, :2], target[index, :, :2]))
        ax.plot(path[:, 0], path[:, 1], color=orbit_color, alpha=0.5)
    points = context["fp_target_points"].detach().cpu().numpy()
    ax.scatter(points[:, 0], points[:, 1], marker="*", s=55, color=fixed_color)
    radius = float(context["orbit_target_radius"])
    angle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(radius * np.cos(angle), radius * np.sin(angle), color=orbit_color, ls="--")
    ax.set(title="Joint task", xlabel="readout 1", ylabel="readout 2")
    ax.set_aspect("equal", adjustable="box")


def _plot_paired_dynamics(ax, context, checkpoint, step: int) -> None:
    fixed_color, orbit_color = "#7B2CBF", "#159D72"
    h0 = context["h0"].detach().cpu().numpy()
    fixed = np.flatnonzero(context["fp_mask"].detach().cpu().numpy().astype(bool))
    orbit = np.flatnonzero(context["orbit_mask"].detach().cpu().numpy().astype(bool))
    paths = _rollout(
        checkpoint["W"].detach().cpu().numpy(),
        checkpoint["b"].detach().cpu().numpy(),
        h0,
        120,
    )
    for index in fixed:
        ax.plot(
            paths[index, :, 0],
            paths[index, :, 1],
            color=fixed_color,
            alpha=0.22,
            lw=0.7,
        )
    for index in orbit:
        ax.plot(
            paths[index, :, 0],
            paths[index, :, 1],
            color=orbit_color,
            alpha=0.22,
            lw=0.7,
        )
    ax.set(
        title=(
            "{:.1f}k".format(step / 1000)
            if step < 1_000_000
            else "{:.0f}M".format(step / 1_000_000)
        )
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def reproduce_figure4(root: Path, output_dir: Path) -> List[Path]:
    """Rebuild all seven raw numerical panels, in final-paper order."""
    import matplotlib.pyplot as plt

    _style()
    context = _torch_load(root / "run_context.pt")
    history = _history_chain(root, root / "long_2m/equal_joint_continued_from_500k")
    metrics = _numeric_csv(
        root / "paper_testable_criteria/operator_checkpoint_metrics.csv"
    )
    events = _numeric_csv(
        root
        / "paper_testable_criteria/large_loss_events/operator_checkpoint_metrics.csv"
    )
    branches = _numeric_csv(
        root / "bifurcation_continuation_full_2m/"
        "fixed_point_branches_first_240k_resolved.csv"
    )
    checkpoints = _paired_checkpoint_paths(root)

    fig = plt.figure(figsize=(15.2, 10.0), constrained_layout=True)
    outer = fig.add_gridspec(3, 1, height_ratios=(1.0, 0.72, 0.95))
    top = outer[0].subgridspec(1, 3, wspace=0.2)
    bottom = outer[2].subgridspec(1, 3, wspace=0.2)

    axes = []
    ax = fig.add_subplot(top[0, 0])
    axes.append(ax)
    _plot_paired_task(ax, context)

    ax = fig.add_subplot(top[0, 1])
    axes.append(ax)
    keep = history["step"] >= 100
    for key, color, label in (
        ("loss", "#252525", "total"),
        ("loss_task_fp", "#7B2CBF", "fixed points"),
        ("loss_task_orbit", "#159D72", "orbit"),
    ):
        ax.plot(history["step"][keep], history[key][keep], color=color, label=label)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="SGD step",
        ylabel="MSE",
        title="Joint training",
    )
    ax.legend(frameon=False)

    ax = fig.add_subplot(top[0, 2])
    axes.append(ax)
    for branch_id in np.unique(branches["branch_id"]):
        indices = np.flatnonzero(branches["branch_id"] == branch_id)
        order = indices[np.argsort(branches["step"][indices])]
        if len(order) < 2:
            continue
        stable = branches["stable"][order].astype(bool)
        cuts = (
            np.flatnonzero(
                (np.diff(branches["step"][order]) > 1000)
                | (np.diff(stable.astype(int)) != 0)
            )
            + 1
        )
        for section in np.split(order, cuts):
            if len(section) > 1:
                is_stable = bool(branches["stable"][section[0]])
                ax.plot(
                    branches["step"][section],
                    branches["readout_1"][section],
                    color="black",
                    ls="-" if is_stable else "--",
                    alpha=0.75,
                )
    ax.set(xlabel="SGD step", ylabel="readout 1", title="Fixed-point branches")

    middle = outer[1].subgridspec(1, 5, wspace=0.08)
    requested = (0, 8800, 75000, 150000, 1999999)
    used = []
    for column, step in enumerate(requested):
        ax = fig.add_subplot(middle[0, column])
        selected, checkpoint = _nearest_checkpoint(checkpoints, step)
        used.append(selected)
        _plot_paired_dynamics(ax, context, checkpoint, selected)
        if column == 0:
            ax.set_ylabel("readout 2")
        if column == 2:
            ax.set_xlabel("readout 1")

    ax = fig.add_subplot(bottom[0, 0])
    axes.append(ax)
    order = np.argsort(metrics["step"])
    ax.plot(
        metrics["step"][order],
        metrics["operator_effective_rank"][order],
        "o-",
        ms=2.5,
        color="#7B2CBF",
    )
    ax.set_xscale("symlog", linthresh=1000)
    ax.set(
        xlabel="SGD step",
        ylabel="participation-ratio rank",
        title="GeNTK effective rank",
    )

    ax = fig.add_subplot(bottom[0, 1])
    axes.append(ax)
    ax.plot(
        metrics["step"][order],
        metrics["field_top1_energy_fraction"][order],
        "o-",
        ms=2.4,
        label="first direction",
    )
    ax.plot(
        metrics["step"][order],
        metrics["field_top2_energy_fraction"][order],
        "o-",
        ms=2.4,
        label="first two",
    )
    ax.set_xscale("symlog", linthresh=1000)
    ax.set(
        xlabel="SGD step",
        ylabel="field-energy fraction",
        title="Dominant state directions",
    )
    ax.legend(frameon=False)

    ax = fig.add_subplot(bottom[0, 2])
    axes.append(ax)
    for suffix, color, marker, label in (
        ("fp", "#7B2CBF", "o", "fixed point"),
        ("orbit", "#159D72", "s", "orbit"),
    ):
        predicted = -0.002 * events["exact_rate_" + suffix]
        observed = -events["one_step_delta_" + suffix]
        finite = np.isfinite(predicted) & np.isfinite(observed)
        ax.scatter(
            predicted[finite],
            observed[finite],
            s=26,
            color=color,
            marker=marker,
            label=label,
        )
    values = np.concatenate(
        [line.get_offsets().data.reshape(-1) for line in ax.collections]
    )
    extent = 10 ** math.ceil(math.log10(max(float(np.nanmax(np.abs(values))), 1e-8)))
    ax.plot([-extent, extent], [-extent, extent], color="0.6", ls="--")
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set(
        xlabel="predicted decrease",
        ylabel="observed decrease",
        title="Local loss prediction",
        xlim=(-extent, extent),
        ylim=(-extent, extent),
    )
    comparison_ticks = (-1e-1, -1e-3, -1e-5, 0.0, 1e-5, 1e-3, 1e-1)
    visible_ticks = [tick for tick in comparison_ticks if abs(tick) <= extent]
    ax.set_xticks(visible_ticks)
    ax.set_yticks(visible_ticks)
    ax.legend(frameon=False)

    for label, ax in zip("ABCEFG", axes):
        ax.text(
            -0.12, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=14
        )
    # The dynamics row is paper panel D after the final manual reorder.
    fig.axes[3].text(
        -0.2, 1.08, "D", transform=fig.axes[3].transAxes, fontweight="bold", fontsize=14
    )
    fig.suptitle("Figure 4 raw panels (final paper order; no Inkscape edits)")
    written = _save_figure(fig, output_dir, "figure_4_source_reconstruction")
    plt.close(fig)
    manifest = output_dir / "figure_4_source_reconstruction.json"
    manifest.write_text(
        json.dumps(
            {
                "snapshot_steps_requested": list(requested),
                "snapshot_steps_used": used,
                "final_panel_order": [
                    "task",
                    "loss",
                    "branches",
                    "dynamics",
                    "effective_rank",
                    "state_rank",
                    "local_prediction",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return written + [manifest]


def reproduce_figure5(root: Path, output_dir: Path) -> List[Path]:
    """Recreate the published common-horizon natural-gradient comparison."""
    import matplotlib.pyplot as plt

    _style()
    generated_manifest = root / "generation_manifest.json"
    if generated_manifest.is_file():
        histories = {
            "SGD": _numeric_csv(root / "sgd/training_log.csv"),
            "rank 1": _numeric_csv(root / "rank_1/training_log.csv"),
            "rank 3": _numeric_csv(root / "rank_3/training_log.csv"),
        }
        source_mode = "clean raw generator"
    else:
        base = (
            root / "low_rank_natgrad/orbit_jaggedness_diagnostics/true_residual_natgrad"
        )
        histories = {
            "SGD": _history_chain(
                root, root / "long_2m/equal_joint_continued_from_500k"
            ),
            "rank 1": _numeric_csv(base / "rank_1/training_log.csv"),
            "rank 3": _numeric_csv(base / "rank_3/training_log.csv"),
        }
        source_mode = "hash-audited frozen run"
    common_end = int(min(history["step"][-1] for history in histories.values()))
    display_start = 100 if common_end >= 100 else 0
    colors = {"SGD": "#252525", "rank 1": "#7651A1", "rank 3": "#218C74"}
    fig, ax = plt.subplots(figsize=(8.2, 3.55))
    for label, history in histories.items():
        keep = (history["step"] >= display_start) & (history["step"] <= common_end)
        ax.plot(
            history["step"][keep],
            history["loss"][keep],
            color=colors[label],
            lw=2.0,
            label=label,
        )
    ax.set(
        yscale="log", xlim=(0, common_end), xlabel="training update", ylabel="total MSE"
    )
    ax.legend(frameon=False, ncol=3)
    ax.set_title("Full trajectory-residual Gauss--Newton comparison")
    fig.tight_layout()
    written = _save_figure(fig, output_dir, "figure_5_low_rank_natural_gradient")
    plt.close(fig)
    manifest = output_dir / "figure_5_low_rank_natural_gradient.json"
    manifest.write_text(
        json.dumps(
            {
                "conditions": list(histories),
                "source_mode": source_mode,
                "displayed_common_horizon": common_end,
                "rank_3_run_status": "incomplete after common horizon",
            },
            indent=2,
        )
        + "\n"
    )
    return written + [manifest]


def _numpy_pickle_compat() -> None:
    # NumPy 2 object arrays reference ``numpy._core``.  The workstation's
    # Python-3.8 environment has NumPy 1.x, whose equivalent module is
    # ``numpy.core``.  Numeric arrays never use this compatibility alias.
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    sys.modules.setdefault("numpy._core._multiarray_umath", np.core._multiarray_umath)


def _load_object_array(archive, key):
    _numpy_pickle_compat()
    return archive[key]


def _branch_kind(archive) -> np.ndarray:
    if "kind" in archive.files:
        return _load_object_array(archive, "kind").astype(str)
    unstable = archive["n_unstable"].astype(int)
    maximum = archive["max_abs_eig"].astype(float)
    kind = np.full(len(unstable), "saddle", dtype="U8")
    kind[unstable == 0] = "sink"
    kind[unstable >= 2] = "source"
    kind[np.abs(maximum - 1.0) <= 1e-4] = "marginal"
    return kind


def _plot_branch_segments(ax, parameter, eigenvalue, branch, kind) -> None:
    colors = {
        "sink": "#2f855a",
        "marginal": "#d69e2e",
        "saddle": "#2b6cb0",
        "source": "#c53030",
    }
    styles = {"sink": "-", "marginal": ":", "saddle": "--", "source": "-."}
    labeled = set()
    for branch_id in np.unique(branch):
        indices = np.flatnonzero(branch == branch_id)
        if len(indices) < 2:
            continue
        start = 0
        for index in range(1, len(indices) + 1):
            if index == len(indices) or kind[indices[index]] != kind[indices[start]]:
                section = indices[start:index]
                value = str(kind[section[0]])
                ax.plot(
                    parameter[section],
                    eigenvalue[section],
                    color=colors.get(value, "0.3"),
                    ls=styles.get(value, "-"),
                    alpha=0.48,
                    label=value if value not in labeled else None,
                )
                labeled.add(value)
                start = index


def _figure6_paths(root: Path, lineage: str):
    base = root / "figures_fps_bifs"
    if lineage == "paper-audit":
        return (
            base / "memory_context_backward_all_loopdetect/backward_branches.npz",
            "lam",
            "model-parameter interpolation $\\lambda$",
        )
    return (
        base / "memorypro_fixation_loopdetect/fixation_loopdetect_branches.npz",
        "fixation_off",
        "fixation off interpolation",
    )


def _reproduce_figure6_pca(trajectory_path: Path, output_dir: Path) -> List[Path]:
    import matplotlib.pyplot as plt

    archive = np.load(trajectory_path, allow_pickle=True)
    alpha = archive["fixation_off"].astype(float)
    gentk = archive["ntk_norm"].astype(float)
    hidden = archive["h"].astype(np.float32)
    epochs = _load_object_array(archive, "epochs").item()
    start, stop = epochs.get("delay1", (50, 100))
    hidden = hidden[:, int(start or 0) : int(stop or hidden.shape[1])]
    targets = (0.0, 0.5, 0.78, 0.8833333, 0.93, 1.0)
    selected = np.array(
        sorted({int(np.argmin(np.abs(alpha - value))) for value in targets})
    )
    points = hidden[selected].reshape(-1, hidden.shape[-1]).astype(np.float64)
    mean = points.mean(axis=0, keepdims=True)
    _, singular, vectors = np.linalg.svd(points - mean, full_matrices=False)
    components = vectors[:2].T
    projected = [
        ((hidden[index] - mean) @ components).reshape(
            hidden.shape[1], hidden.shape[2], 2
        )
        for index in selected
    ]
    fig = plt.figure(figsize=(2.25 * len(selected), 6.2))
    grid = fig.add_gridspec(2, len(selected), height_ratios=(1.0, 0.7))
    for column, (index, panel) in enumerate(zip(selected, projected)):
        ax = fig.add_subplot(grid[0, column])
        for trial in np.linspace(
            0, panel.shape[1] - 1, min(24, panel.shape[1]), dtype=int
        ):
            ax.plot(panel[:, trial, 0], panel[:, trial, 1], alpha=0.35, lw=0.8)
        ax.set_title("off={:.2f}".format(alpha[index]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
    ax = fig.add_subplot(grid[1, :])
    ax.plot(alpha, gentk, color="#c53030", lw=2.5)
    ax.scatter(alpha[selected], gentk[selected], facecolor="white", edgecolor="#c53030")
    ax.set(
        xlabel="fixation off interpolation",
        ylabel=r"$\|\mathrm{GeNTK}\|_F$",
        title="MemoryPro trajectory amplification",
    )
    total = float(np.square(singular).sum())
    fraction = np.square(singular[:2]) / max(total, 1e-30)
    fig.suptitle(
        "Post-paper fixation-input PCA (PC1/PC2 {:.1f}%/{:.1f}%)".format(
            100 * fraction[0], 100 * fraction[1]
        )
    )
    fig.tight_layout()
    written = _save_figure(fig, output_dir, "figure_6_memorypro_pca")
    plt.close(fig)
    return written


def reproduce_figure6(
    root: Path, output_dir: Path, *, lineage: str, include_heavy_pca: bool = False,
) -> List[Path]:
    """Render Figure-6 inputs without conflating continuation parameters."""
    import matplotlib.pyplot as plt

    _style()
    base = root / "figures_fps_bifs"
    all_tasks = np.load(
        base / "all_tasks_context_fixation_ntk/all_tasks_context_fixation_ntk.npz",
        allow_pickle=True,
    )
    names = _load_object_array(all_tasks, "rule_names").astype(str)
    fixation = all_tasks["fixation_off"].astype(float)
    norms = all_tasks["ntk_norm"].astype(float)
    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    image = ax.imshow(
        norms,
        origin="upper",
        aspect="auto",
        extent=[fixation[0], fixation[-1], len(names) - 0.5, -0.5],
        cmap="magma",
    )
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set(
        xlabel="fixation off interpolation", title="All-task context-input GeNTK norms"
    )
    fig.colorbar(image, ax=ax, label=r"$\|\mathrm{GeNTK}\|_F$")
    fig.tight_layout()
    written = _save_figure(fig, output_dir, "figure_6_all_tasks_context_gentk")
    plt.close(fig)

    branch_path, parameter_key, parameter_label = _figure6_paths(root, lineage)
    branch_archive = np.load(branch_path, allow_pickle=True)
    parameter = branch_archive[parameter_key].astype(float)
    eigenvalue = branch_archive["max_abs_eig"].astype(float)
    branch = (
        branch_archive["fp_index"].astype(int)
        if "fp_index" in branch_archive.files
        else branch_archive["branch"].astype(int)
    )
    kind = _branch_kind(branch_archive)
    keep = (parameter >= 0.0) & (parameter <= 1.0)
    trajectory_path = (
        base / "memorypro_trajectory_theta_gain/memorypro_trajectory_theta_gain.npz"
    )
    trajectory = np.load(trajectory_path, allow_pickle=True)
    gentk_parameter = trajectory["fixation_off"].astype(float)
    gentk = trajectory["ntk_norm"].astype(float)

    share_axis = lineage == "corrected-fixation"
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.3), sharex=share_axis)
    _plot_branch_segments(
        axes[0], parameter[keep], eigenvalue[keep], branch[keep], kind[keep]
    )
    axes[0].axhline(1.0, color="0.2", ls="--", lw=1.0)
    axes[0].set(
        xlabel="" if share_axis else parameter_label,
        ylabel="max fixed-point |eigenvalue|",
        title="MemoryPro continuation",
    )
    axes[0].legend(frameon=False, ncol=4)
    axes[1].plot(gentk_parameter, gentk, color="#c53030", lw=2.6)
    axes[1].set(
        xlabel="fixation off interpolation",
        ylabel=r"$\|\mathrm{GeNTK}\|_F$",
        title="MemoryPro trajectory amplification",
    )
    if share_axis:
        peak = int(np.nanargmax(gentk))
        for ax in axes:
            ax.axvline(gentk_parameter[peak], color="#c53030", ls="--", lw=1.0)
        title = "Corrected post-paper comparison along one fixation-input path"
    else:
        title = "Paper audit: panels use different continuation parameters"
        fig.text(
            0.5,
            0.01,
            "Top: model parameters interpolate from initialization to training. Bottom: fixation input is removed at the trained model.",
            ha="center",
            color="#8b1a1a",
        )
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04 if not share_axis else 0, 1, 0.96))
    stem = "figure_6_" + lineage.replace("-", "_")
    written.extend(_save_figure(fig, output_dir, stem))
    plt.close(fig)
    if include_heavy_pca:
        written.extend(_reproduce_figure6_pca(trajectory_path, output_dir))
    manifest = output_dir / (stem + ".json")
    manifest.write_text(
        json.dumps(
            {
                "lineage": lineage,
                "paper_reproduction": False
                if lineage == "corrected-fixation"
                else "audit-only",
                "continuation_parameter": parameter_label,
                "gentk_parameter": "fixation off interpolation",
                "parameters_are_comparable": share_axis,
                "heavy_pca_included": include_heavy_pca,
            },
            indent=2,
        )
        + "\n"
    )
    return written + [manifest]


def preflight_external_figures(
    figures: Sequence[int],
    roots: ExternalRoots,
    *,
    figure6_lineage: str = "paper-audit",
    include_heavy_pca: bool = False,
    verify_hashes: bool = False,
) -> dict:
    """Validate a complete external selection without writing any output."""

    inspected = {}
    for figure in figures:
        requirements = requirements_for_figure(
            figure,
            roots,
            figure6_lineage=figure6_lineage,
            include_heavy_pca=include_heavy_pca,
        )
        inspected[str(figure)] = validate_requirements(
            requirements, verify_hashes=verify_hashes
        )
    return inspected


def reproduce_external_figures(
    figures: Sequence[int],
    roots: ExternalRoots,
    output_dir: Path,
    *,
    figure6_lineage: str = "paper-audit",
    include_heavy_pca: bool = False,
    verify_hashes: bool = False,
    validated_inputs: Optional[dict] = None,
) -> Tuple[List[Path], dict]:
    """Validate and render selected external figures into ``output_dir``."""
    written: List[Path] = []
    inspected = validated_inputs or preflight_external_figures(
        figures,
        roots,
        figure6_lineage=figure6_lineage,
        include_heavy_pca=include_heavy_pca,
        verify_hashes=verify_hashes,
    )
    for figure in figures:
        figure_dir = output_dir / ("figure_{}".format(figure))
        if figure == 1:
            written.extend(reproduce_figure1(roots.figure1, figure_dir))
        elif figure == 4:
            written.extend(reproduce_figure4(roots.paired, figure_dir))
        elif figure == 5:
            written.extend(reproduce_figure5(roots.paired, figure_dir))
        elif figure == 6:
            written.extend(
                reproduce_figure6(
                    roots.figure6,
                    figure_dir,
                    lineage=figure6_lineage,
                    include_heavy_pca=include_heavy_pca,
                )
            )
        else:
            raise ValueError("external figure must be 1, 4, 5, or 6")
    return written, inspected
