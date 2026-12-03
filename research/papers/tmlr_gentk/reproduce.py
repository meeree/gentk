"""Source-only reproduction entry point for the TMLR GeNTK paper."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from research._io import parse_shard_spec


@dataclass(frozen=True)
class Figure:
    number: int
    topic: str
    kind: str
    family: Optional[str]
    manuscript: Mapping[str, Any]
    archive: Mapping[str, Any]
    discrepancies: tuple[str, ...]
    smoke_status: str
    paper_status: str
    blocker: str


FIGURES = (
    Figure(
        1,
        "Gradient-descent flow schematic",
        "editorial",
        None,
        {},
        {"asset": "backup/schematic_gd_flow.svg"},
        (),
        "blocked",
        "blocked",
        "Editorial Inkscape panel: restore/edit the vector source; there is no numerical run.",
    ),
    Figure(
        2,
        "GeNTK construction schematic",
        "editorial",
        None,
        {},
        {"asset": "final manuscript composite only"},
        (),
        "blocked",
        "blocked",
        "Editorial panel with no recovered generating source.",
    ),
    Figure(
        3,
        "MemoryPro modes, spectra, and core alignment",
        "numerical",
        "memory_pro",
        {
            "model": "GRU, hidden width 256",
            "task": "30 stimulus + 30 memory + 30 response steps",
            "batch": 500,
            "samples": 5000,
            "input_noise_variance": 3.2,
            "learning_rate": 1e-3,
        },
        {
            "lineage": "mem_pro_init_example + verify_decompositions",
            "model": "BasicRNN, hidden width 256, dt=0.7",
            "recorded_data_learning_rate": 1e-2,
            "reduction": "legacy all-ones partial_avg",
        },
        (
            "The recovered generator is a BasicRNN, whereas v2 specifies a GRU.",
            "Archived data learning rate conflicts with the manuscript value.",
            "Legacy partial_avg is an all-ones contraction, not a tensor partial trace.",
        ),
        "runnable",
        "blocked",
        "No exact GRU generator/checkpoints were recovered, and this sequential training run has no safe resume boundary yet.",
    ),
    Figure(
        4,
        "MemoryPro learning-time rank/alignment",
        "numerical",
        None,
        {"task": "MemoryPro training trajectory; settings follow Figure 3"},
        {
            "lineage": "mem_pro_init_example/interpret_stats.py",
            "gd_itrs": "empty",
            "rayleigh": "empty",
        },
        (
            "The archived plotting branch is unreachable after an unconditional continue.",
            "The plotted learning-time statistics were left uncomputed/commented.",
        ),
        "blocked",
        "blocked",
        "Recover the missing raw run or reconstruct and validate the omitted calculation.",
    ),
    Figure(
        5,
        "RNN student/teacher task sweep",
        "numerical",
        "student_teacher",
        {
            "teacher_gain": 1.0,
            "input_size": 16,
            "hidden_size": 64,
            "time": 40,
            "batch": 128,
            "learning_rate": 1e-2,
        },
        {
            "lineage": "rnn_student_teacher/three_task/main.py",
            "final_sweep_teacher_gain": 1.0,
            "default_config_teacher_gain": 1.2,
            "recurrent_initialization": "orthogonal",
            "fixed_input_size": 16,
            "initialization_gains": "50 linearly spaced values from 0 through 3",
            "initialization_requested_ranks": "2 through 62 in steps of 4",
            "initialization_seeds": [0, 1, 2],
            "initialization_batch": 200,
            "initialization_probes": 50,
            "displayed_gain_max": 2.5,
            "training_steps": 100000,
            "training_eval_every": 250,
            "selected_training_cases": 6,
            "training_rows_per_case": 401,
        },
        (
            "The archive default says gain 1.2, but base_cfg used by the final sweep sets 1.0.",
            "The archive clips requested input ranks to 16; v2 varies channel count.",
            "The archive recurrent matrix is orthogonal while v2 says Xavier normal.",
            "The archive defines a three-panel trajectory helper but never calls it; the bottom-row branch instead hits an unconditional continue.",
            "The source couples fresh operator probes to the global training-data RNG; the resumable runner uses fixed, isolated probe streams.",
        ),
        "runnable",
        "blocked",
        "The complete archived heatmap/training generator is runnable with --lineage archive, but no source resolves the manuscript architecture/initialization conflicts or final editorial panel selection.",
    ),
    Figure(
        6,
        "RNN width/rank sweep",
        "numerical",
        "student_teacher",
        {
            "trainable": "recurrent and input weights",
            "teacher_gain": 1.0,
            "seeds": 3,
            "probes": 21,
            "width_range": "32--5632",
        },
        {
            "lineage": "tmlr_revision/rnn_width_rank_sweep.py",
            "trainable": "recurrent weights only",
            "teacher_gain": 1.2,
        },
        (
            "Trainable parameter blocks differ between manuscript and archive.",
            "Teacher gain differs between manuscript and archive.",
        ),
        "runnable",
        "runnable",
        "",
    ),
    Figure(
        7,
        "Transformer temporal bottleneck validation",
        "numerical",
        "attention",
        {
            "batch_sizes": [5, 10, 15],
            "input_dimension_range": "1--1000",
            "mode_input_dimensions": [1, 5, 100],
            "fourier_frequency_range": "1--120",
            "model_width": 64,
            "time": 50,
            "mlp": "3 affine layers, hidden width 128",
        },
        {
            "lineage": "transformer_validation/main.py",
            "rng": "one global torch.manual_seed(0) stream",
            "reduction": "legacy all-ones partial_avg",
        },
        (
            "Independent per-configuration seeds preserve shard reproducibility but do not recreate the archive's sequential RNG stream.",
            "The manuscript lineage uses a fixed-probe tensor partial trace; the archive lineage preserves the all-ones reduction used for the saved figure.",
        ),
        "runnable",
        "runnable",
        "",
    ),
    Figure(
        8,
        "Operator reduction schematic",
        "editorial",
        None,
        {},
        {"asset": "final manuscript composite only"},
        (),
        "blocked",
        "blocked",
        "Editorial explanatory panel; no numerical entry point exists.",
    ),
    Figure(
        9,
        "RNN fixed-point insertion",
        "numerical",
        "fixed_points",
        {"hidden_size": 256, "gain_range": "1--2"},
        {
            "lineage": "adjoint_dynamics/fprnn.ipynb, cell 9",
            "hidden_size": 100,
            "missing_class": "ModelRNNv3 (present only in historical commit 56468bc)",
        },
        (
            "The recovered source uses width 100 while the manuscript says 256.",
            "The notebook's final model_dict path bypasses gain and fixed-point insertion.",
        ),
        "runnable",
        "blocked",
        "The v2 asset omits fixed-point amplitude/horizon, and independent shard PCA bases are not scientifically mergeable.",
    ),
    Figure(
        10,
        "MemoryPro optimizer comparison",
        "numerical",
        None,
        {"quantity": "GeNTK--target alignment"},
        {
            "lineage": "tmlr_revision/memory_pro_optimizer_comparison.py",
            "plotted_quantity": "output projection onto target mode 3",
            "learning_rates": "optimizer-specific/mixed",
        },
        ("The archived code and caption describe different measured quantities.",),
        "blocked",
        "blocked",
        "Decide whether to fix the caption or implement the stated GeNTK alignment.",
    ),
    Figure(
        11,
        "RNN temporal-dimension controls",
        "numerical",
        "student_teacher",
        {"width": 1024, "seeds": 3, "probes": 21, "teacher_gain": 1.0},
        {
            "lineage": "tmlr_revision/rnn_temporal_dimension_controls.py",
            "teacher_gain": 1.2,
        },
        ("Teacher gain is 1.2 in the archive but 1.0 in the manuscript.",),
        "runnable",
        "runnable",
        "",
    ),
    Figure(
        12,
        "Attention input-bottleneck sweep",
        "numerical",
        "attention",
        {
            "input_dimension_range": "1--256",
            "widths": [8, 12, 16, 24, 32, 48, 64, 96, 128],
            "batch_size": 10,
            "heads": 1,
        },
        {"lineage": "transformer_validation/main_with_multihead_appendix_v2.py"},
        (),
        "runnable",
        "runnable",
        "",
    ),
    Figure(
        13,
        "Multi-head attention bottleneck sweep",
        "numerical",
        "attention",
        {
            "input_dimension_range": "1--512",
            "batch_sizes": [5, 10, 15],
            "heads": [1, 2, 4, 8],
        },
        {"lineage": "transformer_validation/main_with_multihead_appendix_v2.py"},
        (),
        "runnable",
        "runnable",
        "",
    ),
    Figure(
        14,
        "Pythia Green-function analysis",
        "numerical",
        None,
        {
            "models": ["70M", "160M", "410M"],
            "checkpoint_step": 143000,
            "dtype": "float32",
            "probes": 4,
            "seed": 20260818,
            "panel_b": "independent explicit weight-site V V* comparison",
        },
        {
            "lineage": "pythia_green_quickstart.ipynb + pythia_green.py",
            "panel_a": "implemented",
            "panel_b": "explicitly marked not implemented",
        },
        (
            "The code states that the independent weight-site operator for panel B is absent.",
        ),
        "blocked",
        "blocked",
        "Implement and validate panel B; download Hugging Face checkpoints explicitly.",
    ),
)

BY_NUMBER = {figure.number: figure for figure in FIGURES}
SMOKE_DEFAULT = (3, 5, 7, 9)
PAPER_DEFAULT = tuple(range(1, 15))


def _parse_figures(values: Optional[Sequence[str]], preset: str) -> tuple[int, ...]:
    if not values:
        return SMOKE_DEFAULT if preset == "smoke" else PAPER_DEFAULT
    tokens = [token.strip() for value in values for token in value.split(",")]
    if "all" in tokens:
        if len(tokens) != 1:
            raise ValueError("'all' cannot be combined with individual figures")
        return PAPER_DEFAULT
    try:
        numbers = tuple(dict.fromkeys(int(token) for token in tokens))
    except ValueError as error:
        raise ValueError(
            "figures must be integers 1--14, comma lists, or 'all'"
        ) from error
    unknown = [number for number in numbers if number not in BY_NUMBER]
    if unknown:
        raise ValueError(f"unknown figure numbers: {unknown}")
    return numbers


def _parse_shard(value: Optional[str]) -> tuple[int, int]:
    if value is None:
        return (0, 1)
    return parse_shard_spec(
        value,
        2,
        "paper shard must have the form INDEX/COUNT",
        "paper shard requires COUNT >= 2 and 0 <= INDEX < COUNT",
    )


def _plan(
    numbers: Sequence[int], preset: str, lineage: str = "manuscript"
) -> list[dict[str, Any]]:
    plan = []
    for number in numbers:
        figure = BY_NUMBER[number]
        status = figure.smoke_status if preset == "smoke" else figure.paper_status
        item = asdict(figure)
        if preset == "paper" and number == 5 and lineage == "archive":
            status = "runnable"
            item["scope_note"] = (
                "archived-source measurement-and-training reconstruction; final "
                "editorial assembly and manuscript settings remain blocked"
            )
        item["status"] = status
        plan.append(item)
    return plan


def _print_list() -> None:
    print("figure  kind       smoke    paper    family/topic")
    for figure in FIGURES:
        family = figure.family or "-"
        print(
            f"{figure.number:>6}  {figure.kind:<9}  {figure.smoke_status:<8} "
            f"{figure.paper_status:<8} {family}: {figure.topic}"
        )


def _write_manifest(output_dir: Path, manifest: Mapping[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def _resolve_csv(manifest_path: Path, recorded_path: str) -> Path:
    path = Path(recorded_path)
    candidates = (path, manifest_path.parent / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(
        "recorded shard CSV does not exist: {} (from {})".format(
            recorded_path, manifest_path
        )
    )


def finalize_campaign(
    numbers: Sequence[int],
    preset: str,
    output_dir: Path,
    lineage: str,
    campaign_dir: Path,
) -> int:
    """Validate every campaign shard before rendering complete-grid panels."""

    if preset != "paper":
        raise ValueError("shard finalization is only defined for --preset paper")
    plan = _plan(numbers, preset, lineage)
    blocked = [item for item in plan if item["status"] != "runnable"]
    if blocked:
        raise ValueError(
            "cannot finalize blocked figures: {}".format(
                ", ".join(str(item["number"]) for item in blocked)
            )
        )
    manifest_paths = sorted(campaign_dir.glob("*/manifest.json"))
    if (campaign_dir / "manifest.json").is_file():
        manifest_paths.append(campaign_dir / "manifest.json")
    if not manifest_paths:
        raise ValueError(
            "no shard manifests found directly below {}".format(campaign_dir)
        )

    loaded: list[tuple[Path, dict[str, Any]]] = []
    for manifest_path in manifest_paths:
        payload = json.loads(manifest_path.read_text())
        if payload.get("status") != "complete":
            raise ValueError("shard is not complete: {}".format(manifest_path))
        if payload.get("preset") != preset or payload.get("lineage") != lineage:
            raise ValueError("shard preset/lineage mismatch: {}".format(manifest_path))
        shard = payload.get("shard", {})
        index, count = shard.get("index"), shard.get("count")
        if not isinstance(index, int) or not isinstance(count, int) or count < 2:
            raise ValueError("invalid paper shard metadata: {}".format(manifest_path))
        loaded.append((manifest_path, payload))

    counts = {payload["shard"]["count"] for _, payload in loaded}
    if len(counts) != 1:
        raise ValueError("campaign manifests use inconsistent shard counts")
    count = counts.pop()
    indices = [payload["shard"]["index"] for _, payload in loaded]
    if len(indices) != len(set(indices)):
        raise ValueError("campaign contains duplicate shard indices")
    if set(indices) != set(range(count)):
        missing = sorted(set(range(count)) - set(indices))
        raise ValueError("campaign is missing shard indices {}".format(missing))
    loaded.sort(key=lambda item: item[1]["shard"]["index"])

    selected_by_family: dict[str, list[int]] = {}
    csvs_by_family: dict[str, dict[int, list[Path]]] = {}
    for item in plan:
        family = item["family"]
        assert family is not None
        number = int(item["number"])
        selected_by_family.setdefault(family, []).append(number)
        figure_csvs: list[Path] = []
        for manifest_path, payload in loaded:
            worker_plan = {
                int(worker_item["number"]): worker_item
                for worker_item in payload.get("figures", [])
            }
            if (
                number not in worker_plan
                or worker_plan[number].get("status") != "runnable"
            ):
                raise ValueError(
                    "Figure {} is absent from shard {}".format(number, manifest_path)
                )
            try:
                recorded = payload["family_results"][family]["figures"][str(number)][
                    "csv"
                ]
            except (KeyError, TypeError) as error:
                raise ValueError(
                    "Figure {} result is missing from shard {}".format(
                        number, manifest_path
                    )
                ) from error
            figure_csvs.append(_resolve_csv(manifest_path, str(recorded)))
        csvs_by_family.setdefault(family, {})[number] = figure_csvs

    output_dir = output_dir.resolve()
    aggregate: dict[str, Any] = {
        "schema": 1,
        "paper": {
            "title": "The Global Empirical NTK: Self-Referential Bias and Dimensionality of Gradient Descent Learning",
            "venue": "TMLR",
            "openreview": "tPjNd8S8eb",
            "arxiv": "2605.08746v2",
        },
        "preset": preset,
        "lineage": lineage,
        "source_campaign": str(campaign_dir.resolve()),
        "source_manifests": [str(path.resolve()) for path, _ in loaded],
        "figures": plan,
        "family_results": {},
        "status": "running",
    }
    path = _write_manifest(output_dir, aggregate)
    try:
        for family, selected in selected_by_family.items():
            module = importlib.import_module("." + family, package=__package__)
            aggregate["family_results"][family] = module.finalize(
                output_dir / family,
                preset,
                tuple(selected),
                lineage,
                csvs_by_family[family],
            )
            _write_manifest(output_dir, aggregate)
    except Exception as error:
        aggregate["status"] = "failed"
        aggregate["error"] = "{}: {}".format(type(error).__name__, error)
        _write_manifest(output_dir, aggregate)
        raise
    aggregate["status"] = "complete"
    path = _write_manifest(output_dir, aggregate)
    print(f"wrote {path}")
    return 0


def run(
    numbers: Sequence[int],
    preset: str,
    output_dir: Path,
    lineage: str = "manuscript",
    shard: tuple[int, int] = (0, 1),
) -> int:
    output_dir = output_dir.resolve()
    plan = _plan(numbers, preset, lineage)
    blocked = [item for item in plan if item["status"] != "runnable"]
    manifest: dict[str, Any] = {
        "schema": 1,
        "paper": {
            "title": "The Global Empirical NTK: Self-Referential Bias and Dimensionality of Gradient Descent Learning",
            "venue": "TMLR",
            "openreview": "tPjNd8S8eb",
            "arxiv": "2605.08746v2",
        },
        "preset": preset,
        "lineage": lineage,
        "shard": {"index": shard[0], "count": shard[1]},
        "figures": plan,
        "family_results": {},
        "status": "blocked" if blocked else "running",
    }

    # Leave an actionable record if a long publication-scale shard is
    # interrupted before a family finishes.
    path = _write_manifest(output_dir, manifest)

    if blocked:
        for item in blocked:
            print(f"BLOCKED Figure {item['number']}: {item['blocker']}")
        print(f"wrote {path}")
        return 2

    selected_by_family: dict[str, list[int]] = {}
    for item in plan:
        family = item["family"]
        if item["status"] != "runnable" or family is None:
            continue
        selected_by_family.setdefault(family, []).append(int(item["number"]))

    try:
        for family, selected in selected_by_family.items():
            module = importlib.import_module("." + family, package=__package__)
            family_dir = output_dir / family
            if shard != (0, 1):
                family_dir = family_dir / "shard_{:03d}_of_{:03d}".format(
                    shard[0], shard[1]
                )
            manifest["family_results"][family] = module.run(
                family_dir, preset, tuple(selected), lineage, shard
            )
            _write_manifest(output_dir, manifest)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        _write_manifest(output_dir, manifest)
        raise

    manifest["status"] = "complete"
    path = _write_manifest(output_dir, manifest)
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list all figure statuses")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the manifest plan without writing"
    )
    parser.add_argument("--preset", choices=("smoke", "paper"), default="smoke")
    parser.add_argument(
        "--lineage",
        choices=("manuscript", "archive"),
        default="manuscript",
        help="run v2-declared settings or the recovered historical settings",
    )
    parser.add_argument(
        "--confirm-paper-scale",
        action="store_true",
        help="required before executing publication-scale sweeps",
    )
    parser.add_argument(
        "--paper-shard",
        metavar="INDEX/COUNT",
        help="required for paper runs; deterministic zero-based modulo shard",
    )
    parser.add_argument(
        "--finalize-shards",
        type=Path,
        metavar="CAMPAIGN_DIR",
        help="validate all worker manifests/CSVs and render complete paper panels",
    )
    parser.add_argument(
        "--figure",
        action="append",
        help="figure number, comma-separated numbers, or 'all'; may be repeated",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="required for a real run; dry runs never write",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        _print_list()
        return 0
    try:
        numbers = _parse_figures(args.figure, args.preset)
        shard = _parse_shard(args.paper_shard)
    except ValueError as error:
        parser.error(str(error))
    if args.preset == "smoke" and args.paper_shard is not None:
        parser.error("--paper-shard is only valid with --preset paper")
    if args.finalize_shards is not None:
        if args.dry_run:
            parser.error("--finalize-shards cannot be combined with --dry-run")
        if args.preset != "paper":
            parser.error("--finalize-shards requires --preset paper")
        if args.paper_shard is not None or args.confirm_paper_scale:
            parser.error(
                "--finalize-shards cannot be combined with shard execution flags"
            )
        if args.output_dir is None:
            parser.error("--output-dir is required when finalizing shards")
        try:
            return finalize_campaign(
                numbers,
                args.preset,
                args.output_dir,
                args.lineage,
                args.finalize_shards,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            parser.error(str(error))
    plan = _plan(numbers, args.preset, args.lineage)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "paper": "The Global Empirical NTK: Self-Referential Bias and Dimensionality of Gradient Descent Learning",
                    "preset": args.preset,
                    "lineage": args.lineage,
                    "shard": {"index": shard[0], "count": shard[1]},
                    "figures": plan,
                },
                indent=2,
            )
        )
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required when running experiments")
    if (
        args.preset == "paper"
        and any(item["status"] == "runnable" for item in plan)
        and not args.confirm_paper_scale
    ):
        parser.error("--confirm-paper-scale is required for publication-scale runs")
    if (
        args.preset == "paper"
        and any(item["status"] == "runnable" for item in plan)
        and args.paper_shard is None
    ):
        parser.error("--paper-shard INDEX/COUNT is required for paper runs")
    return run(numbers, args.preset, args.output_dir, args.lineage, shard)


if __name__ == "__main__":
    raise SystemExit(main())
