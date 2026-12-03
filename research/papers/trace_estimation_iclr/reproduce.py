#!/usr/bin/env python3
"""Single entry point for arXiv:2511.10796v2 reproduction tasks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Iterable, List

from .paper_experiments.campaigns import (
    ExternalRequirementError,
    PLANS,
    blocked_pythia,
    plan_for_figure,
    preflight_aggregate_figures,
    render_fashion,
    render_helena,
)
from .paper_experiments.fashion_campaign import (
    finalize_shards as finalize_fashion_campaign,
    parse_shard as parse_fashion_shard,
    preflight_paper_inputs as preflight_fashion_inputs,
    run_shard as generate_fashion_shard,
    work_plan as fashion_work_plan,
)
from .paper_experiments.helena_campaign import (
    finalize_campaign as finalize_helena_campaign,
    generate_shard as generate_helena_shard,
    parse_shard as parse_helena_shard,
    work_plan as helena_work_plan,
)
from .paper_experiments.mnist_metrics import (
    mnist_work_plan,
    preflight_mnist_dataset,
    preflight_mnist_inputs,
    run_mnist_metrics,
    train_mnist_checkpoints,
)
from .paper_experiments.validation import (
    dense_operator_checks,
    run_trace_validation,
    validation_work_plan,
)


PAPER_OBJECTS = (
    ("figure-1", "overview and MLP/GRU speedup"),
    ("figure-2", "GRU trace validation"),
    ("figure-3", "Pythia-410M trace validation"),
    ("figure-4", "MNIST norm/alignment/effective-rank validation"),
    ("figure-5", "rich/lazy sequential-MNIST campaign"),
    ("figure-6", "Fashion-MNIST NTK regularization"),
    ("figure-7", "deep-MLP trace validation"),
    ("figure-8", "Pythia-14M trace validation"),
    ("algorithm-1", "equal-thirds Hutch++; canonical gentk implementation"),
    ("algorithm-2", "equal-split one-sided estimator; paper-local reference"),
    ("table-methods", "Hutch++ versus one-sided tradeoffs"),
    ("table-fashion", "Fashion-MNIST paired test-accuracy gains"),
    ("table-pythia", "Pythia model/state/parameter dimensions"),
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--list",
        action="store_true",
        help="list every v2 figure, algorithm, and table",
    )
    result.add_argument(
        "--dry-run",
        action="store_true",
        help="print resolved configurations and external requirements only",
    )
    result.add_argument(
        "--preset",
        choices=("smoke", "paper"),
        default="smoke",
        help="tiny CPU validation or published dimensions/repeats",
    )
    result.add_argument(
        "--figure",
        action="append",
        help="figure number 1-8; repeat it, pass comma-separated values, or use all",
    )
    result.add_argument(
        "--output-dir",
        type=Path,
        help="external destination for generated JSON/PNG artifacts",
    )
    result.add_argument(
        "--device",
        default=os.environ.get("GENTK_TRACE_DEVICE", "cpu"),
        help="torch device (default: GENTK_TRACE_DEVICE or cpu)",
    )
    result.add_argument(
        "--gru-layout",
        choices=("corrected", "historical", "both"),
        default="corrected",
        help=(
            "corrected uses batch_first=True; historical reproduces the old "
            "batch/time swap; both records separate results"
        ),
    )
    result.add_argument("--repeat-start", type=int)
    result.add_argument("--repeat-stop", type=int)
    result.add_argument(
        "--campaign",
        choices=("small", "large", "both"),
        default="both",
        help="Figure 1/2/7 validation budget family",
    )
    result.add_argument("--budget-start", type=int)
    result.add_argument("--budget-stop", type=int)
    result.add_argument("--confirm-paper-scale", action="store_true")
    result.add_argument(
        "--allow-unsharded-paper",
        action="store_true",
        help="explicitly acknowledge an expensive, non-resumable paper run",
    )
    result.add_argument(
        "--train-figure4-checkpoints",
        action="store_true",
        help=(
            "regenerate Figure 4's initial/final MNIST checkpoints below the "
            "output directory before measuring them; paper preset only"
        ),
    )
    result.add_argument(
        "--figure5-source",
        choices=("frozen", "generate"),
        default="frozen",
        help=(
            "render the frozen external aggregates (default), or train and "
            "analyze a raw sequential-MNIST campaign shard"
        ),
    )
    result.add_argument(
        "--figure5-shard",
        metavar="INDEX/COUNT",
        help=(
            "deterministic rank/seed shard for --figure5-source generate; "
            "required for the paper preset with COUNT >= 2"
        ),
    )
    result.add_argument(
        "--finalize-figure5-shards",
        type=Path,
        metavar="CAMPAIGN_ROOT",
        help=(
            "validate a complete 60-job paper campaign, build the two compact "
            "aggregate CSVs, and render Figure 5"
        ),
    )
    result.add_argument(
        "--figure6-source",
        choices=("frozen", "generate"),
        default="frozen",
        help=(
            "render the frozen external aggregates (default), or train a "
            "raw Fashion-MNIST campaign shard"
        ),
    )
    result.add_argument(
        "--figure6-shard",
        metavar="INDEX/COUNT",
        help=(
            "deterministic campaign-arm shard for --figure6-source generate; "
            "required for the paper preset with COUNT >= 2"
        ),
    )
    result.add_argument(
        "--finalize-figure6-shards",
        type=Path,
        metavar="CAMPAIGN_ROOT",
        help=(
            "validate the complete 267-arm paper campaign and build the "
            "33/15/324 aggregate CSVs for Figure 6"
        ),
    )
    return result


def _figures(values: Iterable[str]) -> List[str]:
    selected: List[str] = []
    for value in values:
        for token in value.split(","):
            token = token.strip().lower().replace("figure", "").replace("fig", "")
            if token == "all":
                return list(PLANS)
            try:
                normalized = str(int(token))
            except ValueError:
                raise ValueError("invalid --figure value: " + repr(token))
            if normalized not in PLANS:
                raise ValueError("--figure must select 1 through 8")
            if normalized not in selected:
                selected.append(normalized)
    return selected


def _print_list() -> None:
    width = max(len(name) for name, _ in PAPER_OBJECTS)
    for name, description in PAPER_OBJECTS:
        status = ""
        if name.startswith("figure-"):
            status = " [" + PLANS[name.split("-")[1]].status + "]"
        print(name.ljust(width) + "  " + description + status)


def _write_json(path: Path, value) -> None:
    with path.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _shard_options(args):
    return {
        "repeat_start": args.repeat_start,
        "repeat_stop": args.repeat_stop,
        "campaign": args.campaign,
        "budget_start": args.budget_start,
        "budget_stop": args.budget_stop,
    }


def _work_plans(
    figures,
    preset,
    shard,
    figure5_source="frozen",
    figure5_shard=None,
    figure6_source="frozen",
    figure6_shard=None,
):
    """Resolve every selected compute shard without loading a model or data."""

    validation_options = dict(shard)
    mnist_options = {key: value for key, value in shard.items() if key != "campaign"}
    plans = {}
    if "1" in figures:
        plans["1"] = {
            "gru": validation_work_plan("gru", preset=preset, **validation_options),
            "mlp": validation_work_plan("mlp", preset=preset, **validation_options),
        }
    if "2" in figures:
        plans["2"] = {
            "gru": validation_work_plan("gru", preset=preset, **validation_options)
        }
    if "4" in figures:
        plans["4"] = {"mnist": mnist_work_plan(preset=preset, **mnist_options)}
    if "5" in figures and figure5_source == "generate":
        plans["5"] = {"helena": helena_work_plan(preset, figure5_shard)}
    if "6" in figures and figure6_source == "generate":
        plans["6"] = {"fashion": fashion_work_plan(preset, figure6_shard)}
    if "7" in figures:
        plans["7"] = {
            "mlp": validation_work_plan("mlp", preset=preset, **validation_options)
        }
    return plans


def _dry_run(
    figures: Iterable[str],
    preset: str,
    device: str,
    layout: str,
    shard,
    work_plans,
    train_figure4: bool = False,
    figure5_source: str = "frozen",
    figure5_shard=None,
    finalize_figure5=None,
    figure6_source: str = "frozen",
    figure6_shard=None,
    finalize_figure6=None,
) -> None:
    resolved = []
    for figure in figures:
        plan = asdict(plan_for_figure(figure))
        plan["preset"] = preset
        plan["device"] = device
        if figure in ("1", "2"):
            plan["gru_layout"] = layout
        if (
            figure in ("1", "2", "4", "7")
            or (figure == "5" and figure5_source == "generate")
            or (figure == "6" and figure6_source == "generate")
        ):
            plan["shard"] = shard
            plan["resolved_work"] = work_plans[figure]
        if figure == "4":
            plan["checkpoint_mode"] = (
                "regenerate-under-output-dir"
                if train_figure4
                else "external-pretrained-pair"
            )
        if figure == "5":
            plan["source_mode"] = figure5_source
            if figure5_source == "generate":
                plan["figure5_shard"] = {
                    "index": figure5_shard[0],
                    "count": figure5_shard[1],
                }
            if finalize_figure5 is not None:
                plan["finalize_campaign_root"] = str(
                    Path(finalize_figure5).expanduser().resolve()
                )
        if figure == "6":
            plan["source_mode"] = figure6_source
            if figure6_source == "generate":
                plan["figure6_shard"] = {
                    "index": figure6_shard[0],
                    "count": figure6_shard[1],
                }
            if finalize_figure6 is not None:
                plan["finalize_campaign_root"] = str(
                    Path(finalize_figure6).expanduser().resolve()
                )
        resolved.append(plan)
    print(json.dumps(resolved, indent=2, sort_keys=True))


def _run_gru(preset: str, device: str, layout: str, shard):
    layouts = ("corrected", "historical") if layout == "both" else (layout,)
    return {
        selected: run_trace_validation(
            "gru", preset=preset, device=device, gru_layout=selected, **shard,
        )
        for selected in layouts
    }


def _execute_figure(
    figure: str,
    *,
    preset: str,
    device: str,
    layout: str,
    output_dir: Path,
    shard,
    train_figure4: bool = False,
    figure5_source: str = "frozen",
    figure5_shard=None,
    figure6_source: str = "frozen",
    figure6_shard=None,
):
    if figure == "1":
        return {
            "figure": 1,
            "status": "numeric components only; editable schematic missing",
            "dense_checks": dense_operator_checks(device),
            "gru": _run_gru(preset, device, layout, shard),
            "mlp": run_trace_validation("mlp", preset=preset, device=device, **shard),
        }
    if figure == "2":
        return {
            "figure": 2,
            "dense_checks": dense_operator_checks(device),
            "layouts": _run_gru(preset, device, layout, shard),
        }
    if figure in ("3", "8"):
        blocked_pythia(figure)
    if figure == "4":
        mnist_shard = {key: value for key, value in shard.items() if key != "campaign"}
        if train_figure4:
            checkpoint_root = output_dir / "figure_4_checkpoints"
            training = train_mnist_checkpoints(
                preset=preset, output_dir=checkpoint_root, device=device,
            )
            result = run_mnist_metrics(
                preset=preset,
                device=device,
                dataset_root=Path(training["dataset_root"]),
                checkpoint_root=checkpoint_root,
                **mnist_shard,
            )
            result["checkpoint_training"] = training
            return result
        return run_mnist_metrics(preset=preset, device=device, **mnist_shard)
    if figure == "5":
        if figure5_source == "frozen":
            return render_helena(output_dir)
        index, count = figure5_shard
        campaign_dir = (
            output_dir
            / "figure_5_campaign"
            / "shard_{:03d}_of_{:03d}".format(index, count)
        )
        generated = generate_helena_shard(
            campaign_dir, preset=preset, shard=figure5_shard, device=device,
        )
        return {
            "figure": 5,
            "status": "campaign-shard-complete",
            "source_mode": "generate",
            "campaign_dir": str(campaign_dir),
            "campaign": generated,
            "rendered": False,
        }
    if figure == "6":
        if figure6_source == "frozen":
            return render_fashion(output_dir)
        index, count = figure6_shard
        campaign_dir = (
            output_dir
            / "figure_6_campaign"
            / "shard_{:03d}_of_{:03d}".format(index, count)
        )
        generated = generate_fashion_shard(
            campaign_dir, preset=preset, shard=figure6_shard, device=device,
        )
        return {
            "figure": 6,
            "status": "campaign-shard-complete",
            "source_mode": "generate",
            "campaign_dir": str(campaign_dir),
            "campaign": generated,
            "rendered": False,
        }
    if figure == "7":
        return {
            "figure": 7,
            "dense_checks": dense_operator_checks(device),
            "results": run_trace_validation(
                "mlp", preset=preset, device=device, **shard
            ),
        }
    raise AssertionError("unhandled figure " + figure)


def _preflight(
    figures,
    preset,
    train_figure4=False,
    figure5_source="frozen",
    figure6_source="frozen",
):
    blocked = [
        figure
        for figure in figures
        if plan_for_figure(figure).status == "blocked-on-final-source"
    ]
    if blocked:
        details = "; ".join(
            "Figure {}: {}".format(
                figure, " ".join(plan_for_figure(figure).requirements)
            )
            for figure in blocked
        )
        raise ExternalRequirementError(details)

    external = {}
    if preset == "paper" and "4" in figures:
        if train_figure4:
            dataset = preflight_mnist_dataset(require_train=True)
            external["4"] = {
                "dataset_root": str(dataset),
                "checkpoint_mode": "regenerate-under-output-dir",
            }
        else:
            dataset, initial, final = preflight_mnist_inputs()
            external["4"] = {
                "dataset_root": str(dataset),
                "initial_checkpoint": str(initial),
                "final_checkpoint": str(final),
                "checkpoint_mode": "external-pretrained-pair",
            }
    if "5" in figures and figure5_source == "generate" and preset == "paper":
        dataset = preflight_mnist_dataset(require_train=True)
        external["5"] = {
            "dataset_root": str(dataset),
            "source_mode": "raw-generation",
        }
    if "6" in figures and figure6_source == "generate" and preset == "paper":
        external["6"] = {
            **preflight_fashion_inputs(),
            "source_mode": "raw-generation",
        }
    aggregate_figures = [
        figure
        for figure in figures
        if not (figure == "5" and figure5_source == "generate")
        and not (figure == "6" and figure6_source == "generate")
    ]
    external.update(preflight_aggregate_figures(aggregate_figures))
    return external


def _validate_slice(start, stop, label):
    if start is not None and start < 0:
        raise ValueError(label + " start must be nonnegative")
    if stop is not None and stop < 1:
        raise ValueError(label + " stop must be positive")
    if start is not None and stop is not None and start >= stop:
        raise ValueError(label + " start must be smaller than stop")


def main(argv=None) -> int:
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.list:
        _print_list()
        if not args.figure and not args.dry_run:
            return 0
    if (
        args.finalize_figure5_shards is not None
        and args.finalize_figure6_shards is not None
    ):
        argument_parser.error("select only one campaign finalization at a time")
    try:
        if args.finalize_figure5_shards is not None:
            default_figures = ["5"]
        elif args.finalize_figure6_shards is not None:
            default_figures = ["6"]
        else:
            default_figures = [] if not args.dry_run else ["all"]
        figures = _figures(args.figure or default_figures)
    except ValueError as error:
        argument_parser.error(str(error))
    if not figures:
        parser().error("select at least one --figure, or use --list")
    if args.train_figure4_checkpoints and "4" not in figures:
        argument_parser.error("--train-figure4-checkpoints requires --figure 4")
    if args.train_figure4_checkpoints and args.preset != "paper":
        argument_parser.error("--train-figure4-checkpoints requires --preset paper")
    if args.figure5_source == "generate" and "5" not in figures:
        argument_parser.error("--figure5-source generate requires --figure 5")
    if args.figure5_shard is not None and args.figure5_source != "generate":
        argument_parser.error("--figure5-shard requires --figure5-source generate")
    if args.finalize_figure5_shards is not None:
        if figures != ["5"] or args.preset != "paper":
            argument_parser.error(
                "--finalize-figure5-shards requires only --figure 5 and "
                "--preset paper"
            )
        if args.figure5_source == "generate" or args.figure5_shard is not None:
            argument_parser.error(
                "finalization cannot be combined with Figure-5 generation flags"
            )
    if args.figure6_source == "generate" and "6" not in figures:
        argument_parser.error("--figure6-source generate requires --figure 6")
    if args.figure6_shard is not None and args.figure6_source != "generate":
        argument_parser.error("--figure6-shard requires --figure6-source generate")
    if args.finalize_figure6_shards is not None:
        if figures != ["6"] or args.preset != "paper":
            argument_parser.error(
                "--finalize-figure6-shards requires only --figure 6 and "
                "--preset paper"
            )
        if args.figure6_source == "generate" or args.figure6_shard is not None:
            argument_parser.error(
                "finalization cannot be combined with Figure-6 generation flags"
            )
    try:
        _validate_slice(args.repeat_start, args.repeat_stop, "repeat")
        _validate_slice(args.budget_start, args.budget_stop, "budget")
        shard = _shard_options(args)
        figure5_shard = (
            parse_helena_shard(args.figure5_shard, args.preset)
            if args.figure5_source == "generate"
            else None
        )
        figure6_shard = (
            parse_fashion_shard(args.figure6_shard, args.preset)
            if args.figure6_source == "generate"
            else None
        )
        work_plans = _work_plans(
            figures,
            args.preset,
            shard,
            args.figure5_source,
            figure5_shard,
            args.figure6_source,
            figure6_shard,
        )
    except ValueError as error:
        argument_parser.error(str(error))
    if args.dry_run:
        _dry_run(
            figures,
            args.preset,
            args.device,
            args.gru_layout,
            shard,
            work_plans,
            args.train_figure4_checkpoints,
            args.figure5_source,
            figure5_shard,
            args.finalize_figure5_shards,
            args.figure6_source,
            figure6_shard,
            args.finalize_figure6_shards,
        )
        return 0
    if args.output_dir is None:
        argument_parser.error("--output-dir is required when running experiments")

    if args.finalize_figure5_shards is not None:
        try:
            result = finalize_helena_campaign(
                args.finalize_figure5_shards, args.output_dir
            )
        except (ExternalRequirementError, ValueError) as error:
            print("Cannot finalize Figure 5: " + str(error), file=sys.stderr)
            return 2
        destination = args.output_dir.expanduser().resolve() / "figure_5.json"
        _write_json(destination, result)
        print("wrote " + str(destination))
        return 0

    if args.finalize_figure6_shards is not None:
        try:
            result = finalize_fashion_campaign(
                args.finalize_figure6_shards, args.output_dir, preset="paper",
            )
            result["render"] = render_fashion(
                args.output_dir, aggregate_root=args.output_dir
            )
        except (ExternalRequirementError, ValueError) as error:
            print("Cannot finalize Figure 6: " + str(error), file=sys.stderr)
            return 2
        destination = args.output_dir.expanduser().resolve() / "figure_6.json"
        _write_json(destination, result)
        print("wrote " + str(destination))
        return 0

    if args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            argument_parser.error(
                "CUDA was requested but torch.cuda.is_available() is false"
            )

    if args.preset == "paper" and work_plans:
        if not args.confirm_paper_scale:
            argument_parser.error(
                "paper-scale computation requires --confirm-paper-scale"
            )
        unsharded = [
            "Figure {}/{}".format(figure, name)
            for figure, plans in work_plans.items()
            for name, plan in plans.items()
            if not plan["is_partial"]
        ]
        if unsharded and not args.allow_unsharded_paper:
            argument_parser.error(
                "unsharded paper execution is disabled for "
                + ", ".join(unsharded)
                + "; select a strict subset with campaign/repeat/budget bounds "
                "or pass --allow-unsharded-paper"
            )

    try:
        external_inputs = _preflight(
            figures,
            args.preset,
            args.train_figure4_checkpoints,
            args.figure5_source,
            args.figure6_source,
        )
    except ExternalRequirementError as error:
        print("Cannot run selection: " + str(error), file=sys.stderr)
        return 2

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "paper": "arXiv:2511.10796v2",
        "preset": args.preset,
        "figures": figures,
        "device": args.device,
        "gru_layout": args.gru_layout,
        "shard": shard,
        "resolved_work": work_plans,
        "external_inputs": external_inputs,
        "train_figure4_checkpoints": args.train_figure4_checkpoints,
        "figure5_source": args.figure5_source,
        "figure5_shard": (
            {"index": figure5_shard[0], "count": figure5_shard[1]}
            if figure5_shard is not None
            else None
        ),
        "figure6_source": args.figure6_source,
        "figure6_shard": (
            {"index": figure6_shard[0], "count": figure6_shard[1]}
            if figure6_shard is not None
            else None
        ),
        "status": "running",
        "outputs": [],
    }
    manifest_path = output_dir / "run_manifest.json"
    _write_json(manifest_path, manifest)
    for figure in figures:
        try:
            result = _execute_figure(
                figure,
                preset=args.preset,
                device=args.device,
                layout=args.gru_layout,
                output_dir=output_dir,
                shard=shard,
                train_figure4=args.train_figure4_checkpoints,
                figure5_source=args.figure5_source,
                figure5_shard=figure5_shard,
                figure6_source=args.figure6_source,
                figure6_shard=figure6_shard,
            )
        except ExternalRequirementError as error:
            manifest["status"] = "failed"
            manifest["error"] = "Figure " + figure + ": " + str(error)
            _write_json(manifest_path, manifest)
            print("Cannot run " + manifest["error"], file=sys.stderr)
            return 2
        except Exception as error:
            manifest["status"] = "failed"
            manifest["error"] = "{}: {}".format(type(error).__name__, error)
            _write_json(manifest_path, manifest)
            raise
        destination = output_dir / ("figure_" + figure + ".json")
        _write_json(destination, result)
        manifest["outputs"].append(str(destination))
        _write_json(manifest_path, manifest)
        print("wrote " + str(destination))
    manifest["status"] = "complete"
    _write_json(manifest_path, manifest)
    print("wrote " + str(manifest_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
