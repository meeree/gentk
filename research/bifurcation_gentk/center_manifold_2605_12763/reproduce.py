#!/usr/bin/env python3
"""Reproduction CLI for arXiv:2605.12763v2.

Examples
--------
List the provenance and support status of every figure::

    python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce --list

Inspect a run without creating the output directory::

    python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce --preset smoke --figure 2 --figure 3 --dry-run

Run the maintained CPU smoke reproductions::

    python -m research.bifurcation_gentk.center_manifold_2605_12763.reproduce --preset smoke --output-dir /tmp/cmrl-smoke
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Iterable, List, Sequence


FIGURES = {
    1: {
        "title": "Student--teacher pitchfork and GeNTK distortion",
        "status": "external-runnable",
        "reason": (
            "The v7 numerical lineage can be regenerated from source or rendered from "
            "the frozen out_zoom_dense_3 bundle. The paper PDF is a manual v8 composite."
        ),
        "source": "figure1_training.py + external_figures.py",
    },
    2: {
        "title": "Normal-form parameter-sensitivity landscapes",
        "status": "runnable",
        "reason": "Self-contained NumPy/Matplotlib implementation with explicit equation mode.",
        "source": "normal_forms.py",
    },
    3: {
        "title": "Five dense-coupled RNN bifurcations and CMRL validation",
        "status": "runnable",
        "reason": "Shared canonical dense construction and full-parameter tangent propagation.",
        "source": "dense_validation.py",
    },
    4: {
        "title": "Joint fixed-point--orbit task",
        "status": "external-runnable",
        "reason": (
            "The clean renderer reads the documented external 2M-step chain, continuation, "
            "operator measurements, and five checkpoints, then emits raw panels in final order."
        ),
        "source": "external_figures.py + external paired-motif run",
    },
    5: {
        "title": "Low-rank natural-gradient intervention",
        "status": "external-runnable",
        "reason": (
            "The SGD/rank-1/rank-3 common horizon can be regenerated or read from "
            "the frozen logs. Rank 3 remains an explicitly incomplete source lineage."
        ),
        "source": "figure5_training.py + external_figures.py",
    },
    6: {
        "title": "15-task LeakyRNN / MemoryPro operator signatures",
        "status": "external-audit",
        "reason": (
            "The audit renderer keeps model-parameter continuation and fixation-input GeNTK "
            "on separate axes. An explicit corrected-fixation mode uses post-paper data."
        ),
        "source": "external_figures.py + external flexible-multitask run",
    },
    7: {
        "title": "Full dense-coupled CMRL operator validation",
        "status": "runnable",
        "reason": "Uses the same measurements as Figure 3 and exposes all five reported metrics.",
        "source": "dense_validation.py",
    },
}

FIGURE1_ROOT_ENV = "GENTK_BIF_FIGURE1_ROOT"
PAIRED_ROOT_ENV = "GENTK_BIF_PAIRED_ROOT"
FIGURE6_ROOT_ENV = "GENTK_BIF_FIGURE6_ROOT"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="list every figure and its support status"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved plan without computing or writing",
    )
    parser.add_argument("--preset", choices=("smoke", "paper"), default="smoke")
    parser.add_argument(
        "--figure",
        action="append",
        type=int,
        choices=tuple(FIGURES),
        help="figure number; repeat to select multiple (default: maintained Figures 2, 3, and 7)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="required for a real run; source data are never written here",
    )
    parser.add_argument(
        "--normal-form-mode",
        choices=("paper-faithful", "corrected"),
        default="paper-faithful",
        help="Figure 2 equations: original figure source or Table-1-corrected signs/rotation",
    )
    parser.add_argument(
        "--figure1-root",
        type=Path,
        help=(
            "external out_zoom_dense_3 root; alternatively set "
            + FIGURE1_ROOT_ENV
        ),
    )
    parser.add_argument(
        "--figure1-source",
        choices=("frozen", "generate"),
        default="frozen",
        help=(
            "render the size-validated frozen run (use --verify-inputs for "
            "hashes) or regenerate the v7 numerical lineage"
        ),
    )
    parser.add_argument(
        "--resume-figure1-generation",
        action="store_true",
        help="resume an interrupted generated Figure-1 run with matching config",
    )
    parser.add_argument(
        "--confirm-paper-scale",
        action="store_true",
        help="required to launch paper-scale Figure-1 or Figure-5 generation",
    )
    parser.add_argument(
        "--paired-root",
        type=Path,
        help=(
            "external paired-motif data root for Figures 4/5; alternatively set "
            + PAIRED_ROOT_ENV
        ),
    )
    parser.add_argument(
        "--figure5-source",
        choices=("frozen", "generate"),
        default="frozen",
        help="render the frozen intervention logs or regenerate their common horizon",
    )
    parser.add_argument(
        "--resume-figure5-generation",
        action="store_true",
        help="resume matching Figure-5 SGD/rank-1/rank-3 generation state",
    )
    parser.add_argument(
        "--figure5-device",
        default="cpu",
        help="torch device used only by --figure5-source generate",
    )
    parser.add_argument(
        "--figure6-root",
        type=Path,
        help=(
            "external flexible-multitask paper-run root; alternatively set "
            + FIGURE6_ROOT_ENV
        ),
    )
    parser.add_argument(
        "--figure6-lineage",
        choices=("paper-audit", "corrected-fixation"),
        default="paper-audit",
        help="separate the published mismatched axes or use the post-paper corrected path",
    )
    parser.add_argument(
        "--include-heavy-pca",
        action="store_true",
        help="also load the 470 MB Figure-6 trajectory archive and render the PCA panel",
    )
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="hash every external input for which FIGURE_MAP records a SHA-256",
    )
    return parser


def _selected_figures(values: Sequence[int]) -> List[int]:
    return sorted(set(values if values else (2, 3, 7)))


def _external_root(value: Path, environment: str) -> Path:
    configured = value or os.environ.get(environment)
    if configured:
        return Path(configured).expanduser().resolve()
    return Path("<unset:{}>".format(environment))


def _missing_external_roots(selected, args) -> List[str]:
    missing = []
    if (
        1 in selected
        and args.figure1_source == "frozen"
        and args.figure1_root is None
        and not os.environ.get(FIGURE1_ROOT_ENV)
    ):
        missing.append("--figure1-root or " + FIGURE1_ROOT_ENV)
    if (
        (4 in selected or (5 in selected and args.figure5_source == "frozen"))
        and args.paired_root is None
        and not os.environ.get(PAIRED_ROOT_ENV)
    ):
        missing.append("--paired-root or " + PAIRED_ROOT_ENV)
    if (
        6 in selected
        and args.figure6_root is None
        and not os.environ.get(FIGURE6_ROOT_ENV)
    ):
        missing.append("--figure6-root or " + FIGURE6_ROOT_ENV)
    return missing


def _print_list() -> None:
    print("arXiv:2605.12763v2 figure map")
    for number, record in FIGURES.items():
        print("  Figure {} [{status}] {title}".format(number, **record))
        print("    source: {}".format(record["source"]))
        print("    {}".format(record["reason"]))
    print(
        "  Table 1 [analytic] normal forms are encoded in normal_forms.py corrected mode"
    )
    print("Full provenance, inputs, hashes, and caveats: FIGURE_MAP.md")


def _resolved_plan(
    selected: Iterable[int],
    preset: str,
    mode: str,
    output_dir: Path,
    roots=None,
    figure1_source: str = "frozen",
    figure5_source: str = "frozen",
    figure6_lineage: str = "paper-audit",
    include_heavy_pca: bool = False,
) -> dict:
    selected = list(selected)
    plan = {
        "paper": "arXiv:2605.12763v2",
        "preset": preset,
        "figures": selected,
        "normal_form_mode": mode,
        "figure1_source": figure1_source,
        "figure5_source": figure5_source,
        "output_dir": str(output_dir),
        "will_create_output_dir": True,
        "jobs": [],
    }
    if 2 in selected:
        from .normal_forms import preset_parameters

        plan["jobs"].append(
            {
                "figures": [2],
                "status": "runnable",
                "parameters": preset_parameters(preset),
                "implementation": "normal_forms.py",
            }
        )
    dense = [figure for figure in selected if figure in (3, 7)]
    if dense:
        from .dense_validation import preset_config

        config = preset_config(preset)
        plan["jobs"].append(
            {
                "figures": dense,
                "status": "runnable",
                "parameters": {
                    "hidden": config.hidden,
                    "seeds": config.seeds,
                    "distances": list(config.distances),
                    "tangent_steps": config.tangent_steps,
                    "keep": config.keep,
                    "batch": config.batch,
                    "parameter_count": config.hidden * config.hidden + config.hidden,
                },
                "implementation": "dense_validation.py",
            }
        )
    if 1 in selected and figure1_source == "generate":
        from .figure1_training import preset_config as figure1_config

        plan["jobs"].append(
            {
                "figures": [1],
                "status": "raw-generator-runnable",
                "implementation": "figure1_training.py + external_figures.py",
                "parameters": asdict(figure1_config(preset)),
                "resumable": True,
                "paper_composite": "manual v8 unavailable",
            }
        )
    if 5 in selected and figure5_source == "generate":
        from .figure5_training import preset_config as figure5_config

        plan["jobs"].append(
            {
                "figures": [5],
                "status": "raw-generator-runnable",
                "implementation": "figure5_training.py + external_figures.py",
                "parameters": asdict(figure5_config(preset)),
                "resumable": True,
                "scientific_limit": (
                    "rank-3 source was interrupted at step 236500; generation "
                    "reproduces the published common horizon only"
                ),
            }
        )
    external = [
        figure
        for figure in selected
        if figure in (4, 6)
        or (figure == 5 and figure5_source == "frozen")
        or (figure == 1 and figure1_source == "frozen")
    ]
    if external:
        from .external_figures import inspect_requirements, requirements_for_figure
        if roots is None:
            raise ValueError("external figure plans require explicit input roots")
        for figure in external:
            requirements = requirements_for_figure(
                figure,
                roots,
                figure6_lineage=figure6_lineage,
                include_heavy_pca=include_heavy_pca,
            )
            plan["jobs"].append(
                {
                    "figures": [figure],
                    "status": FIGURES[figure]["status"],
                    "implementation": "external_figures.py",
                    "external_inputs": inspect_requirements(requirements),
                    "figure6_lineage": figure6_lineage if figure == 6 else None,
                }
            )
    for figure in selected:
        if FIGURES[figure]["status"] not in (
            "runnable",
            "external-runnable",
            "external-audit",
        ):
            plan["jobs"].append(
                {
                    "figures": [figure],
                    "status": "blocked",
                    "source": FIGURES[figure]["source"],
                    "reason": FIGURES[figure]["reason"],
                }
            )
    return plan


def _dependency_error(selected: Sequence[int]) -> str:
    requirements = {"numpy": "numpy", "matplotlib": "matplotlib"}
    if any(figure in (1, 3, 4, 5, 7) for figure in selected):
        requirements.update({"scipy": "scipy", "torch": "torch"})
    missing = [
        distribution
        for module, distribution in requirements.items()
        if importlib.util.find_spec(module) is None
    ]
    if not missing:
        return ""
    return (
        "missing runtime dependencies: {}. From the repository root run "
        "`python -m pip install -e '.[examples]'` (SciPy and Torch are base dependencies)."
    ).format(", ".join(missing))


def main(argv: Sequence[str] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.list:
        _print_list()
        return 0
    selected = _selected_figures(args.figure)
    from .external_figures import ExternalInputError, ExternalRoots
    roots = ExternalRoots(
        figure1=_external_root(args.figure1_root, FIGURE1_ROOT_ENV),
        paired=_external_root(args.paired_root, PAIRED_ROOT_ENV),
        figure6=_external_root(args.figure6_root, FIGURE6_ROOT_ENV),
    )
    output_dir = args.output_dir or Path("<required-for-run>")
    plan = _resolved_plan(
        selected,
        args.preset,
        args.normal_form_mode,
        output_dir,
        roots,
        args.figure1_source,
        args.figure5_source,
        args.figure6_lineage,
        args.include_heavy_pca,
    )
    if args.dry_run:
        plan["will_create_output_dir"] = False
        plan["missing_external_root_configuration"] = _missing_external_roots(
            selected, args
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    missing_roots = _missing_external_roots(selected, args)
    if missing_roots:
        parser.error(
            "configure frozen external inputs with " + ", ".join(missing_roots)
        )

    if args.resume_figure1_generation and (
        args.figure1_source != "generate" or 1 not in selected
    ):
        parser.error(
            "--resume-figure1-generation requires --figure 1 "
            "--figure1-source generate"
        )
    if args.resume_figure5_generation and (
        args.figure5_source != "generate" or 5 not in selected
    ):
        parser.error(
            "--resume-figure5-generation requires --figure 5 "
            "--figure5-source generate"
        )

    if args.output_dir is None:
        parser.error("--output-dir is required when running experiments")
    if (
        args.preset == "paper"
        and (
            (1 in selected and args.figure1_source == "generate")
            or (5 in selected and args.figure5_source == "generate")
        )
        and not args.confirm_paper_scale
    ):
        parser.error(
            "paper raw generation requires --confirm-paper-scale after "
            "reviewing --dry-run"
        )

    blocked = [
        figure
        for figure in selected
        if FIGURES[figure]["status"]
        not in ("runnable", "external-runnable", "external-audit")
    ]
    if blocked:
        print(
            "Cannot reproduce requested external figure(s): {}".format(
                ", ".join(map(str, blocked))
            ),
            file=sys.stderr,
        )
        for figure in blocked:
            print(
                "Figure {}: {}".format(figure, FIGURES[figure]["reason"]),
                file=sys.stderr,
            )
            print(
                "  canonical external source: {}".format(FIGURES[figure]["source"]),
                file=sys.stderr,
            )
        print(
            "See FIGURE_MAP.md for exact inputs and the paper-faithful/corrected lineage.",
            file=sys.stderr,
        )
        return 2

    dependency_error = _dependency_error(selected)
    if dependency_error:
        print(dependency_error, file=sys.stderr)
        return 2
    written = []
    external_inputs = {}
    external = [
        figure
        for figure in selected
        if figure in (4, 6)
        or (figure == 5 and args.figure5_source == "frozen")
        or (figure == 1 and args.figure1_source == "frozen")
    ]
    # Validate every selected frozen input before a running manifest or panel
    # is written. Generated Figures 1 and 5 have no external input contract.
    if external:
        from .external_figures import preflight_external_figures
        try:
            external_inputs = preflight_external_figures(
                external,
                roots,
                figure6_lineage=args.figure6_lineage,
                include_heavy_pca=args.include_heavy_pca,
                verify_hashes=args.verify_inputs,
            )
        except ExternalInputError as error:
            print(str(error), file=sys.stderr)
            return 2
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "paper": "arXiv:2605.12763v2",
        "preset": args.preset,
        "figures": selected,
        "normal_form_mode": args.normal_form_mode,
        "figure1_source": args.figure1_source,
        "figure5_source": args.figure5_source,
        "figure6_lineage": args.figure6_lineage,
        "verify_input_hashes": bool(args.verify_inputs),
        "external_roots": {
            "figure1": str(roots.figure1),
            "paired": str(roots.paired),
            "figure6": str(roots.figure6),
        },
        "external_inputs": external_inputs,
        "python": platform.python_version(),
        "outputs": [],
        "status": "running",
    }
    manifest_path = output_dir / "run_manifest.json"

    def update_manifest():
        manifest["outputs"] = [str(path) for path in written]
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    update_manifest()
    try:
        if 1 in selected and args.figure1_source == "generate":
            from .external_figures import reproduce_figure1
            from .figure1_training import generate_figure1_source

            source_root = output_dir / "figure_1_generated_source"
            manifest["figure1_generation"] = generate_figure1_source(
                source_root, args.preset, resume=args.resume_figure1_generation,
            )
            written.extend(reproduce_figure1(source_root, output_dir / "figure_1"))
            update_manifest()

        if 5 in selected and args.figure5_source == "generate":
            from .external_figures import reproduce_figure5
            from .figure5_training import generate_figure5_source

            source_root = output_dir / "figure_5_generated_source"
            manifest["figure5_generation"] = generate_figure5_source(
                source_root,
                args.preset,
                device=args.figure5_device,
                resume=args.resume_figure5_generation,
            )
            written.extend(reproduce_figure5(source_root, output_dir / "figure_5"))
            update_manifest()

        if external:
            from .external_figures import reproduce_external_figures
            external_written, _ = reproduce_external_figures(
                external,
                roots,
                output_dir,
                figure6_lineage=args.figure6_lineage,
                include_heavy_pca=args.include_heavy_pca,
                verify_hashes=args.verify_inputs,
                validated_inputs=external_inputs,
            )
            written.extend(external_written)
            update_manifest()

        if 2 in selected:
            from .normal_forms import reproduce_figure2
            written.extend(
                reproduce_figure2(output_dir, args.preset, args.normal_form_mode)
            )
            update_manifest()

        dense = [figure for figure in selected if figure in (3, 7)]
        if dense:
            from .dense_validation import reproduce_dense_figures
            written.extend(reproduce_dense_figures(output_dir, args.preset, dense))
            update_manifest()
    except ExternalInputError as error:
        manifest["status"] = "failed"
        manifest["error"] = "ExternalInputError: " + str(error)
        update_manifest()
        print(str(error), file=sys.stderr)
        return 2
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = "{}: {}".format(type(error).__name__, error)
        update_manifest()
        raise

    manifest["status"] = "complete"
    update_manifest()
    print("Wrote {} generated files to {}".format(len(written) + 1, output_dir))
    for path in written:
        print("  {}".format(path))
    print("  {}".format(manifest_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
