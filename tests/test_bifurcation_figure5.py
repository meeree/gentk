"""Bounded checks for the Figure-5 raw generator."""

from __future__ import annotations

import json

import pytest

from research.bifurcation_gentk.center_manifold_2605_12763 import reproduce
from research.bifurcation_gentk.center_manifold_2605_12763.figure5_training import (
    PUBLISHED_COMMON_HORIZON,
    PUBLISHED_INITIAL_HASHES,
    initial_hashes,
    preset_config,
)


def test_figure5_paper_task_matches_frozen_initial_hashes():
    config = preset_config("paper")
    assert config.updates == PUBLISHED_COMMON_HORIZON + 1
    assert initial_hashes(config) == PUBLISHED_INITIAL_HASHES


def test_figure5_generated_smoke_is_resumable_and_renderable(tmp_path):
    output = tmp_path / "figure5"
    arguments = [
        "--preset",
        "smoke",
        "--figure",
        "5",
        "--figure5-source",
        "generate",
        "--output-dir",
        str(output),
    ]
    assert reproduce.main(arguments) == 0
    run = json.loads((output / "run_manifest.json").read_text())
    source = output / "figure_5_generated_source"
    generation = json.loads((source / "generation_manifest.json").read_text())
    assert run["status"] == "complete"
    assert generation["status"] == "complete"
    assert generation["ready_for_render"] is True
    assert "interrupted" in generation["rank_3_lineage"]
    assert (output / "figure_5/figure_5_low_rank_natural_gradient.pdf").is_file()
    for condition in ("sgd", "rank_1", "rank_3"):
        condition_manifest = json.loads(
            (source / condition / "generation_manifest.json").read_text()
        )
        assert condition_manifest["status"] == "complete"
        assert (source / condition / "resume_state.pt").is_file()

    assert (
        reproduce.main(
            arguments[:-2]
            + ["--resume-figure5-generation", "--output-dir", str(output),]
        )
        == 0
    )


def test_figure5_paper_generation_requires_confirmation(tmp_path):
    output = tmp_path / "paper"
    with pytest.raises(SystemExit):
        reproduce.main(
            [
                "--preset",
                "paper",
                "--figure",
                "5",
                "--figure5-source",
                "generate",
                "--output-dir",
                str(output),
            ]
        )
    assert not output.exists()
