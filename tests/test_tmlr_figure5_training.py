"""Focused coverage for the archived TMLR Figure 5 campaign."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch


def test_figure5_archive_training_grid_matches_recovered_source():
    from research.papers.tmlr_gentk import student_teacher

    configs = list(student_teacher._figure5_training_configs("paper", "archive"))
    assert len(configs) == 6
    assert not list(student_teacher._figure5_training_configs("paper", "manuscript"))
    assert {
        (config.rnn.trainable, config.rnn.student_gain, config.requested_input_rank)
        for config in configs
    } == {
        ("recurrent", 0.5, 15),
        ("recurrent", 1.5, 15),
        ("recurrent", 2.0, 15),
        ("input", 0.5, 15),
        ("input", 1.5, 30),
        ("input", 2.0, 30),
    }
    assert all(
        config.steps == 100_000
        and config.eval_every == 250
        and config.rnn.batch_size == 128
        and config.eval_batch_size == 512
        and config.rnn.teacher_gain == 1.0
        and config.rnn.hidden_size == 64
        and config.rnn.sequence_length == 40
        and config.rnn.input_size == 16
        and config.rnn.probes == 50
        and config.learning_rate == 1e-2
        and config.momentum == 0.0
        and config.weight_decay == 0.0
        and config.grad_clip is None
        for config in configs
    )
    assert {
        config.rnn.input_rank for config in configs if config.requested_input_rank == 30
    } == {16}

    expected = student_teacher._figure5_training_expected("paper", "archive")
    assert len(expected) == 6 * 401
    assert len({(row["run_id"], row["step"]) for row in expected}) == len(expected)


def test_figure5_training_is_resumable_and_freezes_inactive_blocks(
    tmp_path, monkeypatch
):
    from research.papers.tmlr_gentk import student_teacher

    training = next(iter(student_teacher._figure5_training_configs("smoke", "archive")))
    system = student_teacher.make_system(training.rnn)
    assert system.student.weight_hh.requires_grad
    assert not system.student.weight_ih.requires_grad
    assert not system.student.bias_ih.requires_grad
    assert not any(parameter.requires_grad for parameter in system.teacher.parameters())
    input_training = list(
        student_teacher._figure5_training_configs("smoke", "archive")
    )[1]
    input_system = student_teacher.make_system(input_training.rnn)
    assert input_system.student.weight_ih.requires_grad
    assert input_system.student.bias_ih.requires_grad
    assert not input_system.student.weight_hh.requires_grad

    original_evaluate = student_teacher._evaluate_training_run
    evaluations = 0

    def interrupt_after_two_checkpoints(system, config, last_loss):
        nonlocal evaluations
        evaluations += 1
        if evaluations == 3:
            raise RuntimeError("simulated interruption")
        return original_evaluate(system, config, last_loss)

    run_dir = tmp_path / training.run_id
    monkeypatch.setattr(
        student_teacher, "_evaluate_training_run", interrupt_after_two_checkpoints
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        student_teacher._train_figure5_run(run_dir, training)
    interrupted = json.loads((run_dir / "training_manifest.json").read_text())
    assert interrupted["status"] == "failed"
    assert interrupted["completed_step"] == 2
    assert (run_dir / "training_state.pt").is_file()

    monkeypatch.setattr(student_teacher, "_evaluate_training_run", original_evaluate)
    history = student_teacher._train_figure5_run(run_dir, training)
    assert [row["step"] for row in history] == [1, 2, 3, 4]
    assert all(
        torch.isfinite(torch.as_tensor(row[key]))
        for row in history
        for key in (
            "train_loss",
            "test_loss",
            "temporal_effective_rank",
            "relative_target_overlap",
        )
    )
    complete = json.loads((run_dir / "training_manifest.json").read_text())
    assert complete["status"] == "complete"
    assert complete["completed_step"] == training.steps
    final_path = run_dir / "model_final.pt"
    final_timestamp = final_path.stat().st_mtime_ns
    final = torch.load(final_path, map_location="cpu")
    assert set(final["system"]) == {
        "student",
        "teacher",
        "readout_weight",
        "readout_bias",
        "input_basis",
    }

    assert student_teacher._train_figure5_run(run_dir, training) == history
    assert final_path.stat().st_mtime_ns == final_timestamp


def test_figure5_archive_shards_require_and_render_both_raw_products(tmp_path):
    from research.papers.tmlr_gentk import student_teacher
    from research.papers.tmlr_gentk.plotting import write_rows_csv

    initialization_rows = []
    for index, (requested_rank, config) in enumerate(
        student_teacher._figure5_configs("smoke", "archive")
    ):
        initialization_rows.append(
            {
                **asdict(config),
                "requested_input_rank": requested_rank,
                "temporal_effective_rank": 2.0 + index,
                "spatial_effective_rank": 3.0 + index,
                "relative_target_overlap": 0.01 + index / 100.0,
            }
        )
    trajectory_rows = [
        {
            **configuration,
            "test_loss": 1.0 / (1 + int(configuration["step"])),
            "temporal_effective_rank": 2.0 + index,
            "relative_target_overlap": 0.01 + index / 100.0,
        }
        for index, configuration in enumerate(
            student_teacher._figure5_training_expected("smoke", "archive")
        )
    ]

    initialization_paths = []
    for shard in range(2):
        shard_dir = tmp_path / "campaign" / "shard-{:03d}".format(shard)
        initialization_path = shard_dir / "figure_5_rnn.csv"
        write_rows_csv(initialization_path, initialization_rows[shard::2])
        write_rows_csv(shard_dir / "figure_5_training.csv", trajectory_rows[shard::2])
        initialization_paths.append(initialization_path)

    output = tmp_path / "final"
    result = student_teacher.finalize(
        output, "smoke", (5,), "archive", {5: tuple(initialization_paths)},
    )
    figure = result["figures"]["5"]
    assert figure["rows"] == 8
    assert figure["training_rows"] == 8
    assert Path(figure["figure"]).is_file()
    assert Path(figure["training_figure"]).is_file()

    (tmp_path / "campaign" / "shard-001" / "figure_5_training.csv").unlink()
    with pytest.raises(ValueError, match="expected 8 complete-grid rows"):
        student_teacher.finalize(
            tmp_path / "incomplete",
            "smoke",
            (5,),
            "archive",
            {5: tuple(initialization_paths)},
        )


def test_figure5_archive_is_cli_runnable_without_promoting_manuscript(tmp_path, capsys):
    from research.papers.tmlr_gentk import reproduce

    manuscript = reproduce._plan((5,), "paper", "manuscript")[0]
    archive = reproduce._plan((5,), "paper", "archive")[0]
    assert manuscript["status"] == "blocked"
    assert archive["status"] == "runnable"
    assert "manuscript settings remain blocked" in archive["scope_note"]

    output = tmp_path / "never-created"
    assert (
        reproduce.main(
            [
                "--preset",
                "paper",
                "--lineage",
                "archive",
                "--figure",
                "5",
                "--dry-run",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert not output.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["figures"][0]["status"] == "runnable"
