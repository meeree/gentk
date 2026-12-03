"""Bounded tests for the source-only trace-paper reproduction package."""

from __future__ import annotations

import json
import struct

import pytest
import torch

from gentk import MatrixWrapper
from gentk.trace_estimation import trace_hupp_op
from research.papers.trace_estimation_iclr.paper_experiments.estimators import (
    historical_panel_m6_hutchpp,
    historical_pythia_m6_hutchpp,
    historical_pythia_plain_one_sided,
)
from research.papers.trace_estimation_iclr.paper_experiments.validation import (
    dense_operator_checks,
    validation_work_plan,
)
from research.papers.trace_estimation_iclr.paper_experiments.mnist_metrics import (
    load_mnist_split,
    train_mnist_checkpoints,
)
from research.papers.trace_estimation_iclr import reproduce as trace_reproduce


main = trace_reproduce.main


def _write_idx_split(root, split, images, labels):
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    prefix = "train" if split == "train" else "t10k"
    image_path = raw / (prefix + "-images-idx3-ubyte")
    label_path = raw / (prefix + "-labels-idx1-ubyte")
    image_path.write_bytes(
        struct.pack(">IIII", 2051, len(labels), 28, 28) + bytes(images)
    )
    label_path.write_bytes(struct.pack(">II", 2049, len(labels)) + bytes(labels))


def test_trace_cli_pythia_dry_run_is_bounded_and_complete(capsys):
    assert main(["--dry-run", "--preset", "paper", "--figure", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    plan = payload[0]
    assert plan["status"] == "blocked-on-final-source"
    assert plan["configuration"]["model"] == "EleutherAI/pythia-410m-deduped"
    assert plan["configuration"]["state_dimension"] == 393216
    assert plan["configuration"]["budgets"] == [6, 12, 24, 48, 96]


def test_trace_paper_dry_run_resolves_shard_without_writing(tmp_path, capsys):
    output = tmp_path / "must-not-exist"
    assert (
        main(
            [
                "--dry-run",
                "--preset",
                "paper",
                "--figure",
                "2",
                "--campaign",
                "small",
                "--repeat-start",
                "0",
                "--repeat-stop",
                "1",
                "--budget-start",
                "0",
                "--budget-stop",
                "1",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    work = payload[0]["resolved_work"]["gru"]
    assert work["repeat_indices"] == [0]
    assert work["campaigns"]["small"]["budget_indices"] == [0]
    assert work["is_partial"] is True
    assert not output.exists()


def test_figure4_checkpoint_regeneration_is_explicit_in_dry_run(tmp_path, capsys):
    output = tmp_path / "must-not-exist"
    assert (
        main(
            [
                "--dry-run",
                "--preset",
                "paper",
                "--figure",
                "4",
                "--train-figure4-checkpoints",
                "--repeat-stop",
                "1",
                "--budget-stop",
                "1",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["checkpoint_mode"] == "regenerate-under-output-dir"
    assert not output.exists()

    with pytest.raises(SystemExit):
        main(
            [
                "--preset",
                "smoke",
                "--figure",
                "4",
                "--train-figure4-checkpoints",
                "--output-dir",
                str(output),
            ]
        )
    assert not output.exists()


def test_raw_idx_loader_and_resumable_smoke_checkpoint_training(tmp_path):
    root = tmp_path / "idx"
    image_values = bytearray(3 * 28 * 28)
    image_values[28 * 28 : 2 * 28 * 28] = bytes([255]) * (28 * 28)
    _write_idx_split(root, "test", image_values, bytearray([1, 2, 3]))
    images, labels = load_mnist_split(root, "test")
    assert images.shape == (3, 1, 28, 28)
    assert labels.tolist() == [1, 2, 3]
    assert images[1].mean() > images[0].mean()

    output = tmp_path / "checkpoints"
    first = train_mnist_checkpoints(preset="smoke", output_dir=output)
    assert first["status"] == "complete"
    assert first["completed_epochs"] == 1
    initial = torch.load(output / "model_init_0.pt", weights_only=True)
    final = torch.load(output / "model_final_0.pt", weights_only=True)
    assert any(not torch.equal(initial[name], final[name]) for name in initial)

    # Mimic interruption after the epoch state was committed but before the
    # portable final checkpoint/manifest transition. The rerun must resume.
    partial = dict(first)
    partial["status"] = "running"
    (output / "training_manifest.json").write_text(json.dumps(partial))
    (output / "model_final_0.pt").unlink()
    resumed = train_mnist_checkpoints(preset="smoke", output_dir=output)
    assert resumed["status"] == "complete"
    assert resumed["resume_count"] == 1
    assert (output / "model_final_0.pt").is_file()


def test_trace_paper_execution_needs_confirmation_and_real_shard(tmp_path):
    missing_confirmation = tmp_path / "missing-confirmation"
    with pytest.raises(SystemExit):
        main(
            [
                "--preset",
                "paper",
                "--figure",
                "2",
                "--repeat-stop",
                "1",
                "--output-dir",
                str(missing_confirmation),
            ]
        )
    assert not missing_confirmation.exists()

    unsharded = tmp_path / "unsharded"
    with pytest.raises(SystemExit):
        main(
            [
                "--preset",
                "paper",
                "--figure",
                "2",
                "--confirm-paper-scale",
                "--repeat-start",
                "0",
                "--repeat-stop",
                "50",
                "--output-dir",
                str(unsharded),
            ]
        )
    assert not unsharded.exists()


def test_trace_blocked_or_invalid_selection_writes_nothing(tmp_path):
    blocked = tmp_path / "blocked"
    assert (
        main(["--preset", "smoke", "--figure", "2,3", "--output-dir", str(blocked),])
        == 2
    )
    assert not blocked.exists()

    invalid = tmp_path / "invalid"
    with pytest.raises(SystemExit):
        main(
            [
                "--preset",
                "smoke",
                "--figure",
                "2",
                "--budget-stop",
                "2",
                "--output-dir",
                str(invalid),
            ]
        )
    assert not invalid.exists()


def test_trace_external_inputs_are_preflighted_before_output(tmp_path, monkeypatch):
    monkeypatch.delenv("GENTK_TRACE_MNIST_ROOT", raising=False)
    monkeypatch.delenv("GENTK_TRACE_MNIST_CHECKPOINT_DIR", raising=False)
    mnist = tmp_path / "mnist-missing"
    assert (
        main(
            [
                "--preset",
                "paper",
                "--figure",
                "4",
                "--confirm-paper-scale",
                "--repeat-stop",
                "1",
                "--budget-stop",
                "1",
                "--output-dir",
                str(mnist),
            ]
        )
        == 2
    )
    assert not mnist.exists()

    regenerated = tmp_path / "mnist-regeneration-missing-data"
    assert (
        main(
            [
                "--preset",
                "paper",
                "--figure",
                "4",
                "--train-figure4-checkpoints",
                "--confirm-paper-scale",
                "--repeat-stop",
                "1",
                "--budget-stop",
                "1",
                "--output-dir",
                str(regenerated),
            ]
        )
        == 2
    )
    assert not regenerated.exists()

    for figure, variable in (
        ("5", "GENTK_TRACE_HELENA_DATA"),
        ("6", "GENTK_TRACE_FASHION_ROOT"),
    ):
        monkeypatch.delenv(variable, raising=False)
        output = tmp_path / ("aggregate-" + figure)
        assert (
            main(
                ["--preset", "smoke", "--figure", figure, "--output-dir", str(output),]
            )
            == 2
        )
        assert not output.exists()


def test_trace_runtime_failure_leaves_truthful_incremental_manifest(
    tmp_path, monkeypatch
):
    def fake_execute(figure, **_):
        if figure == "2":
            return {"figure": 2, "sentinel": True}
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(trace_reproduce, "_execute_figure", fake_execute)
    output = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match="synthetic failure"):
        main(
            ["--preset", "smoke", "--figure", "2,7", "--output-dir", str(output),]
        )

    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error"] == "RuntimeError: synthetic failure"
    assert manifest["outputs"] == [str(output / "figure_2.json")]
    assert json.loads((output / "figure_2.json").read_text())["sentinel"] is True


def test_trace_smoke_cli_completes_both_gru_layouts(tmp_path):
    output = tmp_path / "smoke"
    assert (
        main(
            [
                "--preset",
                "smoke",
                "--figure",
                "2",
                "--gru-layout",
                "both",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    manifest = json.loads((output / "run_manifest.json").read_text())
    result = json.loads((output / "figure_2.json").read_text())
    assert manifest["status"] == "complete"
    assert set(result["layouts"]) == {"corrected", "historical"}
    assert all(value["records"] for value in result["layouts"].values())


def test_validation_work_plan_detects_noop_and_real_shards():
    full = validation_work_plan("gru", preset="paper", repeat_start=0, repeat_stop=50,)
    assert full["is_partial"] is False

    partial = validation_work_plan(
        "gru",
        preset="paper",
        campaign="small",
        repeat_start=0,
        repeat_stop=1,
        budget_start=0,
        budget_stop=1,
    )
    assert partial["selected_points"] == 1
    assert partial["is_partial"] is True


def test_trace_dense_checks_cover_canonical_operator_path():
    checks = dense_operator_checks()
    assert checks["rank_two_trace"] == 8.0
    assert checks["rank_two_hutchpp"] == 8.0
    assert checks["jacobian_ntk_trace"] > 0
    assert checks["jacobian_ntk_symmetry_error"] < 1e-4


def test_current_and_historical_hutchpp_action_allocations(counting_matrix):
    matrix = torch.diag(torch.arange(1.0, 9.0))
    operator = counting_matrix(matrix)

    torch.manual_seed(12)
    trace_hupp_op(operator, nsamp=12)
    assert operator.actions == 12  # q=r=4: 2q+r

    operator.actions = 0
    historical_panel_m6_hutchpp(
        operator, 12, generator=torch.Generator().manual_seed(12)
    )
    assert operator.actions == 9  # q=2, r=5: 2q+r

    operator.actions = 0
    historical_pythia_m6_hutchpp(
        operator, 6, generator=torch.Generator().manual_seed(12)
    )
    assert operator.actions == 4  # q=1, r=2: 2q+r

    operator.actions = 0
    historical_panel_m6_hutchpp(
        operator, 6, generator=torch.Generator().manual_seed(12)
    )
    assert operator.actions == 6  # odd-leftover rule changes q from 1 to 2


def test_historical_pythia_variants_are_tiny_and_deterministic():
    operator = MatrixWrapper(torch.diag(torch.tensor([4.0, 2.0, 1.0, 0.5])))
    first = historical_pythia_m6_hutchpp(
        operator, 6, generator=torch.Generator().manual_seed(27)
    )
    second = historical_pythia_m6_hutchpp(
        operator, 6, generator=torch.Generator().manual_seed(27)
    )
    torch.testing.assert_close(first, second)

    identity = MatrixWrapper(torch.eye(4))
    plain = historical_pythia_plain_one_sided(
        identity, 3, generator=torch.Generator().manual_seed(28)
    )
    torch.testing.assert_close(plain, torch.tensor(4.0))
