"""Bounded checks for the raw Figure-6 Fashion-MNIST campaign."""

from __future__ import annotations

from collections import Counter
import csv
import json

import pytest
import torch
from torch.func import functional_call, jacrev

from research.papers.trace_estimation_iclr import reproduce
from research.papers.trace_estimation_iclr.paper_experiments import fashion_campaign


def test_fashion_paper_grid_is_exact_and_deterministically_sharded():
    arms = fashion_campaign.campaign_arms("paper")
    assert len(arms) == 267
    assert len(fashion_campaign.campaign_jobs("paper")) == 39
    assert Counter(arm.family for arm in arms) == {
        "logits": 198,
        "hidden": 45,
        "focus": 24,
    }
    assert {
        (arm.student_size, arm.seed, arm.weight)
        for arm in arms
        if arm.family == "logits"
    } == {
        (size, seed, weight)
        for size in (250, 500, 1000)
        for seed in (7, 17, 27, 37, 47, 57)
        for weight in (0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1)
    }
    assert {
        (arm.student_size, arm.seed, arm.weight)
        for arm in arms
        if arm.family == "hidden"
    } == {
        (size, seed, weight)
        for size in (250, 500, 1000)
        for seed in (7, 27, 47)
        for weight in (0, 0.1, 0.3, 0.5, 0.7)
    }
    assert {
        (arm.student_size, arm.seed, arm.weight)
        for arm in arms
        if arm.family == "focus"
    } == {
        (size, seed, weight)
        for size in (250, 500)
        for seed in (7, 17, 27, 37, 47, 57)
        for weight in (0, 0.4)
    }
    assert {len(arm.snapshot_epochs) for arm in arms if arm.family == "logits"} == {21}
    assert {len(arm.snapshot_epochs) for arm in arms if arm.family == "hidden"} == {16}
    assert {len(arm.snapshot_epochs) for arm in arms if arm.family == "focus"} == {81}

    shards = [
        set(fashion_campaign.work_plan("paper", (index, 7))["arm_keys"])
        for index in range(7)
    ]
    assert all(
        left.isdisjoint(right)
        for position, left in enumerate(shards)
        for right in shards[position + 1 :]
    )
    assert set().union(*shards) == {arm.key for arm in arms}
    with pytest.raises(ValueError, match="requires --figure6-shard"):
        fashion_campaign.parse_shard(None, "paper")


def test_fashion_paper_dry_run_requires_paired_shard_and_writes_nothing(
    tmp_path, capsys
):
    with pytest.raises(SystemExit):
        reproduce.main(
            [
                "--dry-run",
                "--preset",
                "paper",
                "--figure",
                "6",
                "--figure6-source",
                "generate",
            ]
        )
    capsys.readouterr()

    output = tmp_path / "not-created"
    assert (
        reproduce.main(
            [
                "--dry-run",
                "--preset",
                "paper",
                "--figure",
                "6",
                "--figure6-source",
                "generate",
                "--figure6-shard",
                "1/4",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)[0]
    work = plan["resolved_work"]["fashion"]
    assert plan["source_mode"] == "generate"
    assert plan["figure6_shard"] == {"index": 1, "count": 4}
    assert (work["total_jobs"], work["selected_jobs"]) == (39, 10)
    assert work["total_arms"] == 267
    assert not output.exists()


def test_teacher_sketch_alignment_matches_dense_value_and_gradient():
    torch.manual_seed(91)
    teacher = fashion_campaign.FashionMLP(2, 3, 2, 1).double()
    student = fashion_campaign.FashionMLP(2, 3, 2, 1).double()
    inputs = torch.randn(2, 2, dtype=torch.float64)
    sketch = fashion_campaign.teacher_sketch(
        teacher, inputs, probes=3, seed=19, space="logits", hidden_trace_probes=2,
    )
    assert not sketch["teacher_features"].requires_grad
    parameters = dict(student.named_parameters())
    actual = fashion_campaign.sketch_alignment(student, inputs, sketch)
    actual_gradients = torch.autograd.grad(
        actual, tuple(parameters.values()), allow_unused=True, retain_graph=True,
    )

    def output(values):
        return functional_call(student, values, (inputs,))

    dense_tree = jacrev(output)(parameters)
    output_size = output(parameters).numel()
    dense_jacobian = torch.cat(
        [value.reshape(output_size, -1) for value in dense_tree.values()], dim=1,
    )
    dense_gram = dense_jacobian @ dense_jacobian.mT
    probes = torch.cat((sketch["basis"], sketch["residual"]))
    features = (dense_gram @ probes.reshape(2, -1).T).T.reshape_as(probes)
    weights = features.new_ones((2, 1, 1))
    weights[1:] = float(sketch["residual_scale"])
    left = (features * weights).reshape(-1)
    right = sketch["teacher_features"].reshape(-1)
    expected = (left @ right) / (left.norm() * right.norm()).clamp_min(1e-12)
    expected_gradients = torch.autograd.grad(
        expected, tuple(parameters.values()), allow_unused=True
    )

    torch.testing.assert_close(actual, expected)
    nonzero = 0
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        if expected_gradient is None:
            assert actual_gradient is None
            continue
        assert actual_gradient is not None
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient, expected_gradient)
        nonzero += int(torch.count_nonzero(actual_gradient) > 0)
    assert nonzero >= 3


def test_hidden_alignment_matches_dense_fixed_trace_value_and_gradient():
    torch.manual_seed(92)
    teacher = fashion_campaign.FashionMLP(3, 4, 2, 2).double()
    student = fashion_campaign.FashionMLP(3, 3, 2, 2).double()
    inputs = torch.randn(2, 3, dtype=torch.float64)
    sketch = fashion_campaign.teacher_sketch(
        teacher, inputs, probes=3, seed=23, space="hidden", hidden_trace_probes=2,
    )
    parameters = dict(student.named_parameters())
    actual = fashion_campaign.sketch_alignment(student, inputs, sketch)
    actual_gradients = torch.autograd.grad(
        actual, tuple(parameters.values()), allow_unused=True, retain_graph=True
    )

    def hidden_output(values):
        return functional_call(student, values, (inputs,), {"return_hidden": True})

    output = hidden_output(parameters)
    batch, depth, width = output.shape
    dense_tree = jacrev(hidden_output)(parameters)
    dense_jacobian = torch.cat(
        [value.reshape(output.numel(), -1) for value in dense_tree.values()], dim=1,
    )
    dense_gram = dense_jacobian @ dense_jacobian.mT
    reduced = batch * depth
    generator = torch.Generator().manual_seed(int(sketch["hidden_trace_seed"]))
    trace_probes = (
        torch.randint(
            0,
            2,
            (int(sketch["hidden_trace_probes"]), 1, 1, width),
            generator=generator,
            dtype=torch.float32,
        )
        * 2
        - 1
    ).to(torch.float64)
    columns = []
    for basis in torch.eye(reduced, dtype=torch.float64):
        query = basis.reshape(batch, depth, 1)
        total = query.new_zeros(batch, depth, 1)
        for trace_probe in trace_probes:
            full_query = (query * trace_probe).reshape(-1)
            action = (dense_gram @ full_query).reshape(batch, depth, width)
            total = total + (action * trace_probe).sum(-1, keepdim=True)
        columns.append((total / (len(trace_probes) * width)).reshape(-1))
    reduced_gram = torch.stack(columns, dim=1)
    probes = torch.cat((sketch["basis"], sketch["residual"]))
    features = (reduced_gram @ probes.reshape(2, -1).T).T.reshape_as(probes)
    weights = features.new_ones((2, 1, 1, 1))
    weights[1:] = float(sketch["residual_scale"])
    left = (features * weights).reshape(-1)
    right = sketch["teacher_features"].reshape(-1)
    expected = (left @ right) / (left.norm() * right.norm()).clamp_min(1e-12)
    expected_gradients = torch.autograd.grad(
        expected, tuple(parameters.values()), allow_unused=True
    )

    torch.testing.assert_close(actual, expected)
    nonzero = 0
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        if expected_gradient is None:
            assert actual_gradient is None
            continue
        assert actual_gradient is not None
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(actual_gradient, expected_gradient)
        nonzero += int(torch.count_nonzero(actual_gradient) > 0)
    assert nonzero >= 3


def test_fashion_paper_aggregation_has_exact_renderer_dimensions():
    rows = []
    for arm in fashion_campaign.campaign_arms("paper"):
        for epoch in arm.snapshot_epochs:
            rows.append(
                {
                    "family": arm.family,
                    "student_size": arm.student_size,
                    "seed": arm.seed,
                    "lambda": arm.weight,
                    "epoch": epoch,
                    "train_ce": 0.2,
                    "train_accuracy": 1.0,
                    "test_ce": 0.4 - 0.01 * arm.weight,
                    "test_accuracy": 0.7 + 0.01 * arm.weight,
                    "generalization_gap": 0.3 - 0.01 * arm.weight,
                    "ce_generalization_gap": 0.2 - 0.01 * arm.weight,
                    "ntk_alignment": 0.8 + 0.01 * arm.weight,
                }
            )
    summaries = fashion_campaign._arm_summaries(rows)
    logits = fashion_campaign._summary_rows(summaries, "logits")
    hidden = fashion_campaign._summary_rows(summaries, "hidden")
    focus = fashion_campaign._focus_rows(rows)
    assert (len(logits), len(hidden), len(focus)) == (33, 15, 324)
    assert set(logits[0]) == set(fashion_campaign.FASHION_SUMMARY_FIELDS)
    assert set(hidden[0]) == set(fashion_campaign.FASHION_SUMMARY_FIELDS)
    assert set(focus[0]) == set(fashion_campaign.FASHION_FOCUS_FIELDS)


def test_fashion_smoke_shards_resume_and_finalize_renderer_schemas(
    tmp_path, monkeypatch
):
    campaign_root = tmp_path / "campaign"
    for index in range(2):
        fashion_campaign.run_shard(
            campaign_root / "shard_{:03d}_of_002".format(index),
            preset="smoke",
            shard=(index, 2),
        )

    first_shard = campaign_root / "shard_000_of_002" / "raw_rows.csv"
    before = first_shard.read_bytes()

    def unexpected_sketch(*args, **kwargs):
        raise AssertionError("a complete paired job must not rebuild teacher sketches")

    monkeypatch.setattr(fashion_campaign, "teacher_sketch", unexpected_sketch)
    fashion_campaign.run_shard(
        campaign_root / "shard_000_of_002", preset="smoke", shard=(0, 2),
    )
    assert first_shard.read_bytes() == before

    output = tmp_path / "aggregates"
    result = fashion_campaign.finalize_shards(campaign_root, output, preset="smoke")
    assert result["aggregate_rows"] == {"logits": 2, "hidden": 2, "focus": 4}
    expectations = (
        (
            output / "runs/long_sweep/long_summary.csv",
            fashion_campaign.FASHION_SUMMARY_FIELDS,
            2,
        ),
        (
            output / "runs/hidden_sweep/hidden_summary.csv",
            fashion_campaign.FASHION_SUMMARY_FIELDS,
            2,
        ),
        (
            output / "runs/lambda04_2000/lambda04_trajectory_summary.csv",
            fashion_campaign.FASHION_FOCUS_FIELDS,
            4,
        ),
    )
    for path, fields, count in expectations:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        assert tuple(reader.fieldnames) == fields
        assert len(rows) == count


def test_fashion_finalization_rejects_incomplete_shards_before_writing(tmp_path):
    campaign_root = tmp_path / "campaign"
    fashion_campaign.run_shard(
        campaign_root / "shard_000_of_002", preset="smoke", shard=(0, 2),
    )
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="missing or duplicates shard indices"):
        fashion_campaign.finalize_shards(campaign_root, output, preset="smoke")
    assert not output.exists()
