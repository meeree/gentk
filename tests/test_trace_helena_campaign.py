"""Bounded checks for the raw Figure-5 sequential-MNIST campaign."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json

import pytest
import torch

from research.papers.trace_estimation_iclr import reproduce
from research.papers.trace_estimation_iclr.paper_experiments import helena_campaign
from research.papers.trace_estimation_iclr.paper_experiments.estimators import (
    historical_helena_budget_hutchpp,
    historical_helena_budget_one_sided,
)


def _metric_result(value=1.0):
    return {
        name: value
        for metric in (
            "ntk_trace",
            "ntk_fro_norm",
            "ntk_cross_trace",
            "ntk_alignment",
            "ntk_effective_rank",
        )
        for name in (metric, metric + "_std")
    }


def test_helena_paper_lineage_is_exact_and_hidden_state_explicit():
    config = helena_campaign.preset_config("paper")
    assert config.hidden == 300
    assert config.ranks == helena_campaign.PAPER_RANKS
    assert config.seeds == (8021, 8022, 8023)
    assert config.total_steps == 10000
    assert len(config.evaluation_steps) == 101
    assert config.evaluation_steps[-5:] == (3500, 4000, 5000, 7000, 10000)
    assert (config.probe_examples, config.probes, config.repeats) == (20, 24, 3)
    assert config.probe_batch_size == 2
    assert config.probe_seed == 91021


def test_rank_initialization_and_canonical_recurrent_jacobian():
    config = helena_campaign.preset_config("smoke")
    low = helena_campaign.build_ranked_model(config, 2, 17, torch.device("cpu"))
    full = helena_campaign.build_ranked_model(
        config, config.hidden, 17, torch.device("cpu")
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(low.W_rec), torch.linalg.vector_norm(full.W_rec),
    )
    assert int(torch.linalg.matrix_rank(low.W_rec)) == 2

    inputs = helena_campaign._smoke_data(config).validation_inputs[:10]
    jacobian = helena_campaign._recurrent_jacobian(low, inputs)
    assert jacobian.shape_in.numel() == config.hidden ** 2
    assert jacobian.shape_out.as_tuple() == (10, config.hidden)
    estimate = historical_helena_budget_one_sided(jacobian, 6, seed=91021)
    assert torch.isfinite(estimate) and estimate > 0


def test_helena_historical_estimators_have_exact_action_budgets(counting_matrix):
    operator = counting_matrix(torch.eye(8))
    estimate = historical_helena_budget_hutchpp(operator, 12, seed=27)
    assert operator.actions == 12  # q=2, residual=8: 2q+r
    assert torch.isfinite(estimate) and estimate > 0

    operator.actions = 0
    estimate = historical_helena_budget_one_sided(operator, 12, seed=28)
    assert operator.actions == 12  # q=2, residual=10
    assert torch.isfinite(estimate) and estimate > 0


def test_helena_shards_are_deterministic_disjoint_and_complete():
    selected = []
    for index in range(4):
        plan = helena_campaign.work_plan("paper", (index, 4))
        shard = {(job["rank"], job["seed"]) for job in plan["jobs"]}
        assert all(shard.isdisjoint(previous) for previous in selected)
        selected.append(shard)
    assert set().union(*selected) == {
        (rank, seed)
        for seed in helena_campaign.PAPER_SEEDS
        for rank in helena_campaign.PAPER_RANKS
    }
    with pytest.raises(ValueError, match="requires --figure5-shard"):
        helena_campaign.parse_shard(None, "paper")
    with pytest.raises(ValueError, match="selects no"):
        helena_campaign.work_plan("paper", (60, 61))


def test_helena_paper_dry_run_needs_shard_and_writes_nothing(tmp_path, capsys):
    with pytest.raises(SystemExit):
        reproduce.main(
            [
                "--dry-run",
                "--preset",
                "paper",
                "--figure",
                "5",
                "--figure5-source",
                "generate",
            ]
        )

    output = tmp_path / "not-created"
    assert (
        reproduce.main(
            [
                "--dry-run",
                "--preset",
                "paper",
                "--figure",
                "5",
                "--figure5-source",
                "generate",
                "--figure5-shard",
                "1/4",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    plan = payload[0]
    assert plan["source_mode"] == "generate"
    assert plan["resolved_work"]["helena"]["selected_jobs"] == 15
    assert plan["figure5_shard"] == {"index": 1, "count": 4}
    assert not output.exists()

    with pytest.raises(SystemExit):
        reproduce.main(
            [
                "--preset",
                "paper",
                "--figure",
                "5",
                "--figure5-source",
                "generate",
                "--figure5-shard",
                "1/4",
                "--output-dir",
                str(output),
            ]
        )
    assert not output.exists()


def test_helena_analysis_boundary_is_resumable(tmp_path, monkeypatch):
    config = helena_campaign.preset_config("smoke")
    data = helena_campaign._smoke_data(config)
    monkeypatch.setattr(
        helena_campaign, "_estimate_reference", lambda *_: ((1.0,), (1.0,))
    )
    calls = {"count": 0}

    def interrupted(*_):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("interrupt during analysis")
        return _metric_result()

    monkeypatch.setattr(helena_campaign, "_estimate_current", interrupted)
    job = tmp_path / "job"
    with pytest.raises(RuntimeError, match="interrupt during analysis"):
        helena_campaign._run_job(
            job,
            "smoke",
            config,
            data,
            None,
            "synthetic-test-sha256",
            config.ranks[0],
            config.seeds[0],
            torch.device("cpu"),
        )
    saved = torch.load(job / "training_state.pt", weights_only=True)
    assert saved["step"] == 0
    assert not (job / "metrics.csv").exists()

    result = helena_campaign._run_job(
        job,
        "smoke",
        config,
        data,
        None,
        "synthetic-test-sha256",
        config.ranks[0],
        config.seeds[0],
        torch.device("cpu"),
    )
    assert result["status"] == "complete"
    with (job / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["checkpoint_step"]) for row in rows] == [0, 2, 4]
    assert {row["output_scope"] for row in rows} == {"final_hidden"}
    assert {row["parameter_scope"] for row in rows} == {"W_rec"}


def test_helena_aggregation_produces_renderer_schemas():
    config = helena_campaign.preset_config("paper")
    rows = []
    for rank in config.ranks:
        for seed in config.seeds:
            for position, step in enumerate(config.evaluation_steps):
                accuracy = 0.1 + 0.9 * position / (len(config.evaluation_steps) - 1)
                rows.append(
                    {
                        "rank": rank,
                        "seed": seed,
                        "checkpoint_step": step,
                        "test_accuracy": accuracy,
                        "ntk_alignment": rank / config.hidden,
                        "relative_recurrent_change": position / 100,
                        "hidden_alignment": 1 - position / 200,
                        "ntk_effective_rank": rank + position / 10,
                    }
                )
    matched, trajectories = helena_campaign._aggregate_rows(rows, config)
    assert len(matched) == 20
    assert len(trajectories) == 240
    assert set(matched[0]) == set(helena_campaign.HELENA_MATCHED_FIELDS)
    assert set(trajectories[0]) == set(helena_campaign.HELENA_TRAJECTORY_FIELDS)


def test_helena_finalization_rejects_incomplete_campaign_before_writing(tmp_path):
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="campaign grid mismatch"):
        helena_campaign.finalize_campaign(tmp_path / "empty", output)
    assert not output.exists()


def test_helena_complete_campaign_finalizes_exact_renderer_schemas(
    tmp_path, monkeypatch
):
    config = helena_campaign.preset_config("paper")
    campaign = tmp_path / "campaign"
    dataset_sha256 = "a" * 64
    backend = {
        "type": "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    for rank in config.ranks:
        for seed in config.seeds:
            job = campaign / "jobs" / "rank_{}_seed_{}".format(rank, seed)
            job.mkdir(parents=True)
            rows = []
            for step in config.evaluation_steps:
                row = {field: 1 for field in helena_campaign.METRIC_FIELDS}
                row.update(
                    {
                        "rank": rank,
                        "seed": seed,
                        "checkpoint_step": step,
                        "epoch": step * config.batch_size / config.train_examples,
                        "test_accuracy": 1.0,
                        "probe_examples": config.probe_examples,
                        "probes": config.probes,
                        "repeats": config.repeats,
                        "probe_seed": config.probe_seed,
                        "trace_side": "forward",
                        "parameter_scope": "W_rec",
                        "output_scope": "final_hidden",
                    }
                )
                rows.append(row)
            helena_campaign._write_rows(
                job / "metrics.csv", helena_campaign.METRIC_FIELDS, rows
            )
            digest = helena_campaign._config_digest(
                config, rank, seed, dataset_sha256, backend
            )
            manifest = {
                "rank": rank,
                "seed": seed,
                "preset": "paper",
                "status": "complete",
                "config": asdict(config),
                "config_sha256": digest,
                "dataset_root": "/relocatable/mnist",
                "dataset_sha256": dataset_sha256,
                "device": "cpu",
                "backend": backend,
                "state": "final_hidden",
                "parameter_scope": "W_rec",
                "trace_side": "forward",
                "completed_step": config.total_steps,
            }
            (job / "job_manifest.json").write_text(json.dumps(manifest))

    def fake_render(output_dir, aggregate_root):
        return {"figure": 5, "source_root": str(aggregate_root)}

    monkeypatch.setattr(helena_campaign, "render_helena", fake_render)
    output = tmp_path / "final"
    result = helena_campaign.finalize_campaign(campaign, output)
    assert result["jobs"] == 60
    assert result["metric_rows"] == 6060
    assert result["matched_rows"] == 20
    assert result["trajectory_rows"] == 240
    with (output / "aggregates/first_95pct_summary.csv").open(newline="") as handle:
        assert tuple(csv.DictReader(handle).fieldnames) == tuple(
            helena_campaign.HELENA_MATCHED_FIELDS
        )
    with (output / "aggregates/accuracy_first_crossings_summary.csv").open(
        newline=""
    ) as handle:
        assert tuple(csv.DictReader(handle).fieldnames) == tuple(
            helena_campaign.HELENA_TRAJECTORY_FIELDS
        )
