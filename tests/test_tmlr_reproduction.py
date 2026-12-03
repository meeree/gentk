import json

import pytest
import torch


def test_tmlr_registry_uses_v2_title_and_honest_coverage(tmp_path, capsys):
    from research.papers.tmlr_gentk import reproduce

    output = tmp_path / "never-created"
    assert (
        reproduce.main(
            [
                "--preset",
                "paper",
                "--figure",
                "3,5,6,10,14",
                "--dry-run",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert not output.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["paper"].startswith("The Global Empirical NTK:")
    statuses = {item["number"]: item["status"] for item in payload["figures"]}
    assert statuses == {
        3: "blocked",
        5: "blocked",
        6: "runnable",
        10: "blocked",
        14: "blocked",
    }


def test_tmlr_paper_execution_requires_confirmation_and_shard(tmp_path):
    from research.papers.tmlr_gentk import reproduce

    arguments = [
        "--preset",
        "paper",
        "--figure",
        "6",
        "--output-dir",
        str(tmp_path / "paper"),
    ]
    with pytest.raises(SystemExit):
        reproduce.main(arguments)
    with pytest.raises(SystemExit):
        reproduce.main(arguments + ["--confirm-paper-scale"])
    with pytest.raises(SystemExit):
        reproduce.main(arguments + ["--confirm-paper-scale", "--paper-shard", "0/1"])
    assert not (tmp_path / "paper").exists()


def test_tmlr_blocked_selection_never_starts_runnable_work(tmp_path):
    from research.papers.tmlr_gentk import reproduce

    output = tmp_path / "blocked"
    assert reproduce.run((5, 6), "paper", output, shard=(0, 2)) == 2
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "blocked"
    assert manifest["family_results"] == {}
    assert not (output / "student_teacher").exists()


def test_attention_shards_finalize_only_as_a_complete_grid(tmp_path):
    from dataclasses import asdict

    from research.papers.tmlr_gentk import attention
    from research.papers.tmlr_gentk.plotting import write_rows_csv

    rows = []
    for index, config in enumerate(attention._configs(12, "smoke")):
        rows.append(
            {
                **asdict(config),
                "temporal_effective_rank": 1.0 + index,
                "spatial_effective_rank": 2.0 + index,
                "full_effective_rank": 3.0 + index,
                "embedded_input_effective_rank": 1.0,
                "weight_site_size": 4,
            }
        )
    shard_paths = (tmp_path / "shard0.csv", tmp_path / "shard1.csv")
    write_rows_csv(shard_paths[0], rows[0::2])
    write_rows_csv(shard_paths[1], rows[1::2])
    result = attention.finalize(
        tmp_path / "final", "smoke", (12,), "manuscript", {12: shard_paths},
    )
    assert result["figures"]["12"]["rows"] == 4
    assert (tmp_path / "final" / "figure_12_attention.pdf").is_file()
    with pytest.raises(ValueError, match="expected 4 complete-grid rows"):
        attention.finalize(
            tmp_path / "incomplete",
            "smoke",
            (12,),
            "manuscript",
            {12: shard_paths[:1]},
        )


def test_tmlr_campaign_finalizer_rejects_missing_worker(tmp_path):
    from research.papers.tmlr_gentk import reproduce

    worker = tmp_path / "campaign" / "shard-000"
    csv_path = worker / "student_teacher" / "shard_000_of_002" / "figure_6_rnn.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("hidden_size,value\n32,1\n")
    manifest = {
        "preset": "paper",
        "lineage": "manuscript",
        "shard": {"index": 0, "count": 2},
        "figures": [{"number": 6, "status": "runnable"}],
        "family_results": {
            "student_teacher": {"figures": {"6": {"csv": str(csv_path)}}}
        },
        "status": "complete",
    }
    (worker / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing shard indices"):
        reproduce.finalize_campaign(
            (6,), "paper", tmp_path / "final", "manuscript", tmp_path / "campaign",
        )
    assert not (tmp_path / "final").exists()


def test_figure9_equation_inserts_exact_coordinate_fixed_points():
    from research.papers.tmlr_gentk.fixed_points import (
        _coordinate_fixed_points,
        insert_fixed_points,
    )

    torch.manual_seed(4)
    base = torch.randn(7, 7)
    fixed = _coordinate_fixed_points(7, 2, 1.25)
    weight = insert_fixed_points(base, fixed)
    torch.testing.assert_close(
        torch.tanh(fixed) @ weight.T, fixed, rtol=1e-6, atol=1e-6,
    )


def test_tmlr_tiny_current_api_measurements_are_finite():
    from research.papers.tmlr_gentk.attention import (
        AttentionConfig,
        measure as attention,
    )
    from research.papers.tmlr_gentk.student_teacher import RNNConfig, measure as rnn

    attention_result = attention(
        AttentionConfig(
            input_size=2,
            width=4,
            mlp_hidden=4,
            time=2,
            batch=1,
            probes=2,
            reduction_probes=2,
        )
    )
    rnn_result = rnn(
        RNNConfig(
            sequence_length=2,
            input_size=2,
            input_rank=1,
            hidden_size=3,
            batch_size=1,
            probes=2,
            reduction_probes=2,
        )
    )
    values = list(attention_result.values()) + list(rnn_result.values())
    assert all(torch.isfinite(torch.as_tensor(value)) for value in values)
