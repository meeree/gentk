"""Schema and identity gates for trace-paper aggregate renderers."""

from __future__ import annotations

import csv
from itertools import product

import pytest

from research.papers.trace_estimation_iclr.paper_experiments import campaigns


def _write_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for values in rows:
            row = {field: "0" for field in fields}
            row.update({key: str(value) for key, value in values.items()})
            writer.writerow(row)


def _write_helena(root, *, omit_last_trajectory=False):
    ranks = campaigns.PLANS["5"].configuration["ranks"]
    progress = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.96)
    _write_rows(
        root / "first_95pct_summary.csv",
        campaigns.HELENA_MATCHED_FIELDS,
        ({"rank": rank} for rank in ranks),
    )
    grid = list(product(ranks, progress))
    if omit_last_trajectory:
        grid.pop()
    _write_rows(
        root / "accuracy_first_crossings_summary.csv",
        campaigns.HELENA_TRAJECTORY_FIELDS,
        ({"rank": rank, "progress_level": level} for rank, level in grid),
    )


def _write_fashion(root):
    sizes = (250, 500, 1000)
    _write_rows(
        root / "runs/long_sweep/long_summary.csv",
        campaigns.FASHION_SUMMARY_FIELDS,
        (
            {"student_size": size, "lambda": weight}
            for size, weight in product(
                sizes, (0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1),
            )
        ),
    )
    _write_rows(
        root / "runs/hidden_sweep/hidden_summary.csv",
        campaigns.FASHION_SUMMARY_FIELDS,
        (
            {"student_size": size, "lambda": weight}
            for size, weight in product(sizes, (0, 0.1, 0.3, 0.5, 0.7))
        ),
    )
    epochs = (1,) + tuple(range(25, 2001, 25))
    _write_rows(
        root / "runs/lambda04_2000/lambda04_trajectory_summary.csv",
        campaigns.FASHION_FOCUS_FIELDS,
        (
            {"student_size": size, "lambda": weight, "epoch": epoch}
            for size, weight, epoch in product((250, 500), (0, 0.4), epochs)
        ),
    )


def test_aggregate_preflight_validates_complete_grids_and_reports_hashes(
    tmp_path, monkeypatch
):
    helena = tmp_path / "helena"
    fashion = tmp_path / "fashion"
    _write_helena(helena)
    _write_fashion(fashion)
    monkeypatch.setenv("GENTK_TRACE_HELENA_DATA", str(helena))
    monkeypatch.setenv("GENTK_TRACE_FASHION_ROOT", str(fashion))

    result = campaigns.preflight_aggregate_figures(("5", "6"))

    assert result["5"]["matched_rows"] == 20
    assert result["5"]["trajectory_rows"] == 240
    assert result["6"]["long_rows"] == 33
    assert result["6"]["hidden_rows"] == 15
    assert result["6"]["focus_rows"] == 324
    for figure in result.values():
        for record in figure["inputs"].values():
            assert len(record["sha256"]) == 64
            assert len(record["frozen_sha256"]) == 64
            assert record["matches_frozen_v2"] is False


def test_aggregate_preflight_rejects_schema_and_grid_drift(tmp_path, monkeypatch):
    helena = tmp_path / "helena"
    _write_helena(helena, omit_last_trajectory=True)
    monkeypatch.setenv("GENTK_TRACE_HELENA_DATA", str(helena))
    with pytest.raises(campaigns.ExternalRequirementError, match="grid mismatch"):
        campaigns.preflight_aggregate_figures(("5",))

    bad = tmp_path / "bad-schema"
    ranks = campaigns.PLANS["5"].configuration["ranks"]
    _write_rows(
        bad / "first_95pct_summary.csv",
        campaigns.HELENA_MATCHED_FIELDS[:-1],
        ({"rank": rank} for rank in ranks),
    )
    monkeypatch.setenv("GENTK_TRACE_HELENA_DATA", str(bad))
    with pytest.raises(campaigns.ExternalRequirementError, match="schema mismatch"):
        campaigns.preflight_aggregate_figures(("5",))


def test_frozen_hash_verification_is_explicit_opt_in(tmp_path, monkeypatch):
    helena = tmp_path / "helena"
    _write_helena(helena)
    monkeypatch.setenv("GENTK_TRACE_HELENA_DATA", str(helena))
    monkeypatch.setenv(campaigns.VERIFY_AGGREGATE_HASHES_ENV, "1")
    with pytest.raises(campaigns.ExternalRequirementError, match="identity mismatch"):
        campaigns.preflight_aggregate_figures(("5",))


def test_frozen_aggregate_manifest_has_audited_total_size():
    assert sum(item["bytes"] for item in campaigns.FROZEN_AGGREGATES.values()) == 194510
