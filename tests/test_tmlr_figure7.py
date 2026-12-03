"""Bounded coverage for the completed TMLR Figure 7 numerical panels."""

from dataclasses import asdict
from pathlib import Path

import numpy as np


def _synthetic_measurement(config):
    scale = float(config.input_size + config.fourier_frequencies + config.batch)
    return {
        **asdict(config),
        "temporal_effective_rank": scale,
        "spatial_effective_rank": scale + 1.0,
        "full_effective_rank": scale + 2.0,
        "embedded_input_effective_rank": max(1.0, scale / 2.0),
        "weight_site_size": 12,
    }


def test_figure7_registry_and_paper_grids_are_complete():
    from research.papers.tmlr_gentk import attention, reproduce

    figure = reproduce.BY_NUMBER[7]
    assert figure.paper_status == "runnable"
    assert figure.blocker == ""

    configs = list(attention._configs(7, "paper"))
    standard = [config for config in configs if config.fourier_frequencies == 0]
    fourier = [config for config in configs if config.fourier_frequencies > 0]
    assert len(standard) == 3 * 50
    assert len(fourier) == 3 * 100
    assert {config.batch for config in configs} == {5, 10, 15}
    assert {config.input_size for config in attention._mode_configs("paper")} == {
        1,
        5,
        100,
    }
    assert all(
        config.batch == 10 and config.time == 50
        for config in attention._mode_configs("paper")
    )


def test_mode_sign_canonicalization_is_deterministic():
    from research.papers.tmlr_gentk.attention import _canonicalize_mode_sign

    values = np.array([[0.2, -3.0], [1.0, 0.5]])
    canonical = _canonicalize_mode_sign(values)
    np.testing.assert_allclose(canonical, -values)
    assert canonical.reshape(-1)[np.argmax(np.abs(canonical))] > 0


def test_figure7_finalizer_computes_modes_after_complete_shards(tmp_path):
    from research.papers.tmlr_gentk import attention
    from research.papers.tmlr_gentk.plotting import write_rows_csv

    rows = [_synthetic_measurement(config) for config in attention._configs(7, "smoke")]
    shard_paths = (tmp_path / "shard0.csv", tmp_path / "shard1.csv")
    write_rows_csv(shard_paths[0], rows[0::2])
    write_rows_csv(shard_paths[1], rows[1::2])

    output = tmp_path / "final"
    result = attention.finalize(output, "smoke", (7,), "archive", {7: shard_paths},)
    figure = result["figures"]["7"]
    assert figure["mode_rows"] == 3 * 4 * 2 * 6
    assert Path(figure["mode_csv"]).is_file()
    assert set(figure["figure"]) == {"B", "C", "D"}
    assert all(Path(path).is_file() for path in figure["figure"].values())
