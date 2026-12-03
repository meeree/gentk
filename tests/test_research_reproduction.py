import torch
from torch import nn
import numpy as np
import pytest

from research._shared import (
    MemoryTaskConfig,
    mixed_memory_tasks,
    recurrent_constraint,
    seed_all,
)


def test_shared_multitask_generator_and_gru_constraint():
    inputs, targets, labels = mixed_memory_tasks(
        8,
        MemoryTaskConfig(2, 2, 2, context_steps=2),
        noise=False,
        generator=seed_all(41),
    )
    assert inputs.shape == (8, 8, 7)
    assert targets.shape == (8, 8, 3)
    torch.testing.assert_close(torch.bincount(labels), torch.full((4,), 2))

    constraint = recurrent_constraint(nn.GRUCell(7, 3), inputs)
    hidden = constraint.example_tuple_inp[0]
    torch.testing.assert_close(
        constraint(constraint.example_tuple_inp), torch.zeros_like(hidden)
    )
    drive = torch.randn_like(hidden)
    response = constraint.green(
        max_iter=inputs.shape[1] + 1,
        tol=0.0,
        relative=False,
        early_stop=False,
    )(drive)
    torch.testing.assert_close(
        constraint.state_jac()(response), drive, rtol=2e-5, atol=2e-6
    )


def test_multitask_noise_covers_context_and_task_sensory_channels():
    config = MemoryTaskConfig(
        2, 2, 2, context_steps=2, noise_std=0.5
    )
    clean, _, _ = mixed_memory_tasks(8, config, noise=False)
    noisy, _, _ = mixed_memory_tasks(
        8, config, noise=True, generator=torch.Generator().manual_seed(7)
    )
    difference = noisy - clean
    assert torch.count_nonzero(difference[:, : config.context_steps, :3]) > 0
    assert torch.count_nonzero(difference[:, config.context_steps :, :3]) > 0
    assert torch.count_nonzero(difference[:, :, 3:]) > 0


def test_kpflow_task_pair_order_and_row_conditioned_objective():
    from research.papers.kpflow_operator import reproduce

    # Published/archive order is [MP, MA, DP, DA].
    matrix = np.zeros((4, 4))
    matrix[0, 2], matrix[2, 0], matrix[1, 3], matrix[3, 1] = 2, 4, 6, 8
    matrix[0, 1], matrix[1, 0], matrix[2, 3], matrix[3, 2] = 1, 3, 5, 7
    same_response_sign, same_timing = reproduce._pair_scores(matrix)
    assert same_response_sign == 5.0
    assert same_timing == 4.0

    updates = [
        [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])],
        [torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])],
    ]
    alignment = reproduce._row_conditioned_alignment(updates)
    np.testing.assert_allclose(alignment, [[1.0, 0.0], [1.0, 1.0]])
    assert not np.array_equal(alignment, alignment.T)


def test_kpflow_legacy_variance_dimension_and_lineages():
    from gentk import BasicRNN
    from research.papers.kpflow_operator import reproduce

    # Squared spectral variance is [0.9, 0.1], so the interpolated 95% crossing
    # lies halfway between the first and second mode.
    assert reproduce._operator_dimension(torch.tensor([3.0, 1.0])) == pytest.approx(1.5)

    paper_model = reproduce._make_model(
        "rnn", 3, 4, 3, "tanh", 0.0, "paper-equation", "cpu"
    )
    assert isinstance(paper_model.rnn, BasicRNN)
    torch.testing.assert_close(
        paper_model.rnn.weight_hh_l0,
        torch.zeros_like(paper_model.rnn.weight_hh_l0),
    )

    archived_gru = reproduce._make_model(
        "gru", 3, 4, 3, "tanh", 0.0, "archived-pytorch", "cpu"
    )
    torch.testing.assert_close(
        archived_gru.rnn.weight_hh_l0,
        torch.zeros_like(archived_gru.rnn.weight_hh_l0),
    )
    with pytest.raises(ValueError, match="no GRU definition"):
        reproduce._make_model(
            "gru", 3, 4, 3, "tanh", 1.0, "paper-equation", "cpu"
        )


def test_kpflow_historical_consensus_lyapunov_scaling():
    from gentk import MatrixWrapper
    from research.papers.kpflow_operator import reproduce

    maps = torch.stack((torch.eye(2), torch.eye(2)))
    singular = reproduce._consensus_fundamental_singular_values(maps)
    torch.testing.assert_close(singular, torch.full((2,), 2 ** -0.5))

    operator = MatrixWrapper(torch.eye(24)).reshape((2, 3, 4), (2, 3, 4))
    _, time_modes = reproduce._consensus_spectrum(operator, (0, 2))
    _, trial_time_modes = reproduce._consensus_spectrum(operator, (2,))
    assert time_modes.shape[1:] == (1, 3, 1)
    assert trial_time_modes.shape[1:] == (2, 3, 1)

    # Exercise the matrix-free paper-size branch and its scipy-to-torch
    # contiguous-array boundary.
    large = MatrixWrapper(torch.diag(torch.linspace(1.0, 2.0, 513)))
    values, modes = reproduce._consensus_spectrum(large, (), ncomps=2)
    assert values.shape == (2,)
    assert modes.shape == (2, 513)


def test_kpflow_registry_dry_run_does_not_write(tmp_path, capsys):
    from research.papers.kpflow_operator import reproduce

    output = tmp_path / "kpflow"
    assert reproduce.main(
        ["--preset", "smoke", "--figure", "3", "--dry-run", "--output-dir", str(output)]
    ) == 0
    assert not output.exists()
    assert "2507.06381v1" in capsys.readouterr().out


def test_kpflow_cli_requires_explicit_selection_and_output(tmp_path):
    from research.papers.kpflow_operator import reproduce

    with pytest.raises(SystemExit, match="select at least one"):
        reproduce.main(["--dry-run"])
    with pytest.raises(SystemExit, match="--output-dir is required"):
        reproduce.main(["--figure", "3"])
    with pytest.raises(SystemExit, match="defined only for rate-RNN"):
        reproduce.main(
            ["--dry-run", "--figure", "11", "--lineage", "paper-equation"]
        )

    paper_output = tmp_path / "paper"
    with pytest.raises(SystemExit, match="--confirm-paper-scale"):
        reproduce.main(
            [
                "--preset", "paper", "--figure", "3",
                "--output-dir", str(paper_output),
            ]
        )
    assert not paper_output.exists()

    with pytest.raises(SystemExit, match="unsharded paper execution"):
        reproduce.main(
            [
                "--preset", "paper", "--figure", "11",
                "--confirm-paper-scale", "--output-dir", str(paper_output),
            ]
        )
    assert not paper_output.exists()


def test_tmlr_registry_dry_run_does_not_write(tmp_path, capsys):
    from research.papers.tmlr_gentk import reproduce

    output = tmp_path / "tmlr"
    assert reproduce.main(
        ["--preset", "smoke", "--figure", "3,7", "--dry-run", "--output-dir", str(output)]
    ) == 0
    assert not output.exists()
    assert "MemoryPro" in capsys.readouterr().out


def test_bifurcation_registry_dry_run_does_not_write(tmp_path, capsys):
    from research.bifurcation_gentk.center_manifold_2605_12763 import reproduce

    output = tmp_path / "bifurcation"
    assert reproduce.main(
        ["--preset", "smoke", "--figure", "2", "--dry-run", "--output-dir", str(output)]
    ) == 0
    assert not output.exists()
    assert "2605.12763v2" in capsys.readouterr().out
