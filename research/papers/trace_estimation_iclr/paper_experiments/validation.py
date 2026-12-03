"""MLP/GRU trace validation on canonical :mod:`gentk` operators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Tuple

import torch
from torch import nn

from gentk import MatrixWrapper
from gentk.trace_estimation import trace_hupp_op

from .estimators import (
    algorithm2_equal_split_one_sided,
    exact_trace,
    historical_panel_m6_hutchpp,
    historical_panel_m6_one_sided,
)
from .model_operator import parameter_jacobian
from .runtime import index_range, timed


@dataclass(frozen=True)
class ValidationConfig:
    model: str
    batch: int
    steps_or_layers: int
    width: int
    input_width: int
    repeats: int
    small_budgets: Tuple[int, ...]
    large_budgets: Tuple[int, ...]
    exact_chunk_size: int
    seed: int = 0


def _log_budgets(start: float, stop: float, count: int, scale: int) -> Tuple[int, ...]:
    values = []
    for index in range(count):
        fraction = index / (count - 1)
        value = 10 ** (
            math.log10(start)
            + fraction * (math.log10(stop) - math.log10(start))
        )
        values.append(int(value * scale))
    return tuple(values)


SMOKE_CONFIGS = {
    "mlp": ValidationConfig(
        model="mlp",
        batch=4,
        steps_or_layers=2,
        width=4,
        input_width=3,
        repeats=1,
        small_budgets=(6,),
        large_budgets=(6,),
        exact_chunk_size=16,
    ),
    "gru": ValidationConfig(
        model="gru",
        batch=3,
        steps_or_layers=2,
        width=3,
        input_width=2,
        repeats=1,
        small_budgets=(6,),
        large_budgets=(6,),
        exact_chunk_size=18,
    ),
}


PAPER_CONFIGS = {
    "mlp": ValidationConfig(
        model="mlp",
        batch=50,
        steps_or_layers=15,
        width=64,
        input_width=100,
        repeats=50,
        small_budgets=tuple(6 * int(1 + index * 49 / 19) for index in range(20)),
        large_budgets=_log_budgets(10, 3200 / 6, 10, 6),
        exact_chunk_size=64,
    ),
    "gru": ValidationConfig(
        model="gru",
        batch=50,
        steps_or_layers=15,
        width=64,
        input_width=10,
        repeats=50,
        small_budgets=tuple(6 * int(1 + index * 49 / 19) for index in range(20)),
        large_budgets=_log_budgets(10, 2000, 15, 6),
        exact_chunk_size=64,
    ),
}


class DeepMLP(nn.Module):
    """The 15-layer, width-64 output-state MLP used by Figure 7."""

    def __init__(self, input_width: int, width: int, layers: int):
        super().__init__()
        modules = [nn.Linear(input_width, width)]
        for _ in range(layers - 1):
            modules.extend((nn.ReLU(), nn.Linear(width, width)))
        modules.append(nn.ReLU())
        self.layers = nn.Sequential(*modules)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TraceGRU(nn.Module):
    """GRU wrapper with an explicit corrected or historical layout."""

    def __init__(self, input_width: int, width: int, layout: str):
        super().__init__()
        if layout not in ("corrected", "historical"):
            raise ValueError("GRU layout must be 'corrected' or 'historical'")
        self.layout = layout
        self.rnn = nn.GRU(
            input_width,
            width,
            batch_first=(layout == "corrected"),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.rnn(inputs)[0]


def _operator_bundle(
    config: ValidationConfig,
    *,
    device: torch.device,
    gru_layout: str,
):
    torch.manual_seed(config.seed)
    if config.model == "mlp":
        inputs = torch.randn(
            config.batch,
            config.input_width,
            device=device,
        )
        model = DeepMLP(
            config.input_width,
            config.width,
            config.steps_or_layers,
        ).to(device)
        layout_note = "batch x feature"
    elif config.model == "gru":
        inputs = torch.randn(
            config.batch,
            config.steps_or_layers,
            config.input_width,
            device=device,
        )
        model = TraceGRU(config.input_width, config.width, gru_layout).to(device)
        layout_note = (
            "batch x time x hidden"
            if gru_layout == "corrected"
            else "raw shape batch x time x hidden, interpreted by nn.GRU as "
            "sequence x batch x hidden"
        )
    else:
        raise ValueError("unknown validation model: " + config.model)

    model.eval()
    jacobian, state, parameters = parameter_jacobian(model, inputs, "h")
    return jacobian, jacobian.gram(), {
        "parameter_count": sum(value.numel() for value in parameters.values()),
        "state_shape": list(state.shape),
        "state_dimension": state.numel(),
        "layout": layout_note,
    }


def dense_operator_checks(device: str = "cpu") -> Dict[str, float]:
    """Cheap invariants covering the dense reference and canonical Hutch++."""

    target = torch.device(device)
    spectrum = torch.tensor(
        [5.0, 3.0, 0.0, 0.0, 0.0, 0.0], device=target
    )
    operator = MatrixWrapper(torch.diag(spectrum), dev=target)
    direct = float(exact_trace(operator, chunk_size=3))
    torch.manual_seed(11)
    randomized = float(trace_hupp_op(operator, nsamp=6))
    if abs(direct - 8.0) > 1e-6:
        raise AssertionError("chunked exact trace disagrees with dense trace")
    if abs(randomized - direct) > 1e-4:
        raise AssertionError("canonical Hutch++ failed the rank-two dense check")

    config = SMOKE_CONFIGS["mlp"]
    _, ntk, _ = _operator_bundle(
        config,
        device=target,
        gru_layout="corrected",
    )
    dense = ntk.full_matrix()
    basis_trace = float(exact_trace(ntk, chunk_size=16))
    matrix_trace = float(torch.trace(dense))
    symmetry_error = float((dense - dense.mT).norm())
    if abs(basis_trace - matrix_trace) > 2e-4 * max(1.0, abs(matrix_trace)):
        raise AssertionError("Jacobian NTK basis trace disagrees with dense trace")
    if symmetry_error > 2e-4 * max(1.0, float(dense.norm())):
        raise AssertionError("Jacobian NTK is not numerically symmetric")
    return {
        "rank_two_trace": direct,
        "rank_two_hutchpp": randomized,
        "jacobian_ntk_trace": matrix_trace,
        "jacobian_ntk_symmetry_error": symmetry_error,
    }


def validation_work_plan(
    model: str,
    *,
    preset: str,
    repeat_start=None,
    repeat_stop=None,
    campaign: str = "both",
    budget_start=None,
    budget_stop=None,
) -> Dict[str, object]:
    """Resolve a validation shard without constructing a model or operator."""

    if preset not in ("smoke", "paper"):
        raise ValueError("preset must be 'smoke' or 'paper'")
    configs = SMOKE_CONFIGS if preset == "smoke" else PAPER_CONFIGS
    if model not in configs:
        raise ValueError("unknown validation model: " + model)
    if campaign not in ("small", "large", "both"):
        raise ValueError("campaign must be 'small', 'large', or 'both'")

    config = configs[model]
    repeat_indices = list(
        index_range(config.repeats, repeat_start, repeat_stop, "repeat")
    )
    available = (
        ("small", config.small_budgets),
        ("large", config.large_budgets),
    )
    selected = available if campaign == "both" else tuple(
        item for item in available if item[0] == campaign
    )
    campaigns = {}
    for name, budgets in selected:
        budget_indices = list(
            index_range(
                len(budgets),
                budget_start,
                budget_stop,
                name + " budget",
            )
        )
        campaigns[name] = {
            "budget_indices": budget_indices,
            "budgets": [budgets[index] for index in budget_indices],
        }

    selected_points = len(repeat_indices) * sum(
        len(value["budget_indices"]) for value in campaigns.values()
    )
    total_points = config.repeats * (
        len(config.small_budgets) + len(config.large_budgets)
    )
    return {
        "model": model,
        "repeat_indices": repeat_indices,
        "campaigns": campaigns,
        "selected_points": selected_points,
        "total_points": total_points,
        "is_partial": selected_points < total_points,
    }


def run_trace_validation(
    model: str,
    *,
    preset: str,
    device: str = "cpu",
    gru_layout: str = "corrected",
    repeat_start=None,
    repeat_stop=None,
    campaign: str = "both",
    budget_start=None,
    budget_stop=None,
) -> Dict[str, object]:
    """Run a Figure 2/7 measurement bundle and return JSON-safe results."""

    configs = SMOKE_CONFIGS if preset == "smoke" else PAPER_CONFIGS
    plan = validation_work_plan(
        model,
        preset=preset,
        repeat_start=repeat_start,
        repeat_stop=repeat_stop,
        campaign=campaign,
        budget_start=budget_start,
        budget_stop=budget_stop,
    )
    config = configs[model]
    target = torch.device(device)
    jacobian, ntk, metadata = _operator_bundle(
        config,
        device=target,
        gru_layout=gru_layout,
    )

    exact, exact_seconds = timed(
        lambda: exact_trace(ntk, chunk_size=config.exact_chunk_size),
        target,
    )
    records: List[Dict[str, object]] = []
    for campaign_name, campaign_plan in plan["campaigns"].items():
        for repeat in plan["repeat_indices"]:
            for budget in campaign_plan["budgets"]:
                methods = {
                    "historical_panel_m6_hutchpp": lambda budget=budget: historical_panel_m6_hutchpp(
                        ntk, budget
                    ),
                    "historical_panel_m6_rhutch": lambda budget=budget: historical_panel_m6_one_sided(
                        jacobian.T, budget
                    ),
                    "historical_panel_m6_fhutch": lambda budget=budget: historical_panel_m6_one_sided(
                        jacobian, budget
                    ),
                }
                # The smoke preset also exercises current, corrected APIs.
                # Historical paper budgets were not consistently divisible by
                # three, so silently substituting the maintained split would
                # change the published experiment.
                if preset == "smoke":
                    methods.update(
                        {
                            "current_equal_thirds_hutchpp": lambda budget=budget: trace_hupp_op(
                                ntk, nsamp=budget
                            ),
                            "algorithm2_equal_split_rhutch": lambda budget=budget: algorithm2_equal_split_one_sided(
                                jacobian.T, budget
                            ),
                            "algorithm2_equal_split_fhutch": lambda budget=budget: algorithm2_equal_split_one_sided(
                                jacobian, budget
                            ),
                        }
                    )
                for method_index, (name, method) in enumerate(methods.items()):
                    seed = config.seed + repeat * 100000 + budget * 10 + method_index
                    torch.manual_seed(seed)
                    estimate, seconds = timed(method, target)
                    records.append(
                        {
                            "campaign": campaign_name,
                            "repeat": repeat,
                            "budget": budget,
                            "seed": seed,
                            "method": name,
                            "estimate": estimate,
                            "seconds": seconds,
                            "relative_error": abs(estimate - exact)
                            / max(abs(exact), torch.finfo(torch.float64).tiny),
                            "historical_plot_relative_error": abs(estimate - exact)
                            / max(abs(estimate), torch.finfo(torch.float64).tiny),
                        }
                    )
    return {
        "schema_version": 1,
        "preset": preset,
        "model": model,
        "gru_layout": gru_layout if model == "gru" else None,
        "config": asdict(config),
        "shard": plan,
        "metadata": metadata,
        "exact_trace": exact,
        "exact_seconds": exact_seconds,
        "records": records,
    }
