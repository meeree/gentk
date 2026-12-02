"""Fast smoke tests for the maintained public examples."""

from examples.implicit_rnn.demo import run_demo as run_implicit_rnn
from examples.layerwise_transformer.demo import run_demo as run_layerwise
from examples.randomized_trace.demo import run_demo as run_randomized_trace
from examples.rnn_factorization.demo import run_demo as run_factorization


def test_implicit_rnn_example():
    result = run_implicit_rnn()
    assert result["inverse_relative_error"] < 1e-10
    assert result["adjoint_relative_error"] < 1e-10
    assert result["factorization_relative_error"] < 1e-12
    assert result["gentk_quadratic_form"] >= -1e-10


def test_randomized_trace_example():
    result = run_randomized_trace()
    assert abs(result["trace_estimate"] - result["trace_exact"]) < 1e-5
    assert abs(
        result["frobenius_estimate"] - result["frobenius_exact"]
    ) < 1e-5
    assert abs(result["alignment_estimate"] - result["alignment_exact"]) < 1e-5
    assert abs(
        result["effective_rank_estimate"] - result["effective_rank_exact"]
    ) < 1e-5


def test_layerwise_transformer_example():
    result = run_layerwise()
    assert result["inverse_relative_error"] < 1e-10
    assert result["adjoint_relative_error"] < 1e-10
    assert result["backward_depth_leak"] == 0.0
    assert result["downstream_impulse_energy"] > 0.0


def test_rnn_factorization_example():
    result = run_factorization()
    assert result["factorization_relative_error"] < 1e-5
    assert result["factorization_cosine"] > 1.0 - 1e-5
    assert (
        result["memory_aligned_target_fraction"]
        > result["generic_target_fraction"]
    )
