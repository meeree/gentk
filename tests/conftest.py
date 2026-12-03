"""Small fixtures shared by bounded regression tests."""

import pytest

from gentk import MatrixWrapper


class CountingMatrix(MatrixWrapper):
    """Matrix wrapper that records the number of forward probe actions."""

    def __init__(self, matrix):
        super().__init__(matrix)
        self.actions = 0

    def batched_call(self, values, randomness="different"):
        self.actions += values.shape[0]
        return super().batched_call(values)


@pytest.fixture
def counting_matrix():
    return CountingMatrix
