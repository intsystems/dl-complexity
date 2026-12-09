"""Nearest-grid regression cases for the public Arora projection."""

import pytest
import torch

from dl_complexity.compression import matrix_project


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "value,grid,index",
    [(49984, [-49984, -30000], 1), (-49984, [30000, 49984], 0), (0, [-1, 1], 0)],
)
def test_projection_selects_nearest_even_if_both_half_distances_overflow(
    dtype, value, grid, index
):
    x = torch.tensor([[value]], dtype=dtype)
    alphabet = x.new_tensor(grid)
    result = matrix_project(x, torch.ones_like(x)[None], alphabet)
    assert result.coefficient_indices.tolist() == [index]
    assert result.max_coefficient_rounding_error.item() == abs(
        x.item() - alphabet[index].item()
    )
    torch.testing.assert_close(result.reconstructed, alphabet[index].reshape_as(x))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_projection_promotes_before_accumulation(dtype):
    limit = torch.finfo(dtype).max
    x = torch.full((1, 2), limit, dtype=dtype)
    result = matrix_project(x, torch.ones_like(x)[None], x.new_tensor([0, limit]))
    torch.testing.assert_close(result.reconstructed, x)
    assert result.max_coefficient_rounding_error.item() == limit


def test_projection_double_extremes_and_unrepresentable_error():
    limit = torch.finfo(torch.float64).max
    x = torch.tensor([[limit]], dtype=torch.float64)
    helper = torch.ones_like(x)[None]
    result = matrix_project(x, helper, x.new_tensor([-limit, 0]))
    assert result.coefficient_indices.item() == 1
    assert result.max_coefficient_rounding_error.item() == limit
    with pytest.raises(ValueError, match="overflow"):
        matrix_project(x, helper, x.new_tensor([-limit]))
    with pytest.raises(ValueError, match="overflow"):
        matrix_project(x.repeat(1, 2), helper.repeat(1, 1, 2), x.new_tensor([0]))


def test_repeated_extreme_coefficients_have_finite_mean():
    x = torch.tensor([[torch.finfo(torch.float64).max]], dtype=torch.float64)
    projection = matrix_project(x, x.new_ones(2, 1, 1), x.flatten())
    torch.testing.assert_close(projection.reconstructed, x)
