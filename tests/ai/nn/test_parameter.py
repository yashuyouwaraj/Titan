"""Tests for Parameter class."""

import numpy as np

from titan_ai.nn.parameter import Parameter
from titan_ai.tensor import Tensor


class TestParameter:
    """Test Parameter construction and gradient behavior."""

    def test_parameter_construction(self) -> None:
        """Test that Parameter wraps a Tensor correctly."""
        data = Tensor([1.0, 2.0, 3.0])
        param = Parameter(data)

        assert param.data is data
        assert param.shape == (3,)
        assert param.requires_grad is True

    def test_parameter_requires_grad_false(self) -> None:
        """Test Parameter with requires_grad=False."""
        data = Tensor([1.0, 2.0, 3.0])
        param = Parameter(data, requires_grad=False)

        assert param.requires_grad is False

    def test_parameter_gradient_tracking(self) -> None:
        """Test that Parameter participates in Autograd."""
        data = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        param = Parameter(data)

        result = param.data * 2.0
        loss = result.sum()
        loss.backward()

        assert param.grad is not None
        np.testing.assert_allclose(param.grad.numpy(), [2.0, 2.0, 2.0])

    def test_parameter_gradient_accumulation(self) -> None:
        """Test that gradients accumulate correctly."""
        data = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        param = Parameter(data)

        # First backward
        result1 = param.data * 2.0
        loss1 = result1.sum()
        loss1.backward()

        assert param.grad is not None
        np.testing.assert_allclose(param.grad.numpy(), [2.0, 2.0, 2.0])

        # Second backward should accumulate
        result2 = param.data * 3.0
        loss2 = result2.sum()
        loss2.backward()

        np.testing.assert_allclose(param.grad.numpy(), [5.0, 5.0, 5.0])

    def test_parameter_zero_grad(self) -> None:
        """Test zero_grad resets gradient to None."""
        data = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        param = Parameter(data)

        result = param.data * 2.0
        loss = result.sum()
        loss.backward()

        assert param.grad is not None

        param.zero_grad()

        assert param.grad is None

    def test_parameter_repr(self) -> None:
        """Test Parameter string representation."""
        data = Tensor([1.0, 2.0, 3.0])
        param = Parameter(data)

        repr_str = repr(param)
        assert "Parameter" in repr_str
        assert "shape=(3,)" in repr_str
