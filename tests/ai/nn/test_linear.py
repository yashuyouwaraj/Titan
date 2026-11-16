"""Tests for Linear layer."""

import numpy as np
import pytest

from titan_ai.nn.layers.linear import Linear
from titan_ai.tensor import Tensor


class TestLinear:
    """Test Linear layer forward and backward behavior."""

    def test_linear_construction(self) -> None:
        """Test Linear layer construction."""
        layer = Linear(10, 5)

        assert layer.in_features == 10
        assert layer.out_features == 5
        assert layer.weight.shape == (5, 10)
        assert layer.bias is not None
        assert layer.bias.shape == (5,)

    def test_linear_no_bias(self) -> None:
        """Test Linear layer without bias."""
        layer = Linear(10, 5, bias=False)

        assert layer.bias is None

    def test_linear_forward_1d(self) -> None:
        """Test Linear forward with 1D input."""
        layer = Linear(3, 2)
        # Set known weights for predictable output
        from titan_ai.nn.init.initialization import ones_, zeros_

        ones_(layer.weight.data)
        zeros_(layer.bias.data)

        x = Tensor([1.0, 2.0, 3.0])
        y = layer(x)

        assert y.shape == (2,)
        # y = x * W^T + b = [1,2,3] * [[1,1,1],[1,1,1]] = [6,6]
        np.testing.assert_allclose(y.numpy(), [6.0, 6.0])

    def test_linear_forward_2d(self) -> None:
        """Test Linear forward with 2D input."""
        layer = Linear(3, 2)
        from titan_ai.nn.init.initialization import ones_, zeros_

        ones_(layer.weight.data)
        zeros_(layer.bias.data)

        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        y = layer(x)

        assert y.shape == (2, 2)
        # Row 0: [1,2,3] * W^T = [6,6]
        # Row 1: [4,5,6] * W^T = [15,15]
        np.testing.assert_allclose(y.numpy(), [[6.0, 6.0], [15.0, 15.0]])

    def test_linear_forward_with_bias(self) -> None:
        """Test Linear forward with bias."""
        layer = Linear(3, 2)
        from titan_ai.nn.init.initialization import ones_

        ones_(layer.weight.data)
        ones_(layer.bias.data)

        x = Tensor([1.0, 2.0, 3.0])
        y = layer(x)

        assert y.shape == (2,)
        # y = x * W^T + b = [6,6] + [1,1] = [7,7]
        np.testing.assert_allclose(y.numpy(), [7.0, 7.0])

    def test_linear_invalid_input_shape(self) -> None:
        """Test Linear raises error for invalid input shape."""
        layer = Linear(10, 5)

        x = Tensor([1.0, 2.0, 3.0])  # Wrong size

        with pytest.raises(ValueError, match="Expected input size 10"):
            layer(x)

    def test_linear_backward_weight_gradient(self) -> None:
        """Test Linear backward computes weight gradient."""
        layer = Linear(3, 2)
        from titan_ai.nn.init.initialization import ones_, zeros_

        ones_(layer.weight.data)
        zeros_(layer.bias.data)

        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()

        assert layer.weight.grad is not None
        assert layer.weight.grad.shape == (2, 3)

    def test_linear_backward_bias_gradient(self) -> None:
        """Test Linear backward computes bias gradient."""
        layer = Linear(3, 2)
        from titan_ai.nn.init.initialization import ones_

        ones_(layer.weight.data)
        ones_(layer.bias.data)

        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()

        assert layer.bias.grad is not None
        assert layer.bias.grad.shape == (2,)

    def test_linear_backward_input_gradient(self) -> None:
        """Test Linear backward computes input gradient."""
        layer = Linear(3, 2)
        from titan_ai.nn.init.initialization import ones_, zeros_

        ones_(layer.weight.data)
        zeros_(layer.bias.data)

        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.shape == (3,)

    def test_linear_repr(self) -> None:
        """Test Linear string representation."""
        layer = Linear(10, 5)

        repr_str = repr(layer)
        assert "Linear" in repr_str
        assert "in_features=10" in repr_str
        assert "out_features=5" in repr_str
        assert "bias=True" in repr_str

    def test_linear_repr_no_bias(self) -> None:
        """Test Linear repr without bias."""
        layer = Linear(10, 5, bias=False)

        repr_str = repr(layer)
        assert "bias=False" in repr_str
