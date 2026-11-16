"""Tests for activation functions."""

import numpy as np

from titan_ai.nn.activations.functional import gelu, relu, sigmoid, tanh
from titan_ai.tensor import Tensor


class TestReLU:
    """Test ReLU activation."""

    def test_positive(self) -> None:
        """Test ReLU with positive values."""
        x = Tensor([1.0, 2.0, 3.0])
        y = relu(x)

        np.testing.assert_allclose(y.numpy(), [1.0, 2.0, 3.0])

    def test_negative(self) -> None:
        """Test ReLU with negative values."""
        x = Tensor([-1.0, -2.0, -3.0])
        y = relu(x)

        np.testing.assert_allclose(y.numpy(), [0.0, 0.0, 0.0])

    def test_mixed(self) -> None:
        """Test ReLU with mixed values."""
        x = Tensor([-1.0, 0.0, 1.0])
        y = relu(x)

        np.testing.assert_allclose(y.numpy(), [0.0, 0.0, 1.0])

    def test_backward(self) -> None:
        """Test ReLU backward."""
        x = Tensor([-1.0, 0.0, 1.0], requires_grad=True)
        y = relu(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        # Gradient should be 0 for negative, 0.5 for zero (subgradient), 1 for positive
        np.testing.assert_allclose(x.grad.numpy(), [0.0, 0.5, 1.0])


class TestSigmoid:
    """Test Sigmoid activation."""

    def test_zero(self) -> None:
        """Test sigmoid at zero."""
        x = Tensor([0.0])
        y = sigmoid(x)

        np.testing.assert_allclose(y.numpy(), [0.5])

    def test_positive(self) -> None:
        """Test sigmoid with positive values."""
        x = Tensor([1.0, 2.0])
        y = sigmoid(x)

        # sigmoid(1) ≈ 0.731, sigmoid(2) ≈ 0.881
        expected = [1.0 / (1.0 + np.exp(-1.0)), 1.0 / (1.0 + np.exp(-2.0))]
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-5)

    def test_negative(self) -> None:
        """Test sigmoid with negative values."""
        x = Tensor([-1.0, -2.0])
        y = sigmoid(x)

        expected = [1.0 / (1.0 + np.exp(1.0)), 1.0 / (1.0 + np.exp(2.0))]
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-5)

    def test_backward(self) -> None:
        """Test sigmoid backward."""
        x = Tensor([0.0, 1.0], requires_grad=True)
        y = sigmoid(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        # Gradient should be sigmoid(x) * (1 - sigmoid(x))
        assert x.grad.numpy()[0] > 0
        assert x.grad.numpy()[1] > 0


class TestTanh:
    """Test Tanh activation."""

    def test_zero(self) -> None:
        """Test tanh at zero."""
        x = Tensor([0.0])
        y = tanh(x)

        np.testing.assert_allclose(y.numpy(), [0.0])

    def test_positive(self) -> None:
        """Test tanh with positive values."""
        x = Tensor([1.0, 2.0])
        y = tanh(x)

        expected = [np.tanh(1.0), np.tanh(2.0)]
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-5)

    def test_negative(self) -> None:
        """Test tanh with negative values."""
        x = Tensor([-1.0, -2.0])
        y = tanh(x)

        expected = [np.tanh(-1.0), np.tanh(-2.0)]
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-5)

    def test_backward(self) -> None:
        """Test tanh backward."""
        x = Tensor([0.0, 1.0], requires_grad=True)
        y = tanh(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        # Gradient should be 1 - tanh(x)^2
        assert x.grad.numpy()[0] > 0
        assert x.grad.numpy()[1] > 0


class TestGELU:
    """Test GELU activation."""

    def test_zero(self) -> None:
        """Test GELU at zero."""
        x = Tensor([0.0])
        y = gelu(x)

        np.testing.assert_allclose(y.numpy(), [0.0])

    def test_positive(self) -> None:
        """Test GELU with positive values."""
        x = Tensor([1.0, 2.0])
        y = gelu(x)

        # GELU should be close to x for large positive values
        assert y.numpy()[0] > 0
        assert y.numpy()[1] > 0

    def test_negative(self) -> None:
        """Test GELU with negative values."""
        x = Tensor([-1.0, -2.0])
        y = gelu(x)

        # GELU should be close to 0 for large negative values
        assert y.numpy()[0] < 0
        assert y.numpy()[1] < 0
        assert abs(y.numpy()[1]) < abs(x.numpy()[1])

    def test_backward(self) -> None:
        """Test GELU backward."""
        x = Tensor([0.0, 1.0], requires_grad=True)
        y = gelu(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        # Gradient should be positive for these inputs
        assert x.grad.numpy()[0] > 0
        assert x.grad.numpy()[1] > 0
