"""Tests for activation functions."""

import warnings

import numpy as np

from titan_ai.nn.activations.functional import gelu, relu, sigmoid, tanh
from titan_ai.tensor import Tensor
from titan_ai.tensor.autograd.gradient_check import check_gradient
from titan_ai.tensor.dtypes.dtypes import Dtype


def _sigmoid_reference(x: np.ndarray) -> np.ndarray:
    """Overflow-free NumPy reference for sigmoid."""
    result = np.empty(x.shape, dtype=np.float64)
    positive = x >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_negative = np.exp(x[~positive])
    result[~positive] = exp_negative / (1.0 + exp_negative)
    return result


def _gelu_reference(x: np.ndarray) -> np.ndarray:
    """Tanh-approximation reference matching the implemented formula."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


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

    def test_matrix_shape_preserved(self) -> None:
        """Test ReLU preserves 2D shape element-wise."""
        x = Tensor([[-1.0, 2.0], [3.0, -4.0]])
        y = relu(x)
        assert y.shape == (2, 2)
        np.testing.assert_allclose(y.numpy(), [[0.0, 2.0], [3.0, 0.0]])

    def test_float32_dtype_preserved(self) -> None:
        """Test ReLU keeps float32 dtype."""
        y = relu(Tensor([-1.0, 1.0], dtype=Dtype.float32))
        assert y.dtype == Dtype.float32

    def test_backward(self) -> None:
        """Test ReLU backward with the documented subgradient at zero."""
        x = Tensor([-1.0, 0.0, 1.0], requires_grad=True)
        y = relu(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        # Derivative convention at x = 0 is the symmetric subgradient 1/2:
        # relu(x) = (x + |x|) / 2 and abs uses the 0 subgradient at the origin.
        np.testing.assert_allclose(x.grad.numpy(), [0.0, 0.5, 1.0])

    def test_backward_matches_numerical_gradient(self) -> None:
        """Test ReLU analytical gradient against central differences."""
        x = Tensor([-1.2, -0.4, 0.3, 1.7], requires_grad=True)
        assert check_gradient(lambda t: relu(t).sum(), x, atol=1e-7, rtol=1e-6)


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
        expected = [1.0 / (1.0 + np.exp(-1.0)), 1.0 / (1.0 + np.exp(-2.0))]
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-12)

    def test_negative(self) -> None:
        """Test sigmoid with negative values."""
        x = Tensor([-1.0, -2.0])
        y = sigmoid(x)
        expected = [1.0 / (1.0 + np.exp(1.0)), 1.0 / (1.0 + np.exp(2.0))]
        np.testing.assert_allclose(y.numpy(), expected, atol=1e-12)

    def test_matches_reference_across_range(self) -> None:
        """Test sigmoid values against an overflow-free reference."""
        xs = np.array([-30.0, -5.5, -0.7, 0.0, 0.9, 6.2, 25.0])
        y = sigmoid(Tensor(xs))
        np.testing.assert_allclose(y.numpy(), _sigmoid_reference(xs), atol=1e-12)

    def test_extreme_inputs_are_finite_without_warnings(self) -> None:
        """Test sigmoid saturation for very large magnitude inputs."""
        xs = np.array([-800.0, -100.0, 100.0, 800.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            y = sigmoid(Tensor(xs))
        values = y.numpy()
        assert np.all(np.isfinite(values))
        np.testing.assert_allclose(values, _sigmoid_reference(xs), atol=1e-12)
        assert values[0] == 0.0
        assert values[3] == 1.0

    def test_float32_dtype_preserved(self) -> None:
        """Test sigmoid keeps float32 dtype."""
        y = sigmoid(Tensor([-1.0, 1.0], dtype=Dtype.float32))
        assert y.dtype == Dtype.float32

    def test_backward(self) -> None:
        """Test sigmoid backward equals s(x) * (1 - s(x))."""
        xs = np.array([-2.0, -0.5, 0.0, 1.3])
        x = Tensor(xs, requires_grad=True)
        sigmoid(x).sum().backward()
        expected = _sigmoid_reference(xs) * (1.0 - _sigmoid_reference(xs))
        np.testing.assert_allclose(x.grad.numpy(), expected, atol=1e-12)

    def test_backward_matches_numerical_gradient(self) -> None:
        """Test sigmoid analytical gradient against central differences."""
        x = Tensor([-1.1, -0.2, 0.8, 2.4], requires_grad=True)
        assert check_gradient(lambda t: sigmoid(t).sum(), x, atol=1e-7, rtol=1e-6)


class TestTanh:
    """Test Tanh activation."""

    def test_zero(self) -> None:
        """Test tanh at zero."""
        x = Tensor([0.0])
        y = tanh(x)
        np.testing.assert_allclose(y.numpy(), [0.0])

    def test_positive(self) -> None:
        """Test tanh forward against NumPy for positive values."""
        x = Tensor([1.0, 2.0])
        y = tanh(x)
        np.testing.assert_allclose(y.numpy(), [np.tanh(1.0), np.tanh(2.0)], atol=1e-12)

    def test_negative(self) -> None:
        """Test tanh forward against NumPy for negative values."""
        x = Tensor([-1.0, -2.0])
        y = tanh(x)
        np.testing.assert_allclose(y.numpy(), [np.tanh(-1.0), np.tanh(-2.0)], atol=1e-12)

    def test_matrix_values_against_numpy(self) -> None:
        """Test tanh forward element-wise on a 2D tensor."""
        xs = np.array([[-3.0, -0.4], [0.6, 2.2]])
        y = tanh(Tensor(xs))
        assert y.shape == (2, 2)
        np.testing.assert_allclose(y.numpy(), np.tanh(xs), atol=1e-12)

    def test_float32_dtype_preserved(self) -> None:
        """Test tanh keeps float32 dtype."""
        y = tanh(Tensor([-1.0, 1.0], dtype=Dtype.float32))
        assert y.dtype == Dtype.float32

    def test_backward(self) -> None:
        """Test tanh backward equals 1 - tanh(x)^2."""
        xs = np.array([-1.5, 0.0, 0.8])
        x = Tensor(xs, requires_grad=True)
        tanh(x).sum().backward()
        expected = 1.0 - np.tanh(xs) ** 2
        np.testing.assert_allclose(x.grad.numpy(), expected, atol=1e-12)

    def test_backward_matches_numerical_gradient(self) -> None:
        """Test tanh analytical gradient against central differences."""
        x = Tensor([-0.9, -0.1, 0.5, 1.8], requires_grad=True)
        assert check_gradient(lambda t: tanh(t).sum(), x, atol=1e-7, rtol=1e-6)


class TestGELU:
    """Test GELU activation."""

    def test_zero(self) -> None:
        """Test GELU at zero."""
        y = gelu(Tensor([0.0]))
        np.testing.assert_allclose(y.numpy(), [0.0])

    def test_forward_matches_tanh_approximation_reference(self) -> None:
        """Test GELU forward against the documented tanh approximation."""
        xs = np.array([-4.0, -1.5, -0.2, 0.0, 0.35, 1.2, 3.5])
        y = gelu(Tensor(xs))
        np.testing.assert_allclose(y.numpy(), _gelu_reference(xs), atol=1e-12)

    def test_positive(self) -> None:
        """Test GELU behaves like the identity for large positive values."""
        xs = np.array([1.0, 8.0])
        y = gelu(Tensor(xs)).numpy()
        np.testing.assert_allclose(y, _gelu_reference(xs), atol=1e-12)
        assert y[1] > 7.9

    def test_negative(self) -> None:
        """Test GELU squashes large negative values toward zero."""
        xs = np.array([-1.0, -8.0])
        y = gelu(Tensor(xs)).numpy()
        np.testing.assert_allclose(y, _gelu_reference(xs), atol=1e-12)
        assert abs(y[1]) < 1e-3

    def test_float32_dtype_preserved(self) -> None:
        """Test GELU keeps float32 dtype."""
        y = gelu(Tensor([-1.0, 1.0], dtype=Dtype.float32))
        assert y.dtype == Dtype.float32

    def test_backward(self) -> None:
        """Test GELU backward is positive for the sampled inputs."""
        x = Tensor([0.0, 1.0], requires_grad=True)
        gelu(x).sum().backward()
        assert x.grad is not None
        assert x.grad.numpy()[0] > 0
        assert x.grad.numpy()[1] > 0

    def test_backward_matches_numerical_gradient(self) -> None:
        """Test GELU analytical gradient against central differences."""
        x = Tensor([-1.4, -0.3, 0.6, 1.9], requires_grad=True)
        assert check_gradient(lambda t: gelu(t).sum(), x, atol=1e-7, rtol=1e-6)
