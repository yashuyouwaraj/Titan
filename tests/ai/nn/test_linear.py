"""Tests for Linear layer."""

import numpy as np
import pytest

from titan_ai.nn.init.initialization import ones_, zeros_
from titan_ai.nn.layers.linear import Linear
from titan_ai.tensor import Tensor
from titan_ai.tensor.dtypes.dtypes import Dtype


def _configure(layer: Linear, weight: np.ndarray, bias: np.ndarray | None) -> None:
    """Overwrite layer storage with deterministic NumPy values."""
    layer.weight.data._backend._array[:] = weight
    if bias is not None and layer.bias is not None:
        layer.bias.data._backend._array[:] = bias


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
        assert len(list(layer.parameters())) == 1

    def test_linear_rejects_invalid_feature_dimensions(self) -> None:
        """Test Linear validates feature dimensions."""
        with pytest.raises(ValueError, match="positive integer"):
            Linear(0, 5)
        with pytest.raises(ValueError, match="positive integer"):
            Linear(3, -2)

    def test_linear_forward_1d(self) -> None:
        """Test Linear forward with 1D input."""
        layer = Linear(3, 2)
        ones_(layer.weight.data)
        zeros_(layer.bias.data)
        x = Tensor([1.0, 2.0, 3.0])
        y = layer(x)
        assert y.shape == (2,)
        np.testing.assert_allclose(y.numpy(), [6.0, 6.0])

    def test_linear_forward_2d(self) -> None:
        """Test Linear forward with 2D input."""
        layer = Linear(3, 2)
        ones_(layer.weight.data)
        zeros_(layer.bias.data)
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        y = layer(x)
        assert y.shape == (2, 2)
        np.testing.assert_allclose(y.numpy(), [[6.0, 6.0], [15.0, 15.0]])

    def test_linear_forward_with_bias(self) -> None:
        """Test Linear forward with bias."""
        layer = Linear(3, 2)
        ones_(layer.weight.data)
        ones_(layer.bias.data)
        x = Tensor([1.0, 2.0, 3.0])
        y = layer(x)
        assert y.shape == (2,)
        np.testing.assert_allclose(y.numpy(), [7.0, 7.0])

    def test_linear_forward_matches_numpy_random_weights(self) -> None:
        """Test forward output equals x @ W.T + b for random values."""
        rng = np.random.default_rng(7)
        weight = rng.normal(size=(2, 3))
        bias = rng.normal(size=(2,))
        layer = Linear(3, 2)
        _configure(layer, weight, bias)

        x_vector = rng.normal(size=(3,))
        y_1d = layer(Tensor(x_vector))
        assert y_1d.shape == (2,)
        np.testing.assert_allclose(y_1d.numpy(), x_vector @ weight.T + bias, atol=1e-12)

        x_batch = rng.normal(size=(5, 3))
        y_2d = layer(Tensor(x_batch))
        assert y_2d.shape == (5, 2)
        np.testing.assert_allclose(y_2d.numpy(), x_batch @ weight.T + bias, atol=1e-12)

    def test_linear_forward_without_bias_matches_numpy(self) -> None:
        """Test bias-free forward equals x @ W.T."""
        rng = np.random.default_rng(11)
        weight = rng.normal(size=(4, 3))
        layer = Linear(3, 4, bias=False)
        _configure(layer, weight, None)
        x_batch = rng.normal(size=(6, 3))
        y = layer(Tensor(x_batch))
        np.testing.assert_allclose(y.numpy(), x_batch @ weight.T, atol=1e-12)

    def test_linear_forward_promotes_float32_input_to_parameter_dtype(self) -> None:
        """Test forward with float32 input yields the float64 parameter dtype.

        Linear parameters use the Tensor library default dtype (float64), so a
        float32 input promotes to float64 through matmul and addition.
        """
        layer = Linear(3, 2)
        _configure(
            layer,
            np.ones((2, 3), dtype=np.float64),
            np.zeros(2, dtype=np.float64),
        )
        x = Tensor([[1.0, 2.0, 3.0]], dtype=Dtype.float32)
        y = layer(x)
        assert y.dtype == Dtype.float64

    def test_linear_invalid_input_shape(self) -> None:
        """Test Linear raises error for invalid input shape."""
        layer = Linear(10, 5)
        x = Tensor([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="Expected input size 10"):
            layer(x)

    def test_linear_invalid_batch_feature_size(self) -> None:
        """Test Linear rejects 2D inputs with wrong feature count."""
        layer = Linear(3, 2)
        x = Tensor([[1.0, 2.0]])
        with pytest.raises(ValueError, match="Expected input size 3"):
            layer(x)

    def test_linear_rejects_3d_input(self) -> None:
        """Test Linear rejects inputs of rank 3."""
        layer = Linear(3, 2)
        x = Tensor([[[1.0, 2.0, 3.0]]])
        with pytest.raises(ValueError, match="1D or 2D input"):
            layer(x)

    def test_linear_backward_weight_gradient(self) -> None:
        """Test Linear backward computes weight gradient."""
        layer = Linear(3, 2)
        ones_(layer.weight.data)
        zeros_(layer.bias.data)
        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = layer(x)
        y.sum().backward()
        assert layer.weight.grad is not None
        assert layer.weight.grad.shape == (2, 3)

    def test_linear_backward_bias_gradient(self) -> None:
        """Test Linear backward computes bias gradient."""
        layer = Linear(3, 2)
        ones_(layer.weight.data)
        ones_(layer.bias.data)
        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = layer(x)
        y.sum().backward()
        assert layer.bias.grad is not None
        assert layer.bias.grad.shape == (2,)

    def test_linear_backward_input_gradient(self) -> None:
        """Test Linear backward computes input gradient."""
        layer = Linear(3, 2)
        ones_(layer.weight.data)
        zeros_(layer.bias.data)
        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = layer(x)
        y.sum().backward()
        assert x.grad is not None
        assert x.grad.shape == (3,)

    def test_linear_backward_gradients_match_numpy(self) -> None:
        """Test input, weight, and bias gradients against NumPy formulas."""
        rng = np.random.default_rng(23)
        weight = rng.normal(size=(2, 3))
        bias = rng.normal(size=(2,))
        x_batch = rng.normal(size=(4, 3))
        grad_output = rng.normal(size=(4, 2))

        layer = Linear(3, 2)
        _configure(layer, weight, bias)
        x = Tensor(x_batch, requires_grad=True)
        y = layer(x)
        y.backward(Tensor(grad_output))

        np.testing.assert_allclose(x.grad.numpy(), grad_output @ weight, atol=1e-12)
        np.testing.assert_allclose(layer.weight.grad.numpy(), grad_output.T @ x_batch, atol=1e-12)
        np.testing.assert_allclose(layer.bias.grad.numpy(), grad_output.sum(axis=0), atol=1e-12)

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
