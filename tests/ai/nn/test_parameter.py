"""Tests for Parameter class."""

import numpy as np

from titan_ai.nn.parameter import Parameter
from titan_ai.tensor import Tensor
from titan_ai.tensor.dtypes.dtypes import Dtype


class TestParameter:
    """Test Parameter construction and gradient behavior."""

    def test_parameter_construction(self) -> None:
        """Test that Parameter wraps a Tensor correctly."""
        data = Tensor([1.0, 2.0, 3.0])
        param = Parameter(data)
        assert param.data is data
        assert param.shape == (3,)
        assert param.requires_grad is True

    def test_parameter_metadata_delegates_to_tensor(self) -> None:
        """Test dtype and device exposure."""
        data = Tensor([[1.0, 2.0]], dtype=Dtype.float32)
        param = Parameter(data)
        assert param.dtype == Dtype.float32
        assert param.device.type == "cpu"

    def test_parameter_requires_grad_false(self) -> None:
        """Test Parameter with requires_grad=False."""
        data = Tensor([1.0, 2.0, 3.0])
        param = Parameter(data, requires_grad=False)
        assert param.requires_grad is False

    def test_parameter_requires_grad_can_be_toggled(self) -> None:
        """Test requires_grad can be disabled and re-enabled."""
        param = Parameter(Tensor([1.0]))
        param.requires_grad = False
        assert param.requires_grad is False
        assert param.data.requires_grad is False
        param.requires_grad = True
        assert param.requires_grad is True

    def test_parameter_identity_is_the_wrapped_tensor(self) -> None:
        """Test Parameter keeps a strong reference to one Tensor object."""
        data = Tensor([4.0, 5.0])
        param = Parameter(data)
        param_again = Parameter(data)
        assert param.data is param_again.data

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
        result1 = param.data * 2.0
        loss1 = result1.sum()
        loss1.backward()
        assert param.grad is not None
        np.testing.assert_allclose(param.grad.numpy(), [2.0, 2.0, 2.0])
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
        param = Parameter(Tensor([1.0, 2.0, 3.0]))
        repr_str = repr(param)
        assert "Parameter" in repr_str
        assert "shape=(3,)" in repr_str
