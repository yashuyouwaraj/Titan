"""Tests for SGD optimizer."""

import numpy as np
import pytest

from titan_ai.nn.parameter import Parameter
from titan_ai.optim.sgd import SGD
from titan_ai.tensor import Tensor


class TestSGD:
    def test_sgd_single_update(self) -> None:
        """Test single SGD update."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p._data._grad = Tensor([0.1, 0.2])

        optimizer = SGD([p], lr=0.1)
        optimizer.step()

        # Expected: theta = theta - lr * grad
        # [1.0, 2.0] - 0.1 * [0.1, 0.2] = [0.99, 1.98]
        np.testing.assert_allclose(p.data.numpy(), [0.99, 1.98])

    def test_sgd_multiple_updates(self) -> None:
        """Test multiple SGD updates."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)

        optimizer = SGD([p], lr=0.1)

        # First update
        p._data._grad = Tensor([0.1, 0.2])
        optimizer.step()
        np.testing.assert_allclose(p.data.numpy(), [0.99, 1.98])

        # Second update
        p._data._grad = Tensor([0.05, 0.1])
        optimizer.step()
        np.testing.assert_allclose(p.data.numpy(), [0.985, 1.97])

    def test_sgd_momentum(self) -> None:
        """Test SGD with momentum."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)

        optimizer = SGD([p], lr=0.1, momentum=0.9)

        # First update
        p._data._grad = Tensor([0.1, 0.2])
        optimizer.step()
        np.testing.assert_allclose(p.data.numpy(), [0.99, 1.98])

        # Second update - momentum should accumulate
        p._data._grad = Tensor([0.05, 0.1])
        optimizer.step()
        # v = 0.9 * [0.1, 0.2] + [0.05, 0.1] = [0.14, 0.28]
        # theta = [0.99, 1.98] - 0.1 * [0.14, 0.28] = [0.976, 1.952]
        np.testing.assert_allclose(p.data.numpy(), [0.976, 1.952], rtol=1e-2)

    def test_sgd_weight_decay(self) -> None:
        """Test SGD with weight decay."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p._data._grad = Tensor([0.1, 0.2])

        optimizer = SGD([p], lr=0.1, weight_decay=0.01)
        optimizer.step()

        # With weight decay: grad = grad + 0.01 * theta
        # grad = [0.1, 0.2] + 0.01 * [1.0, 2.0] = [0.11, 0.22]
        # theta = [1.0, 2.0] - 0.1 * [0.11, 0.22] = [0.989, 1.978]
        np.testing.assert_allclose(p.data.numpy(), [0.989, 1.978])

    def test_sgd_invalid_momentum(self) -> None:
        """Test invalid momentum value."""
        p = Parameter(Tensor([1.0, 2.0]))

        with pytest.raises(ValueError, match="Invalid momentum"):
            SGD([p], momentum=-0.1)

    def test_sgd_invalid_nesterov(self) -> None:
        """Test Nesterov with invalid configuration."""
        p = Parameter(Tensor([1.0, 2.0]))

        with pytest.raises(ValueError, match="Nesterov momentum requires"):
            SGD([p], nesterov=True, dampening=0.1)

    def test_sgd_multiple_params(self) -> None:
        """Test SGD with multiple parameters."""
        p1 = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p2 = Parameter(Tensor([3.0, 4.0]), requires_grad=True)

        p1._data._grad = Tensor([0.1, 0.2])
        p2._data._grad = Tensor([0.3, 0.4])

        optimizer = SGD([p1, p2], lr=0.1)
        optimizer.step()

        np.testing.assert_allclose(p1.data.numpy(), [0.99, 1.98])
        np.testing.assert_allclose(p2.data.numpy(), [2.97, 3.96])
