"""Tests for Adam and AdamW optimizers."""

import numpy as np
import pytest

from titan_ai.nn.parameter import Parameter
from titan_ai.optim.adam import Adam, AdamW
from titan_ai.tensor import Tensor


class TestAdam:
    def test_adam_first_update(self) -> None:
        """Test first Adam update."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p._data._grad = Tensor([0.1, 0.2])

        optimizer = Adam([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
        optimizer.step()

        # Parameter should change in the negative direction
        assert p.data.numpy()[0] < 1.0
        assert p.data.numpy()[1] < 2.0

    def test_adam_multiple_updates(self) -> None:
        """Test multiple Adam updates."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)

        optimizer = Adam([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8)

        # First update
        p._data._grad = Tensor([0.1, 0.2])
        initial = p.data.numpy().copy()
        optimizer.step()
        assert not np.allclose(p.data.numpy(), initial)

        # Second update
        p._data._grad = Tensor([0.05, 0.1])
        optimizer.step()
        # Parameter should continue changing
        assert not np.allclose(p.data.numpy(), initial)

    def test_adam_invalid_betas(self) -> None:
        """Test invalid beta values."""
        p = Parameter(Tensor([1.0, 2.0]))

        with pytest.raises(ValueError, match="Invalid beta1"):
            Adam([p], betas=(1.1, 0.999))

        with pytest.raises(ValueError, match="Invalid beta2"):
            Adam([p], betas=(0.9, 1.1))

    def test_adam_invalid_eps(self) -> None:
        """Test invalid epsilon value."""
        p = Parameter(Tensor([1.0, 2.0]))

        with pytest.raises(ValueError, match="Invalid eps"):
            Adam([p], eps=-1.0)


class TestAdamW:
    def test_adamw_decoupled_weight_decay(self) -> None:
        """Test AdamW decoupled weight decay."""
        p = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p._data._grad = Tensor([0.1, 0.2])

        optimizer = AdamW([p], lr=0.1, weight_decay=0.01)
        optimizer.step()

        # Parameter should decrease due to both weight decay and gradient
        assert p.data.numpy()[0] < 1.0
        assert p.data.numpy()[1] < 2.0

    def test_adamw_difference_from_adam(self) -> None:
        """Test that AdamW differs from Adam with weight decay."""
        p1 = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p2 = Parameter(Tensor([1.0, 2.0]), requires_grad=True)

        p1._data._grad = Tensor([0.1, 0.2])
        p2._data._grad = Tensor([0.1, 0.2])

        optimizer_adam = Adam([p1], lr=0.1, weight_decay=0.01)
        optimizer_adamw = AdamW([p2], lr=0.1, weight_decay=0.01)

        optimizer_adam.step()
        optimizer_adamw.step()

        # Adam and AdamW should produce different results due to different
        # weight decay handling (coupled vs decoupled)
        assert not np.allclose(p1.data.numpy(), p2.data.numpy())

        # Test without weight decay - should be identical
        p3 = Parameter(Tensor([1.0, 2.0]), requires_grad=True)
        p4 = Parameter(Tensor([1.0, 2.0]), requires_grad=True)

        p3._data._grad = Tensor([0.1, 0.2])
        p4._data._grad = Tensor([0.1, 0.2])

        optimizer_adam2 = Adam([p3], lr=0.1, weight_decay=0.0)
        optimizer_adamw2 = AdamW([p4], lr=0.1, weight_decay=0.0)

        optimizer_adam2.step()
        optimizer_adamw2.step()

        # Without weight decay, Adam and AdamW should be identical
        np.testing.assert_allclose(p3.data.numpy(), p4.data.numpy())
