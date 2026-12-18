"""Tests for Optimizer base class."""

import pytest

from titan_ai.nn.parameter import Parameter
from titan_ai.optim.optimizer import Optimizer
from titan_ai.tensor import Tensor


class DummyOptimizer(Optimizer):
    """Dummy optimizer for testing."""

    def __init__(self, params, lr=0.01):
        super().__init__(params, lr)


class TestOptimizer:
    def test_parameter_registration(self) -> None:
        """Test parameter registration."""
        p1 = Parameter(Tensor([1.0, 2.0]))
        p2 = Parameter(Tensor([3.0, 4.0]))

        optimizer = DummyOptimizer([p1, p2])
        assert len(optimizer.param_groups) == 1
        assert len(optimizer.param_groups[0]["params"]) == 2

    def test_dict_params(self) -> None:
        """Test optimizer with dict parameter groups."""
        p1 = Parameter(Tensor([1.0, 2.0]))
        p2 = Parameter(Tensor([3.0, 4.0]))

        optimizer = DummyOptimizer({"group1": [p1], "group2": [p2]})
        assert len(optimizer.param_groups) == 2

    def test_invalid_lr(self) -> None:
        """Test invalid learning rate."""
        p = Parameter(Tensor([1.0, 2.0]))

        with pytest.raises(ValueError, match="Invalid learning rate"):
            DummyOptimizer([p], lr=-0.01)

    def test_zero_grad(self) -> None:
        """Test gradient zeroing."""
        p1 = Parameter(Tensor([1.0, 2.0], requires_grad=True))
        p2 = Parameter(Tensor([3.0, 4.0], requires_grad=True))

        # Simulate gradient computation
        p1._data._grad = Tensor([0.1, 0.2])
        p2._data._grad = Tensor([0.3, 0.4])

        optimizer = DummyOptimizer([p1, p2])
        optimizer.zero_grad()

        assert p1.grad is None
        assert p2.grad is None

    def test_missing_grad_skip(self) -> None:
        """Test that parameters without gradients are skipped."""
        p1 = Parameter(Tensor([1.0, 2.0], requires_grad=True))
        p2 = Parameter(Tensor([3.0, 4.0], requires_grad=True))

        # Only p1 has gradient
        p1._data._grad = Tensor([0.1, 0.2])

        optimizer = DummyOptimizer([p1, p2])
        # Should not raise error even though p2 has no gradient
        optimizer.zero_grad()

    def test_state_dict(self) -> None:
        """Test state dictionary save/load."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = DummyOptimizer([p], lr=0.01)

        state = optimizer.state_dict()
        assert "defaults" in state
        assert "state" in state
        assert "param_groups" in state
        assert state["defaults"]["lr"] == 0.01

        # Load state
        new_optimizer = DummyOptimizer([p], lr=0.001)
        new_optimizer.load_state_dict(state)
        assert new_optimizer.defaults["lr"] == 0.01

    def test_invalid_state_dict(self) -> None:
        """Test loading invalid state dictionary."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = DummyOptimizer([p])

        with pytest.raises(ValueError, match="missing 'defaults'"):
            optimizer.load_state_dict({})

        with pytest.raises(ValueError, match="missing 'state'"):
            optimizer.load_state_dict({"defaults": {}})

        with pytest.raises(ValueError, match="missing 'param_groups'"):
            optimizer.load_state_dict({"defaults": {}, "state": {}})
