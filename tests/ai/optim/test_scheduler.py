"""Tests for learning rate schedulers."""

import pytest

from titan_ai.nn.parameter import Parameter
from titan_ai.optim.adam import Adam
from titan_ai.optim.sgd import SGD
from titan_ai.optim.scheduler import CosineAnnealingLR, ExponentialLR, LRScheduler, StepLR
from titan_ai.tensor import Tensor


class DummyScheduler(LRScheduler):
    """Dummy scheduler for testing."""

    def get_lr(self):
        return [0.01]


class TestLRScheduler:
    def test_base_lr_extraction(self) -> None:
        """Test base learning rate extraction."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p], lr=0.01)

        scheduler = DummyScheduler(optimizer)
        assert scheduler.base_lrs == [0.01]

    def test_state_dict(self) -> None:
        """Test state dictionary save/load."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p], lr=0.01)

        scheduler = DummyScheduler(optimizer)
        state = scheduler.state_dict()

        assert "last_epoch" in state
        assert "base_lrs" in state

        new_scheduler = DummyScheduler(optimizer)
        new_scheduler.load_state_dict(state)
        assert new_scheduler.last_epoch == scheduler.last_epoch
        assert new_scheduler.base_lrs == scheduler.base_lrs


class TestStepLR:
    def test_step_lr(self) -> None:
        """Test StepLR behavior."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p], lr=1.0)

        scheduler = StepLR(optimizer, step_size=3, gamma=0.1)

        # Before any steps, lr should be 1.0
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 0: lr = 1.0
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 1: lr = 1.0
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 2: lr = 1.0
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 3: lr = 0.1 (first decay)
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 0.1

        # Step 6: lr = 0.01 (second decay)
        scheduler.step()
        scheduler.step()
        scheduler.step()
        assert abs(optimizer.param_groups[0]["lr"] - 0.01) < 1e-10

    def test_step_lr_invalid_step_size(self) -> None:
        """Test invalid step size."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p])

        with pytest.raises(ValueError, match="Step size must be positive"):
            StepLR(optimizer, step_size=0)

    def test_step_lr_invalid_gamma(self) -> None:
        """Test invalid gamma."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p])

        with pytest.raises(ValueError, match="Gamma must be non-negative"):
            StepLR(optimizer, step_size=10, gamma=-0.1)


class TestExponentialLR:
    def test_exponential_lr(self) -> None:
        """Test ExponentialLR behavior."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p], lr=1.0)

        scheduler = ExponentialLR(optimizer, gamma=0.5)

        # Before any steps, lr should be 1.0
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 0: lr = 1.0 * 0.5^0 = 1.0
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 1: lr = 1.0 * 0.5^1 = 0.5
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 0.5

        # Step 2: lr = 1.0 * 0.5^2 = 0.25
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 0.25

    def test_exponential_lr_invalid_gamma(self) -> None:
        """Test invalid gamma."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p])

        with pytest.raises(ValueError, match="Gamma must be non-negative"):
            ExponentialLR(optimizer, gamma=-0.1)


class TestCosineAnnealingLR:
    def test_cosine_annealing_lr(self) -> None:
        """Test CosineAnnealingLR behavior."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p], lr=1.0)

        scheduler = CosineAnnealingLR(optimizer, T_max=10, eta_min=0.0)

        # Before any steps, lr should be 1.0
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 0: lr = eta_min + (base - eta_min) * (1 + cos(0)) / 2
        #          = 0 + (1 - 0) * (1 + 1) / 2 = 1.0
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == 1.0

        # Step 5: lr should be minimum (cos(pi/2) = 0)
        scheduler.step()
        scheduler.step()
        scheduler.step()
        scheduler.step()
        scheduler.step()
        # After 6 total steps (last_epoch = 5), lr = (1 + cos(5 * pi / 10)) / 2 = (1 + 0) / 2 = 0.5
        assert abs(optimizer.param_groups[0]["lr"] - 0.5) < 1e-6

        # Step 10: lr should be back to maximum (cos(pi) = -1)
        scheduler.step()
        scheduler.step()
        scheduler.step()
        scheduler.step()
        scheduler.step()
        # After 11 total steps (last_epoch = 10), lr = (1 + cos(pi)) / 2 = (1 - 1) / 2 = 0.0
        assert abs(optimizer.param_groups[0]["lr"] - 0.0) < 1e-6

    def test_cosine_annealing_lr_beyond_tmax(self) -> None:
        """Test CosineAnnealingLR beyond T_max."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p], lr=1.0)

        scheduler = CosineAnnealingLR(optimizer, T_max=5, eta_min=0.0)

        # Step beyond T_max
        for _ in range(10):
            scheduler.step()

        # Should be at eta_min
        assert optimizer.param_groups[0]["lr"] == 0.0

    def test_cosine_annealing_lr_invalid_tmax(self) -> None:
        """Test invalid T_max."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p])

        with pytest.raises(ValueError, match="T_max must be positive"):
            CosineAnnealingLR(optimizer, T_max=0)

    def test_cosine_annealing_lr_invalid_eta_min(self) -> None:
        """Test invalid eta_min."""
        p = Parameter(Tensor([1.0, 2.0]))
        optimizer = SGD([p])

        with pytest.raises(ValueError, match="eta_min must be non-negative"):
            CosineAnnealingLR(optimizer, T_max=10, eta_min=-0.1)
