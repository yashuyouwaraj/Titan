"""Tests for loss functions."""

import numpy as np
import pytest

from titan_ai.nn.losses.functional import (
    binary_cross_entropy_loss,
    cross_entropy_loss,
    mse_loss,
)
from titan_ai.tensor import Tensor


class TestMSELoss:
    """Test Mean Squared Error loss."""

    def test_mse_loss_mean(self) -> None:
        """Test MSE loss with mean reduction."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])

        loss = mse_loss(prediction, target, reduction="mean")

        # MSE = ((1-1.5)^2 + (2-2.5)^2 + (3-3.5)^2) / 3 = (0.25 + 0.25 + 0.25) / 3 = 0.25
        np.testing.assert_allclose(loss.numpy(), [0.25])

    def test_mse_loss_sum(self) -> None:
        """Test MSE loss with sum reduction."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])

        loss = mse_loss(prediction, target, reduction="sum")

        # Sum of squared errors = 0.25 + 0.25 + 0.25 = 0.75
        np.testing.assert_allclose(loss.numpy(), [0.75])

    def test_mse_loss_none(self) -> None:
        """Test MSE loss with no reduction."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])

        loss = mse_loss(prediction, target, reduction="none")

        np.testing.assert_allclose(loss.numpy(), [0.25, 0.25, 0.25])

    def test_mse_loss_invalid_reduction(self) -> None:
        """Test MSE loss with invalid reduction mode."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])

        with pytest.raises(ValueError, match="Invalid reduction mode"):
            mse_loss(prediction, target, reduction="invalid")

    def test_mse_loss_shape_mismatch(self) -> None:
        """Test MSE loss with shape mismatch."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5])

        with pytest.raises(ValueError, match="shapes must match"):
            mse_loss(prediction, target)

    def test_mse_loss_backward(self) -> None:
        """Test MSE loss backward."""
        prediction = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        target = Tensor([1.5, 2.5, 3.5])

        loss = mse_loss(prediction, target)
        loss.backward()

        assert prediction.grad is not None
        assert prediction.grad.shape == (3,)


class TestBinaryCrossEntropyLoss:
    """Test Binary Cross Entropy loss."""

    def test_bce_loss_mean(self) -> None:
        """Test BCE loss with mean reduction."""
        prediction = Tensor([0.5, 0.5, 0.5])
        target = Tensor([1.0, 0.0, 1.0])

        loss = binary_cross_entropy_loss(prediction, target, reduction="mean")

        # BCE = -(log(0.5) + log(0.5) + log(0.5)) / 3 = -(-0.693 * 3) / 3 = 0.693
        expected = -np.log(0.5)
        np.testing.assert_allclose(loss.numpy(), [expected], atol=1e-5)

    def test_bce_loss_none(self) -> None:
        """Test BCE loss with no reduction."""
        prediction = Tensor([0.5, 0.5, 0.5])
        target = Tensor([1.0, 0.0, 1.0])

        loss = binary_cross_entropy_loss(prediction, target, reduction="none")

        assert loss.shape == (3,)

    def test_bce_loss_backward(self) -> None:
        """Test BCE loss backward."""
        prediction = Tensor([0.5, 0.5, 0.5], requires_grad=True)
        target = Tensor([1.0, 0.0, 1.0])

        loss = binary_cross_entropy_loss(prediction, target)
        loss.backward()

        assert prediction.grad is not None


class TestCrossEntropyLoss:
    """Test Cross Entropy loss."""

    def test_cross_entropy_loss_1d(self) -> None:
        """Test cross entropy loss with 1D logits."""
        logits = Tensor([1.0, 2.0, 3.0])
        target = Tensor([2])  # Class 2

        loss = cross_entropy_loss(logits, target)

        # Should be the negative log probability of class 2
        assert loss.numpy() > 0

    def test_cross_entropy_loss_2d(self) -> None:
        """Test cross entropy loss with 2D logits."""
        logits = Tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        target = Tensor([2, 1])  # Class 2 and class 1

        loss = cross_entropy_loss(logits, target, reduction="mean")

        assert loss.numpy() > 0

    def test_cross_entropy_loss_none(self) -> None:
        """Test cross entropy loss with no reduction."""
        logits = Tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        target = Tensor([2, 1])

        loss = cross_entropy_loss(logits, target, reduction="none")

        assert loss.shape == (2,)

    def test_cross_entropy_loss_invalid_target(self) -> None:
        """Test cross entropy loss with invalid target index."""
        logits = Tensor([1.0, 2.0, 3.0])
        target = Tensor([5])  # Out of range

        with pytest.raises(ValueError, match="out of range"):
            cross_entropy_loss(logits, target)

    def test_cross_entropy_loss_backward(self) -> None:
        """Test cross entropy loss backward."""
        logits = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        target = Tensor([2])

        loss = cross_entropy_loss(logits, target)
        loss.backward()

        assert logits.grad is not None
