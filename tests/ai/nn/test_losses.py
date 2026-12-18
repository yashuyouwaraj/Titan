"""Tests for loss functions."""

import numpy as np
import pytest

from titan_ai.nn.losses.functional import (
    binary_cross_entropy_loss,
    cross_entropy_loss,
    mse_loss,
)
from titan_ai.tensor import Tensor
from titan_ai.tensor.autograd.gradient_check import check_gradient


def _ce_reference(logits: np.ndarray, targets: np.ndarray, reduction: str = "mean"):
    """Overflow-free cross entropy reference over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    single_sample = logits.ndim == 1
    if single_sample:
        logits = logits[np.newaxis, :]
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    per_sample = -log_probs[np.arange(len(targets)), targets]
    if reduction == "mean":
        return float(per_sample.mean())
    if reduction == "sum":
        return float(per_sample.sum())
    return float(per_sample[0]) if single_sample else per_sample


class TestMSELoss:
    """Test Mean Squared Error loss."""

    def test_mse_loss_mean(self) -> None:
        """Test MSE loss with mean reduction."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])
        loss = mse_loss(prediction, target, reduction="mean")
        np.testing.assert_allclose(loss.numpy(), [0.25])

    def test_mse_loss_sum(self) -> None:
        """Test MSE loss with sum reduction."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])
        loss = mse_loss(prediction, target, reduction="sum")
        np.testing.assert_allclose(loss.numpy(), [0.75])

    def test_mse_loss_none(self) -> None:
        """Test MSE loss with no reduction keeps the input shape."""
        prediction = Tensor([1.0, 2.0, 3.0])
        target = Tensor([1.5, 2.5, 3.5])
        loss = mse_loss(prediction, target, reduction="none")
        assert loss.shape == (3,)
        np.testing.assert_allclose(loss.numpy(), [0.25, 0.25, 0.25])

    def test_mse_loss_matrix_input(self) -> None:
        """Test MSE over batched 2D predictions."""
        prediction = Tensor([[1.0, 2.0], [3.0, 4.0]])
        target = Tensor([[0.0, 2.0], [3.0, 6.0]])
        loss = mse_loss(prediction, target)
        np.testing.assert_allclose(loss.numpy(), [(1.0 + 4.0) / 4.0])

    def test_mse_loss_scalar_result_is_zero_dimensional(self) -> None:
        """Test reduced MSE returns a 0-d tensor."""
        loss = mse_loss(Tensor([1.0]), Tensor([2.0]))
        assert loss.shape == ()
        assert loss.ndim == 0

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

    def test_mse_loss_gradient_matches_formula(self) -> None:
        """Test MSE gradient equals 2 * (prediction - target) / N."""
        p = np.array([1.0, 2.0, 3.0, 4.0])
        t = np.array([1.5, 2.5, 3.5, 4.5])
        prediction = Tensor(p, requires_grad=True)
        loss = mse_loss(prediction, Tensor(t))
        loss.backward()
        expected = 2.0 * (p - t) / p.size
        np.testing.assert_allclose(prediction.grad.numpy(), expected, atol=1e-12)

    def test_mse_loss_gradient_matches_numerical_gradient(self) -> None:
        """Test MSE gradient against central differences."""
        target = Tensor([1.5, 2.5, 3.5, 4.5])

        def evaluate(t: Tensor) -> Tensor:
            return mse_loss(t, target)

        prediction = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        assert check_gradient(evaluate, prediction, atol=1e-7, rtol=1e-6)


class TestBinaryCrossEntropyLoss:
    """Test Binary Cross Entropy loss."""

    def test_bce_loss_mean(self) -> None:
        """Test BCE loss with mean reduction."""
        prediction = Tensor([0.5, 0.5, 0.5])
        target = Tensor([1.0, 0.0, 1.0])
        loss = binary_cross_entropy_loss(prediction, target, reduction="mean")
        expected = -np.log(0.5)
        np.testing.assert_allclose(loss.numpy(), [expected], atol=1e-12)

    def test_bce_loss_matches_reference(self) -> None:
        """Test BCE values against the direct NumPy formula."""
        p = np.array([0.1, 0.8, 0.35, 0.99, 0.5])
        t = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
        loss = binary_cross_entropy_loss(Tensor(p), Tensor(t))
        expected = -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
        np.testing.assert_allclose(loss.numpy(), [expected], atol=1e-12)

    def test_bce_loss_sum_and_none(self) -> None:
        """Test BCE sum reduction equals the unreduced element sum."""
        p = np.array([0.1, 0.8, 0.35])
        t = np.array([1.0, 0.0, 1.0])
        unreduced = binary_cross_entropy_loss(Tensor(p), Tensor(t), reduction="none")
        assert unreduced.shape == (3,)
        summed = binary_cross_entropy_loss(Tensor(p), Tensor(t), reduction="sum")
        np.testing.assert_allclose(summed.numpy(), [unreduced.numpy().sum()], atol=1e-12)

    def test_bce_loss_soft_targets(self) -> None:
        """Test BCE accepts soft targets in [0, 1]."""
        p = np.array([0.4, 0.7])
        t = np.array([0.25, 0.9])
        loss = binary_cross_entropy_loss(Tensor(p), Tensor(t))
        expected = -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
        np.testing.assert_allclose(loss.numpy(), [expected], atol=1e-12)

    def test_bce_loss_invalid_reduction(self) -> None:
        """Test BCE rejects invalid reduction modes."""
        with pytest.raises(ValueError, match="Invalid reduction mode"):
            binary_cross_entropy_loss(Tensor([0.5]), Tensor([1.0]), reduction="bad")

    def test_bce_loss_shape_mismatch(self) -> None:
        """Test BCE rejects mismatched shapes."""
        with pytest.raises(ValueError, match="shapes must match"):
            binary_cross_entropy_loss(Tensor([0.5, 0.6]), Tensor([1.0]))

    def test_bce_loss_rejects_probability_out_of_range(self) -> None:
        """Test BCE rejects predictions outside [0, 1]."""
        with pytest.raises(ValueError, match="probabilities in \\[0, 1\\]"):
            binary_cross_entropy_loss(Tensor([1.5]), Tensor([1.0]))

    def test_bce_loss_rejects_target_out_of_range(self) -> None:
        """Test BCE rejects targets outside [0, 1]."""
        with pytest.raises(ValueError, match="targets must lie"):
            binary_cross_entropy_loss(Tensor([0.5]), Tensor([2.0]))

    def test_bce_loss_boundary_is_infinite(self) -> None:
        """Test BCE boundary behavior at probabilities exactly 0 and 1.

        Boundary inputs follow the Tensor library's IEEE convention: log(0)
        evaluates to -inf, so a contradicting boundary target yields inf.
        """
        with pytest.warns(RuntimeWarning):
            loss = binary_cross_entropy_loss(Tensor([0.0, 1.0]), Tensor([1.0, 0.0]))
        assert np.isinf(loss.numpy())

    def test_bce_loss_backward(self) -> None:
        """Test BCE backward computes prediction gradients."""
        prediction = Tensor([0.5, 0.5, 0.5], requires_grad=True)
        target = Tensor([1.0, 0.0, 1.0])
        binary_cross_entropy_loss(prediction, target).backward()
        assert prediction.grad is not None
        assert prediction.grad.shape == (3,)

    def test_bce_loss_gradient_matches_formula(self) -> None:
        """Test BCE gradient equals (-t/p + (1-t)/(1-p)) / N."""
        p = np.array([0.1, 0.8, 0.35, 0.62])
        t = np.array([1.0, 0.0, 1.0, 0.0])
        prediction = Tensor(p, requires_grad=True)
        binary_cross_entropy_loss(prediction, Tensor(t)).backward()
        expected = (-t / p + (1 - t) / (1 - p)) / p.size
        np.testing.assert_allclose(prediction.grad.numpy(), expected, atol=1e-10)

    def test_bce_loss_gradient_matches_numerical_gradient(self) -> None:
        """Test BCE gradient against central differences."""
        target = Tensor([1.0, 0.0, 1.0, 0.0])

        def evaluate(t: Tensor) -> Tensor:
            return binary_cross_entropy_loss(t, target)

        prediction = Tensor([0.3, 0.6, 0.45, 0.8], requires_grad=True)
        assert check_gradient(evaluate, prediction, atol=1e-7, rtol=1e-6)


class TestCrossEntropyLoss:
    """Test Cross Entropy loss."""

    def test_cross_entropy_loss_1d(self) -> None:
        """Test cross entropy with 1D logits against the reference."""
        logits = np.array([1.0, 2.0, 3.0])
        loss = cross_entropy_loss(Tensor(logits), Tensor([2]))
        np.testing.assert_allclose(loss.numpy(), [_ce_reference(logits, np.array([2]))], atol=1e-12)

    def test_cross_entropy_loss_1d_scalar_target(self) -> None:
        """Test cross entropy accepts a scalar target tensor."""
        logits = np.array([1.0, 2.0, 3.0])
        loss = cross_entropy_loss(Tensor(logits), Tensor(2))
        np.testing.assert_allclose(loss.numpy(), [_ce_reference(logits, np.array([2]))], atol=1e-12)

    def test_cross_entropy_loss_1d_none_is_scalar(self) -> None:
        """Test unreduced 1D cross entropy returns a scalar loss."""
        logits = np.array([1.0, 2.0, 3.0])
        loss = cross_entropy_loss(Tensor(logits), Tensor([2]), reduction="none")
        assert loss.shape == ()
        np.testing.assert_allclose(loss.numpy(), _ce_reference(logits, np.array([2])))

    def test_cross_entropy_loss_2d_mean(self) -> None:
        """Test batched cross entropy with mean reduction."""
        logits = np.array([[2.0, -1.0, 0.5], [0.1, 0.2, 3.0]])
        targets = np.array([0, 2])
        loss = cross_entropy_loss(Tensor(logits), Tensor(targets))
        np.testing.assert_allclose(loss.numpy(), [_ce_reference(logits, targets)], atol=1e-12)

    def test_cross_entropy_loss_2d_sum_and_none(self) -> None:
        """Test batched sum reduction doubles the mean and none keeps shape."""
        logits = np.array([[2.0, -1.0, 0.5], [0.1, 0.2, 3.0]])
        targets = np.array([0, 2])
        summed = cross_entropy_loss(Tensor(logits), Tensor(targets), reduction="sum")
        mean = cross_entropy_loss(Tensor(logits), Tensor(targets), reduction="mean")
        np.testing.assert_allclose(summed.numpy(), [2.0 * float(mean.numpy())], atol=1e-12)
        unreduced = cross_entropy_loss(Tensor(logits), Tensor(targets), reduction="none")
        assert unreduced.shape == (2,)
        np.testing.assert_allclose(unreduced.numpy(), _ce_reference(logits, targets, "none"))

    def test_cross_entropy_loss_large_logits_are_finite(self) -> None:
        """Test the max-shifted formulation avoids exp overflow."""
        logits = np.array([[1000.0, 0.0], [0.0, 1000.0]])
        targets = np.array([0, 1])
        loss = cross_entropy_loss(Tensor(logits), Tensor(targets))
        value = float(loss.numpy())
        assert np.isfinite(value)
        np.testing.assert_allclose(value, _ce_reference(logits, targets), atol=1e-9)

    def test_cross_entropy_loss_large_logits_1d(self) -> None:
        """Test stability for a single extreme sample."""
        logits = np.array([1000.0, 0.0, -1000.0])
        loss = cross_entropy_loss(Tensor(logits), Tensor([0]))
        assert np.isfinite(float(loss.numpy()))
        np.testing.assert_allclose(
            float(loss.numpy()), _ce_reference(logits, np.array([0])), atol=1e-9
        )

    def test_cross_entropy_loss_invalid_target(self) -> None:
        """Test cross entropy rejects an out-of-range target index."""
        logits = Tensor([1.0, 2.0, 3.0])
        target = Tensor([5])
        with pytest.raises(ValueError, match="out of range"):
            cross_entropy_loss(logits, target)

    def test_cross_entropy_loss_batch_target_out_of_range(self) -> None:
        """Test batched cross entropy rejects out-of-range target indices."""
        logits = Tensor([[1.0, 2.0], [1.0, 2.0]])
        target = Tensor([0, 7])
        with pytest.raises(ValueError, match="out of range"):
            cross_entropy_loss(logits, target)

    def test_cross_entropy_loss_negative_target(self) -> None:
        """Test cross entropy rejects negative target indices."""
        logits = Tensor([[1.0, 2.0], [1.0, 2.0]])
        target = Tensor([0, -1])
        with pytest.raises(ValueError, match="out of range"):
            cross_entropy_loss(logits, target)

    def test_cross_entropy_loss_non_integer_target(self) -> None:
        """Test cross entropy rejects non-integer target indices."""
        logits = Tensor([[1.0, 2.0], [1.0, 2.0]])
        target = Tensor([0.5, 1.0])
        with pytest.raises(ValueError, match="integer class indices"):
            cross_entropy_loss(logits, target)

    def test_cross_entropy_loss_target_count_mismatch(self) -> None:
        """Test batched cross entropy rejects wrong target counts."""
        logits = Tensor([[1.0, 2.0], [1.0, 2.0]])
        with pytest.raises(ValueError, match="Expected 2 target"):
            cross_entropy_loss(logits, Tensor([0]))

    def test_cross_entropy_loss_invalid_reduction(self) -> None:
        """Test cross entropy rejects invalid reduction modes."""
        with pytest.raises(ValueError, match="Invalid reduction mode"):
            cross_entropy_loss(Tensor([1.0, 2.0]), Tensor([0]), reduction="bad")

    def test_cross_entropy_loss_rejects_unsupported_ndim(self) -> None:
        """Test cross entropy rejects 3D logits."""
        logits = Tensor([[[1.0, 2.0]]])
        with pytest.raises(ValueError, match="1D or 2D"):
            cross_entropy_loss(logits, Tensor([0]))

    def test_cross_entropy_loss_backward(self) -> None:
        """Test cross entropy backward computes logits gradients."""
        logits = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        cross_entropy_loss(logits, Tensor([2])).backward()
        assert logits.grad is not None

    def test_cross_entropy_loss_gradient_matches_softmax_minus_onehot(self) -> None:
        """Test batched gradient equals (softmax - one_hot) / N."""
        logits = np.array([[2.0, -1.0, 0.5], [0.1, 0.2, 3.0]])
        targets = np.array([0, 2])
        logits_tensor = Tensor(logits, requires_grad=True)
        cross_entropy_loss(logits_tensor, Tensor(targets)).backward()
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
        expected = (probs - np.eye(3)[targets]) / len(targets)
        np.testing.assert_allclose(logits_tensor.grad.numpy(), expected, atol=1e-12)

    def test_cross_entropy_loss_gradient_matches_numerical_gradient(self) -> None:
        """Test cross entropy gradient against central differences."""
        target = Tensor([0, 1])

        def evaluate(t: Tensor) -> Tensor:
            return cross_entropy_loss(t.reshape((2, 2)), target)

        logits = Tensor([0.4, -0.2, 1.1, -0.7], requires_grad=True)
        assert check_gradient(evaluate, logits, atol=1e-7, rtol=1e-6)
