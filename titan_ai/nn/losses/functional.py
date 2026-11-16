"""Functional loss functions."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


def mse_loss(prediction: "Tensor", target: "Tensor", reduction: str = "mean") -> "Tensor":
    """Compute mean squared error loss.

    Loss = mean((prediction - target)^2) or sum(...), depending on reduction.

    Args:
        prediction: Predicted values.
        target: Ground truth values.
        reduction: Reduction mode: "none", "mean", or "sum". Default: "mean".

    Returns:
        Loss tensor. If reduction is "none", returns unreduced loss tensor.

    Raises:
        ValueError: If reduction mode is invalid or shapes are incompatible.
    """
    from titan_ai.tensor.operations.arithmetic import subtract
    from titan_ai.tensor.operations.reductions import reduce_mean, reduce_sum

    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Invalid reduction mode: {reduction}")

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match: {prediction.shape} vs {target.shape}"
        )

    diff = subtract(prediction, target)
    squared = diff * diff

    if reduction == "none":
        return squared
    elif reduction == "mean":
        return reduce_mean(squared)
    else:  # "sum"
        return reduce_sum(squared)


def binary_cross_entropy_loss(
    prediction: "Tensor", target: "Tensor", reduction: str = "mean"
) -> "Tensor":
    """Compute binary cross entropy loss.

    Loss = -mean(y * log(p) + (1-y) * log(1-p))

    Args:
        prediction: Predicted probabilities (should be in range [0, 1]).
        target: Ground truth binary labels (0 or 1).
        reduction: Reduction mode: "none", "mean", or "sum". Default: "mean".

    Returns:
        Loss tensor. If reduction is "none", returns unreduced loss tensor.

    Raises:
        ValueError: If reduction mode is invalid or shapes are incompatible.

    Note:
        This implementation does not include numerical stability clipping.
        Ensure predictions are in valid range to avoid log(0).
    """
    from titan_ai.tensor.core.tensor import Tensor
    from titan_ai.tensor.operations.arithmetic import add, multiply, negate, subtract
    from titan_ai.tensor.operations.math import log
    from titan_ai.tensor.operations.reductions import reduce_mean, reduce_sum

    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Invalid reduction mode: {reduction}")

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match: {prediction.shape} vs {target.shape}"
        )

    # BCE = -(y * log(p) + (1-y) * log(1-p))
    log_p = log(prediction)
    ones = Tensor.ones(prediction.shape, dtype=prediction.dtype, device=prediction.device)
    log_1_minus_p = log(subtract(ones, prediction))
    term1 = multiply(target, log_p)
    term2 = multiply(subtract(ones, target), log_1_minus_p)
    bce = negate(add(term1, term2))

    if reduction == "none":
        return bce
    elif reduction == "mean":
        return reduce_mean(bce)
    else:  # "sum"
        return reduce_sum(bce)


def cross_entropy_loss(
    logits: "Tensor", target: "Tensor", reduction: str = "mean"
) -> "Tensor":
    """Compute multiclass cross entropy loss.

    Uses log-softmax formulation for numerical stability:
    Loss = -log(softmax(logits)[target])

    Args:
        logits: Unnormalized log-probabilities, shape (N, C) or (C,).
        target: Class indices, shape (N,) or (C,) or scalar.
        reduction: Reduction mode: "none", "mean", or "sum". Default: "mean".

    Returns:
        Loss tensor. If reduction is "none", returns unreduced loss tensor.

    Raises:
        ValueError: If reduction mode is invalid or shapes are incompatible.

    Note:
        This implementation expects logits as input (not probabilities).
        Target should be class indices, not one-hot encoded.
    """
    from titan_ai.tensor.core.tensor import Tensor
    from titan_ai.tensor.operations.arithmetic import negate, subtract
    from titan_ai.tensor.operations.math import exp, log
    from titan_ai.tensor.operations.reductions import reduce_mean, reduce_sum

    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Invalid reduction mode: {reduction}")

    # Handle different dimensionalities
    if logits.ndim == 1:
        # Single sample
        num_classes = logits.shape[0]
        target_idx = int(target.numpy()[0])
        if target_idx < 0 or target_idx >= num_classes:
            raise ValueError(f"Target index {target_idx} out of range for {num_classes} classes")

        # log_softmax = logits - log(sum(exp(logits)))
        log_sum_exp = log(reduce_sum(exp(logits)))
        log_softmax = subtract(logits, log_sum_exp)

        # Use one-hot masking to preserve autograd
        import numpy as np
        one_hot = np.zeros(num_classes)
        one_hot[target_idx] = 1.0
        one_hot_tensor = Tensor(one_hot)

        # Mask and reduce
        masked = log_softmax * one_hot_tensor
        loss = reduce_sum(masked)
        loss = negate(loss)

        if reduction == "none":
            return loss
        elif reduction == "mean":
            return loss  # Already scalar
        else:  # "sum"
            return loss  # Same as mean for single sample

    elif logits.ndim == 2:
        # Batch of samples
        if target.ndim != 1:
            raise ValueError("For 2D logits, target must be 1D")
        if logits.shape[0] != target.shape[0]:
            raise ValueError(
                f"Batch size mismatch: {logits.shape[0]} vs {target.shape[0]}"
            )

        batch_size, num_classes = logits.shape

        # log_softmax along class dimension
        log_sum_exp = log(reduce_sum(exp(logits), axis=1, keepdims=True))
        log_softmax = subtract(logits, log_sum_exp)

        # Gather the log probabilities for the target classes using one-hot masking
        import numpy as np

        target_indices = target.numpy()
        one_hot = np.zeros((batch_size, num_classes))
        one_hot[np.arange(batch_size), target_indices] = 1.0
        one_hot_tensor = Tensor(one_hot)

        # Mask and reduce
        masked = log_softmax * one_hot_tensor
        losses = reduce_sum(masked, axis=1)
        loss_tensor = negate(losses)

        if reduction == "none":
            return loss_tensor
        elif reduction == "mean":
            # Return scalar for mean reduction
            return reduce_mean(loss_tensor)
        else:  # "sum"
            # Return scalar for sum reduction
            return reduce_sum(loss_tensor)

    else:
        raise ValueError(f"Logits must be 1D or 2D, got {logits.ndim}D")
