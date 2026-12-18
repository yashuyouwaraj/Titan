"""Functional loss functions."""

from typing import TYPE_CHECKING

import numpy as np

from titan_ai.tensor.dtypes.dtypes import Dtype

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor

_REDUCTIONS = ("none", "mean", "sum")


def _validate_reduction(reduction: str) -> None:
    if reduction not in _REDUCTIONS:
        raise ValueError(f"Invalid reduction mode: {reduction}")


def _target_indices(target: "Tensor", expected_count: int, num_classes: int) -> np.ndarray:
    """Validate and normalize class-index targets to a 1-D integer array.

    Accepts a Tensor containing class indices. Scalar (0-d) and length-1
    targets are accepted for single-sample logits.
    """
    indices = np.asarray(target.numpy())
    if indices.dtype == np.bool_:
        raise ValueError("Cross entropy targets must be class indices, not booleans.")
    if indices.dtype.kind == "f":
        if not np.all(np.isfinite(indices)) or not np.all(indices == np.floor(indices)):
            raise ValueError("Cross entropy targets must be integer class indices.")
        indices = indices.astype(np.int64)
    flattened = indices.reshape(-1)
    if flattened.size != expected_count:
        raise ValueError(
            f"Expected {expected_count} target index(es) for this logits tensor, "
            f"got shape {tuple(indices.shape)}."
        )
    if flattened.size == 0:
        raise ValueError("Cross entropy targets must not be empty.")
    if np.any(flattened < 0) or np.any(flattened >= num_classes):
        raise ValueError(
            f"Target index out of range for {num_classes} classes; "
            f"got indices {flattened.tolist()}."
        )
    return flattened.astype(np.int64)


def _mask_dtype(logits: "Tensor") -> Dtype:
    """Pick the one-hot mask dtype that matches floating-point logits."""
    if logits.dtype == Dtype.float32:
        return Dtype.float32
    return Dtype.float64


def mse_loss(prediction: "Tensor", target: "Tensor", reduction: str = "mean") -> "Tensor":
    """Compute mean squared error loss.

    Loss = mean((prediction - target)^2) or sum(...), depending on reduction.

    Args:
        prediction: Predicted values.
        target: Ground truth values.
        reduction: Reduction mode: "none", "mean", or "sum". Default: "mean".

    Returns:
        Loss tensor. If reduction is "none", returns the unreduced
        element-wise squared errors with the input shape.

    Raises:
        ValueError: If reduction mode is invalid or shapes are incompatible.
    """
    from titan_ai.tensor.operations.arithmetic import subtract
    from titan_ai.tensor.operations.reductions import reduce_mean, reduce_sum

    _validate_reduction(reduction)

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match: {prediction.shape} vs {target.shape}"
        )

    diff = subtract(prediction, target)
    squared = diff * diff

    if reduction == "none":
        return squared
    if reduction == "mean":
        return reduce_mean(squared)
    return reduce_sum(squared)


def binary_cross_entropy_loss(
    prediction: "Tensor", target: "Tensor", reduction: str = "mean"
) -> "Tensor":
    """Compute binary cross entropy loss over predicted probabilities.

    Loss = -mean(y * log(p) + (1 - y) * log(1 - p))

    Args:
        prediction: Predicted probabilities in the closed interval [0, 1].
            Inputs are probabilities, not logits.
        target: Ground truth labels. Values must lie in [0, 1]; hard 0/1
            labels and soft targets are both accepted.
        reduction: Reduction mode: "none", "mean", or "sum". Default: "mean".

    Returns:
        Loss tensor. If reduction is "none", returns the unreduced
        element-wise losses with the input shape.

    Raises:
        ValueError: If reduction mode is invalid, shapes are incompatible, or
            predictions/targets fall outside [0, 1].

    Note:
        Boundary behavior follows the Tensor library's IEEE convention:
        ``log(0)`` evaluates to ``-inf`` and the loss becomes ``inf`` when a
        prediction is exactly 0 or 1 while the target contradicts it. No
        clipping is applied because clipping would detach predictions from
        the Autograd graph. Gradients are exact for predictions strictly
        inside (0, 1).
    """
    from titan_ai.tensor.core.tensor import Tensor
    from titan_ai.tensor.operations.arithmetic import add, multiply, negate, subtract
    from titan_ai.tensor.operations.math import log
    from titan_ai.tensor.operations.reductions import reduce_mean, reduce_sum

    _validate_reduction(reduction)

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match: {prediction.shape} vs {target.shape}"
        )

    probabilities = prediction.numpy()
    labels = target.numpy()
    if not np.all((probabilities >= 0.0) & (probabilities <= 1.0)):
        raise ValueError(
            "Binary cross entropy predictions must be probabilities in [0, 1]; "
            "pass sigmoid outputs, not logits."
        )
    if not np.all((labels >= 0.0) & (labels <= 1.0)):
        raise ValueError("Binary cross entropy targets must lie in [0, 1].")

    ones = Tensor.ones(prediction.shape, dtype=prediction.dtype, device=prediction.device)
    log_p = log(prediction)
    log_1_minus_p = log(subtract(ones, prediction))
    term1 = multiply(target, log_p)
    term2 = multiply(subtract(ones, target), log_1_minus_p)
    bce = negate(add(term1, term2))

    if reduction == "none":
        return bce
    if reduction == "mean":
        return reduce_mean(bce)
    return reduce_sum(bce)


def cross_entropy_loss(logits: "Tensor", target: "Tensor", reduction: str = "mean") -> "Tensor":
    """Compute multiclass cross entropy loss from logits.

    Uses the max-shifted log-softmax formulation for numerical stability:
    ``log_softmax = (logits - max(logits)) - log(sum(exp(logits - max(logits))))``.
    Subtracting the row maximum keeps ``exp`` bounded by 1, so arbitrarily
    large logits do not overflow. The shift is a detached constant because
    log-softmax is invariant to it; gradients therefore flow only through
    the exact softmax path.

    Args:
        logits: Unnormalized log-probabilities, shape (C,) or (N, C).
        target: Class indices, shape (), (1,), (N,). Not one-hot encoded.
        reduction: Reduction mode: "none", "mean", or "sum". Default: "mean".

    Returns:
        Loss tensor. With reduction "none", returns one loss per sample:
        a 0-d tensor for (C,) logits and a shape (N,) tensor for (N, C)
        logits.

    Raises:
        ValueError: If reduction mode is invalid, logits are not 1D/2D,
            target indices do not match the batch size, or target indices
            fall outside the class range.
    """
    from titan_ai.tensor.core.tensor import Tensor
    from titan_ai.tensor.operations.arithmetic import negate, subtract
    from titan_ai.tensor.operations.math import exp, log
    from titan_ai.tensor.operations.reductions import reduce_max, reduce_mean, reduce_sum

    _validate_reduction(reduction)

    if logits.ndim not in (1, 2):
        raise ValueError(f"Logits must be 1D or 2D, got {logits.ndim}D")

    if logits.ndim == 1:
        num_classes = logits.shape[0]
        sample_count = 1
        indices = _target_indices(target, expected_count=1, num_classes=num_classes)
    else:
        batch_size, num_classes = logits.shape
        sample_count = batch_size
        indices = _target_indices(target, expected_count=batch_size, num_classes=num_classes)

    # Numerically stable log-softmax along the class axis (last axis).
    max_values = reduce_max(logits, axis=-1, keepdims=True).numpy()
    shift = Tensor(max_values, dtype=_mask_dtype(logits), requires_grad=False)
    shifted = subtract(logits, shift)
    log_sum_exp = log(reduce_sum(exp(shifted), axis=-1, keepdims=True))
    log_softmax = subtract(shifted, log_sum_exp)

    # One-hot masking keeps the target gather inside the Autograd graph.
    one_hot = np.zeros(logits.shape, dtype=np.float64)
    if logits.ndim == 1:
        one_hot[indices[0]] = 1.0
    else:
        one_hot[np.arange(sample_count), indices] = 1.0
    mask = Tensor(one_hot, dtype=_mask_dtype(logits), requires_grad=False)

    masked = log_softmax * mask
    if logits.ndim == 1:
        per_sample = negate(reduce_sum(masked))
    else:
        per_sample = negate(reduce_sum(masked, axis=-1))

    if reduction == "none":
        return per_sample
    if reduction == "mean":
        return reduce_mean(per_sample)
    return reduce_sum(per_sample)
