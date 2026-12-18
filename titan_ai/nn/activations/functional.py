"""Functional activation functions."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


def relu(x: "Tensor") -> "Tensor":
    """Apply Rectified Linear Unit (ReLU) activation: max(0, x).

    Implemented as ``(x + |x|) / 2`` using existing Tensor arithmetic and the
    ``abs`` math operation, so forward and backward paths stay inside Autograd.

    Args:
        x: Input tensor.

    Returns:
        Output tensor with ReLU applied.

    Note:
        Derivative convention at ``x = 0``: the symmetric subgradient ``1/2``.
        This follows from the ``abs`` subgradient convention (0 at the origin)
        combined with the central-difference estimate of ``max(0, x)``, which
        is also ``1/2`` at ``x = 0``. The convention only affects the single
        non-differentiable point.
    """
    from titan_ai.tensor.operations.arithmetic import add, true_divide
    from titan_ai.tensor.operations.math import abs_values

    return true_divide(add(x, abs_values(x)), 2.0)


def sigmoid(x: "Tensor") -> "Tensor":
    """Apply sigmoid activation: 1 / (1 + exp(-x)).

    Implemented through the numerically stable identity
    ``sigmoid(x) = 0.5 * (1 + tanh(x / 2))``. Because ``tanh`` saturates to
    ``±1`` without overflow, this form avoids the ``exp`` overflow warnings
    and denormal round-off that the direct reciprocal form produces for large
    negative inputs.

    Args:
        x: Input tensor.

    Returns:
        Output tensor with sigmoid applied.
    """
    from titan_ai.tensor.operations.arithmetic import add, true_divide
    from titan_ai.tensor.operations.math import tanh as tanh_op

    half = true_divide(x, 2.0)
    return true_divide(add(tanh_op(half), 1.0), 2.0)


def tanh(x: "Tensor") -> "Tensor":
    """Apply hyperbolic tangent activation: tanh(x).

    Args:
        x: Input tensor.

    Returns:
        Output tensor with tanh applied.
    """
    from titan_ai.tensor.operations.math import tanh as tanh_op

    return tanh_op(x)


def gelu(x: "Tensor") -> "Tensor":
    """Apply Gaussian Error Linear Unit (GELU) activation.

    Uses the tanh approximation (Hendrycks and Gimpel, 2016):

    ``GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``

    The approximation is built from existing Tensor arithmetic and the ``tanh``
    operation only. No backend constant-fill method is required: scalar
    operands are handled by the arithmetic layer, so ``1 + tanh(...)`` is
    expressed as ``add(t, 1.0)``.

    Args:
        x: Input tensor.

    Returns:
        Output tensor with GELU applied.

    Note:
        This is the approximate GELU formula, not the exact formulation
        ``x * Phi(x)`` based on the Gaussian CDF. Maximum absolute deviation
        from the exact GELU is about ``3e-4`` over the real line.
    """
    import math

    from titan_ai.tensor.operations.arithmetic import add, multiply, true_divide
    from titan_ai.tensor.operations.math import tanh as tanh_op

    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
    coeff = 0.044715

    x_cubed = multiply(x, multiply(x, x))
    inner = add(x, multiply(x_cubed, coeff))
    tanh_result = tanh_op(multiply(inner, sqrt_2_over_pi))
    scaled = multiply(x, add(tanh_result, 1.0))
    return true_divide(scaled, 2.0)
