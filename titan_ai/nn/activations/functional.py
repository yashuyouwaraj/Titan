"""Functional activation functions."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


def relu(x: "Tensor") -> "Tensor":
    """Apply Rectified Linear Unit (ReLU) activation: max(0, x).

    Args:
        x: Input tensor.

    Returns:
        Output tensor with ReLU applied.

    Note:
        At x = 0, the subgradient is 0 (right derivative).
    """
    # ReLU = max(0, x) - implement using element-wise comparison
    # Since we don't have element-wise max, use abs and arithmetic
    # max(0, x) = (x + |x|) / 2
    from titan_ai.tensor.operations.arithmetic import add, true_divide
    from titan_ai.tensor.operations.math import abs_values

    return true_divide(add(x, abs_values(x)), 2.0)


def sigmoid(x: "Tensor") -> "Tensor":
    """Apply sigmoid activation: 1 / (1 + exp(-x)).

    Args:
        x: Input tensor.

    Returns:
        Output tensor with sigmoid applied.
    """
    from titan_ai.tensor.core.tensor import Tensor
    from titan_ai.tensor.operations.arithmetic import add, negate
    from titan_ai.tensor.operations.math import exp

    # sigmoid = 1 / (1 + exp(-x))
    neg_x = negate(x)
    exp_neg_x = exp(neg_x)
    ones = exp_neg_x._backend.ones(exp_neg_x.shape, exp_neg_x.dtype, exp_neg_x.device)
    ones_tensor = Tensor._from_backend(ones, requires_grad=False)
    denom = add(ones_tensor, exp_neg_x)
    return ones_tensor / denom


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

    Uses the tanh approximation:
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

    Args:
        x: Input tensor.

    Returns:
        Output tensor with GELU applied.
    """
    import math

    from titan_ai.tensor.core.tensor import Tensor
    from titan_ai.tensor.operations.arithmetic import add, multiply, true_divide
    from titan_ai.tensor.operations.math import tanh as tanh_op

    # GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
    coeff = 0.044715

    x_cubed = multiply(x, multiply(x, x))
    x_plus_cubed = add(x, multiply(x_cubed, coeff))
    tanh_arg = multiply(x_plus_cubed, sqrt_2_over_pi)
    tanh_result = tanh_op(tanh_arg)
    ones = tanh_result._backend.ones(tanh_result.shape, tanh_result.dtype, tanh_result.device)
    ones_tensor = Tensor._from_backend(ones, requires_grad=False)
    result = multiply(x, add(ones_tensor, tanh_result))
    return true_divide(result, 2.0)
