"""Weight initialization utilities for neural network parameters."""

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


def calculate_fan_in_fan_out(shape: tuple[int, ...]) -> tuple[int, int]:
    """Calculate fan-in and fan-out for a given tensor shape.

    For linear-layer weight tensors (2D, shape ``(out_features, in_features)``):

    - fan_in = in_features (``shape[1]``)
    - fan_out = out_features (``shape[0]``)

    Args:
        shape: Tensor shape.

    Returns:
        Tuple of (fan_in, fan_out).

    Raises:
        ValueError: If the shape is not 2D. Fan statistics for convolution
            kernels and other higher-rank tensors are a later milestone.
    """
    if len(shape) != 2:
        raise ValueError(
            f"Unsupported shape for fan calculation: {shape}. "
            "Fan-in/fan-out are defined for 2D weight tensors."
        )
    return shape[1], shape[0]


def _fill(tensor: "Tensor", values: np.ndarray) -> None:
    """Overwrite backend storage in place, casting to the tensor dtype."""
    tensor._backend._array[:] = np.asarray(values, dtype=tensor._backend._array.dtype)


def constant_(tensor: "Tensor", value: float) -> None:
    """Fill tensor with a constant value.

    Args:
        tensor: Tensor to fill in place.
        value: Constant to store in every element.
    """
    _fill(tensor, np.full(tensor.shape, value))


def uniform_(tensor: "Tensor", a: float = 0.0, b: float = 1.0) -> None:
    """Fill tensor with values drawn from a uniform distribution U(a, b).

    Args:
        tensor: Tensor to fill in place.
        a: Lower bound of uniform distribution.
        b: Upper bound of uniform distribution.
    """
    _fill(tensor, np.random.uniform(a, b, tensor.shape))


def normal_(tensor: "Tensor", mean: float = 0.0, std: float = 1.0) -> None:
    """Fill tensor with values drawn from a normal distribution N(mean, std).

    Args:
        tensor: Tensor to fill in place.
        mean: Mean of normal distribution.
        std: Standard deviation of normal distribution.
    """
    _fill(tensor, np.random.normal(mean, std, tensor.shape))


def zeros_(tensor: "Tensor") -> None:
    """Fill tensor with zeros.

    Args:
        tensor: Tensor to fill in place.
    """
    constant_(tensor, 0.0)


def ones_(tensor: "Tensor") -> None:
    """Fill tensor with ones.

    Args:
        tensor: Tensor to fill in place.
    """
    constant_(tensor, 1.0)


def _nonlinearity_gain(nonlinearity: str, a: float) -> float:
    """Return the recommended gain for a nonlinearity (PyTorch-compatible)."""
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        return math.sqrt(2.0 / (1.0 + a**2))
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "sigmoid":
        return 1.0
    raise ValueError(f"Unsupported nonlinearity for gain calculation: {nonlinearity!r}")


def _resolve_fan(tensor: "Tensor", mode: str) -> int:
    """Return the fan selected by ``mode`` ('fan_in' or 'fan_out')."""
    fan_in, fan_out = calculate_fan_in_fan_out(tensor.shape)
    if mode == "fan_in":
        return fan_in
    if mode == "fan_out":
        return fan_out
    raise ValueError(f"Unsupported fan mode: {mode!r}. Use 'fan_in' or 'fan_out'.")


def xavier_uniform_(tensor: "Tensor", gain: float = 1.0) -> None:
    """Fill tensor with values from Xavier (Glorot) uniform initialization.

    Values are drawn from U(-a, a) where::

        a = gain * sqrt(6 / (fan_in + fan_out))

    Args:
        tensor: Tensor to fill in place.
        gain: Optional scaling factor.
    """
    fan_in, fan_out = calculate_fan_in_fan_out(tensor.shape)
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))
    uniform_(tensor, -a, a)


def xavier_normal_(tensor: "Tensor", gain: float = 1.0) -> None:
    """Fill tensor with values from Xavier (Glorot) normal initialization.

    Values are drawn from N(0, std) where::

        std = gain * sqrt(2 / (fan_in + fan_out))

    Args:
        tensor: Tensor to fill in place.
        gain: Optional scaling factor.
    """
    fan_in, fan_out = calculate_fan_in_fan_out(tensor.shape)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    normal_(tensor, 0.0, std)


def kaiming_uniform_(
    tensor: "Tensor",
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "relu",
) -> None:
    """Fill tensor with values from Kaiming (He) uniform initialization.

    Values are drawn from U(-bound, bound) where, with ``gain`` the
    nonlinearity's recommended gain::

        std = gain / sqrt(fan)
        bound = sqrt(3) * std

    Args:
        tensor: Tensor to fill in place.
        a: The negative slope of the rectifier used after this layer.
        mode: Either "fan_in" (default) or "fan_out".
        nonlinearity: Nonlinearity function: "relu", "leaky_relu", "sigmoid", "tanh".
    """
    gain = _nonlinearity_gain(nonlinearity, a)
    fan = _resolve_fan(tensor, mode)
    bound = math.sqrt(3.0) * gain / math.sqrt(fan)
    uniform_(tensor, -bound, bound)


def kaiming_normal_(
    tensor: "Tensor",
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "relu",
) -> None:
    """Fill tensor with values from Kaiming (He) normal initialization.

    Values are drawn from N(0, std) where, with ``gain`` the nonlinearity's
    recommended gain::

        std = gain / sqrt(fan)

    Args:
        tensor: Tensor to fill in place.
        a: The negative slope of the rectifier used after this layer.
        mode: Either "fan_in" (default) or "fan_out".
        nonlinearity: Nonlinearity function: "relu", "leaky_relu", "sigmoid", "tanh".
    """
    gain = _nonlinearity_gain(nonlinearity, a)
    fan = _resolve_fan(tensor, mode)
    std = gain / math.sqrt(fan)
    normal_(tensor, 0.0, std)
