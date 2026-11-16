"""Weight initialization utilities for neural network parameters."""

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


def calculate_fan_in_fan_out(shape: tuple[int, ...]) -> tuple[int, int]:
    """Calculate fan-in and fan-out for a given tensor shape.

    For linear layers (2D tensors):
    - fan_in = in_features (shape[1])
    - fan_out = out_features (shape[0])

    Args:
        shape: Tensor shape.

    Returns:
        Tuple of (fan_in, fan_out).
    """
    if len(shape) == 2:
        fan_in = shape[1]
        fan_out = shape[0]
    else:
        raise ValueError(f"Unsupported shape for fan calculation: {shape}")

    return fan_in, fan_out


def uniform_(tensor: "Tensor", a: float = 0.0, b: float = 1.0) -> None:
    """Fill tensor with values drawn from a uniform distribution U(a, b).

    Args:
        tensor: Tensor to fill in-place.
        a: Lower bound of uniform distribution.
        b: Upper bound of uniform distribution.
    """
    import numpy as np

    data_np = np.random.uniform(a, b, tensor.shape)
    tensor._backend._array[:] = data_np


def normal_(tensor: "Tensor", mean: float = 0.0, std: float = 1.0) -> None:
    """Fill tensor with values drawn from a normal distribution N(mean, std).

    Args:
        tensor: Tensor to fill in-place.
        mean: Mean of normal distribution.
        std: Standard deviation of normal distribution.
    """
    import numpy as np

    data_np = np.random.normal(mean, std, tensor.shape)
    tensor._backend._array[:] = data_np


def zeros_(tensor: "Tensor") -> None:
    """Fill tensor with zeros.

    Args:
        tensor: Tensor to fill in-place.
    """
    import numpy as np

    tensor._backend._array[:] = np.zeros(tensor.shape)


def ones_(tensor: "Tensor") -> None:
    """Fill tensor with ones.

    Args:
        tensor: Tensor to fill in-place.
    """
    import numpy as np

    tensor._backend._array[:] = np.ones(tensor.shape)


def xavier_uniform_(tensor: "Tensor", gain: float = 1.0) -> None:
    """Fill tensor with values from Xavier uniform initialization.

    The values are drawn from U(-a, a) where:
    a = gain * sqrt(6 / (fan_in + fan_out))

    Args:
        tensor: Tensor to fill in-place.
        gain: Optional scaling factor.
    """
    fan_in, fan_out = calculate_fan_in_fan_out(tensor.shape)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    a = math.sqrt(3.0) * std
    uniform_(tensor, -a, a)


def xavier_normal_(tensor: "Tensor", gain: float = 1.0) -> None:
    """Fill tensor with values from Xavier normal initialization.

    The values are drawn from N(0, std) where:
    std = gain * sqrt(2 / (fan_in + fan_out))

    Args:
        tensor: Tensor to fill in-place.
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

    The values are drawn from U(-bound, bound) where:
    bound = gain * sqrt(3 / fan_mode)

    Args:
        tensor: Tensor to fill in-place.
        a: The negative slope of the rectifier used after this layer.
        mode: Either "fan_in" (default) or "fan_out".
        nonlinearity: Nonlinearity function: "relu", "leaky_relu", "sigmoid", "tanh".
    """
    fan_in, fan_out = calculate_fan_in_fan_out(tensor.shape)
    fan = fan_in if mode == "fan_in" else fan_out

    if nonlinearity == "relu":
        gain = math.sqrt(2.0)
    elif nonlinearity == "leaky_relu":
        gain = math.sqrt(2.0 / (1 + a**2))
    elif nonlinearity == "sigmoid":
        gain = 1.0
    elif nonlinearity == "tanh":
        gain = 5.0 / 3.0
    else:
        gain = 1.0

    std = gain / math.sqrt(fan)
    bound = math.sqrt(3.0) * std
    uniform_(tensor, -bound, bound)


def kaiming_normal_(
    tensor: "Tensor",
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "relu",
) -> None:
    """Fill tensor with values from Kaiming (He) normal initialization.

    The values are drawn from N(0, std) where:
    std = gain / sqrt(fan_mode)

    Args:
        tensor: Tensor to fill in-place.
        a: The negative slope of the rectifier used after this layer.
        mode: Either "fan_in" (default) or "fan_out".
        nonlinearity: Nonlinearity function: "relu", "leaky_relu", "sigmoid", "tanh".
    """
    fan_in, fan_out = calculate_fan_in_fan_out(tensor.shape)
    fan = fan_in if mode == "fan_in" else fan_out

    if nonlinearity == "relu":
        gain = math.sqrt(2.0)
    elif nonlinearity == "leaky_relu":
        gain = math.sqrt(2.0 / (1 + a**2))
    elif nonlinearity == "sigmoid":
        gain = 1.0
    elif nonlinearity == "tanh":
        gain = 5.0 / 3.0
    else:
        gain = 1.0

    std = gain / math.sqrt(fan)
    normal_(tensor, 0.0, std)
