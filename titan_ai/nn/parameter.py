"""Parameter abstraction for trainable neural network values."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


class Parameter:
    """A trainable parameter for neural network modules.

    A Parameter wraps a Tensor that represents a learnable value (e.g., weights
    or biases). Parameters are automatically discovered by the Module system and
    participate in automatic differentiation during backward propagation.

    Args:
        data: The tensor data to wrap.
        requires_grad: Whether this parameter requires gradient computation
            (default: True).

    Note:
        Parameters are distinguished from ordinary intermediate Tensors. While
        they wrap Tensor objects, they are registered separately by the Module
        system for parameter discovery and gradient management.
    """

    def __init__(self, data: "Tensor", requires_grad: bool = True) -> None:
        self._data = data
        self._data._requires_grad = requires_grad

    @property
    def data(self) -> "Tensor":
        """Return the underlying tensor data."""
        return self._data

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the parameter tensor."""
        return self._data.shape

    @property
    def dtype(self):
        """Return the dtype of the parameter tensor."""
        return self._data.dtype

    @property
    def device(self):
        """Return the device of the parameter tensor."""
        return self._data.device

    @property
    def grad(self) -> "Tensor | None":
        """Return the accumulated gradient, or None if no gradient exists."""
        return self._data.grad

    @property
    def requires_grad(self) -> bool:
        """Return whether this parameter requires gradient computation."""
        return self._data.requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        """Enable or disable gradient tracking for this parameter."""
        self._data._requires_grad = bool(value)

    def __repr__(self) -> str:
        return (
            f"Parameter(shape={self.shape}, dtype={self.dtype}, requires_grad={self.requires_grad})"
        )

    def backward(self, grad: "Tensor | None" = None) -> None:
        """Trigger backward propagation through the computation graph."""
        self._data.backward(grad)

    def zero_grad(self) -> None:
        """Reset the gradient of this parameter to None."""
        self._data._grad = None
