"""Linear (fully connected) layer implementation."""

from typing import TYPE_CHECKING

from titan_ai.nn.init.initialization import kaiming_uniform_, zeros_
from titan_ai.nn.module import Module
from titan_ai.nn.parameter import Parameter

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


class Linear(Module):
    """Applies a linear transformation to the incoming data: y = xW^T + b.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        bias: If True, adds a learnable bias. Default: True.

    Shape:
        - Input: (N, in_features) or (in_features,)
        - Output: (N, out_features) or (out_features,)

    Example:
        >>> layer = Linear(10, 5)
        >>> x = Tensor([1.0, 2.0, ..., 10.0])  # shape (10,)
        >>> y = layer(x)  # shape (5,)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Initialize weight: shape (out_features, in_features)
        from titan_ai.tensor.core.tensor import Tensor

        weight_data = Tensor.empty((out_features, in_features))
        kaiming_uniform_(weight_data, nonlinearity="relu")
        self.weight = Parameter(weight_data)

        # Initialize bias if enabled
        if bias:
            bias_data = Tensor.empty(out_features)
            zeros_(bias_data)
            self.bias = Parameter(bias_data)
        else:
            self.bias = None

    def forward(self, x: "Tensor") -> "Tensor":
        """Apply linear transformation: y = xW^T + b.

        Args:
            x: Input tensor of shape (N, in_features) or (in_features,).

        Returns:
            Output tensor of shape (N, out_features) or (out_features,).

        Raises:
            ValueError: If input shape is incompatible with in_features.
        """
        from titan_ai.tensor.operations.arithmetic import add
        from titan_ai.tensor.operations.matmul import matmul

        # Handle 1D input: (in_features,) -> (1, in_features)
        if x.ndim == 1:
            if x.shape[0] != self.in_features:
                raise ValueError(
                    f"Expected input size {self.in_features}, got {x.shape[0]}"
                )
            x_reshaped = x.reshape((1, self.in_features))
            output = matmul(x_reshaped, self.weight.data.transpose())
            if self.bias is not None:
                output = add(output, self.bias.data)
            return output.reshape((self.out_features,))

        # Handle 2D input: (N, in_features)
        elif x.ndim == 2:
            if x.shape[1] != self.in_features:
                raise ValueError(
                    f"Expected input size {self.in_features}, got {x.shape[1]}"
                )
            output = matmul(x, self.weight.data.transpose())
            if self.bias is not None:
                output = add(output, self.bias.data)
            return output

        else:
            raise ValueError(f"Linear layer expects 1D or 2D input, got {x.ndim}D")

    def __repr__(self) -> str:
        bias_str = "True" if self.bias is not None else "False"
        return (
            f"Linear(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={bias_str})"
        )
