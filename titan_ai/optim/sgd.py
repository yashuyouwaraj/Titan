"""Stochastic Gradient Descent (SGD) optimizer with momentum and weight decay."""

from typing import TYPE_CHECKING

from titan_ai.optim.optimizer import Optimizer

if TYPE_CHECKING:
    from titan_ai.nn.parameter import Parameter


class SGD(Optimizer):
    """Implements stochastic gradient descent (optionally with momentum).

    Plain SGD update:
        theta = theta - lr * grad

    Momentum update:
        v = momentum * v + grad
        theta = theta - lr * v

    Nesterov momentum:
        v = momentum * v + grad(theta - lr * momentum * v)
        theta = theta - lr * v

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 1e-3).
        momentum: Momentum factor (default: 0). Must be >= 0.
        dampening: Dampening for momentum (default: 0).
        weight_decay: L2 penalty (default: 0).
        nesterov: Enables Nesterov momentum (default: False).

    Example:
        >>> optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
        >>> optimizer.zero_grad()
        >>> loss.backward()
        >>> optimizer.step()
    """

    def __init__(
        self,
        params: "Iterable[Parameter] | dict[str, any]",
        lr: float = 1e-3,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if dampening < 0.0:
            raise ValueError(f"Invalid dampening value: {dampening}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires momentum > 0 and dampening == 0")

        super().__init__(params, lr)
        self.defaults.update(
            {
                "momentum": momentum,
                "dampening": dampening,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
            }
        )

    def step(self) -> None:
        """Perform a single optimization step."""
        import numpy as np

        for group in self.param_groups:
            lr = group.get("lr", self.defaults["lr"])
            momentum = group.get("momentum", self.defaults["momentum"])
            dampening = group.get("dampening", self.defaults["dampening"])
            weight_decay = group.get("weight_decay", self.defaults["weight_decay"])
            nesterov = group.get("nesterov", self.defaults["nesterov"])

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                state = self._get_param_state(param)

                # Get numpy arrays
                grad_numpy = grad.numpy()
                param_numpy = param.data.numpy()

                # Apply weight decay (L2 penalty)
                if weight_decay != 0:
                    grad_numpy = grad_numpy + weight_decay * param_numpy

                # Momentum update
                if momentum != 0:
                    if "momentum_buffer" not in state:
                        # Initialize momentum buffer with zeros
                        state["momentum_buffer"] = np.zeros_like(grad_numpy)

                    buf = state["momentum_buffer"]

                    # v = dampening * v + (1 - dampening) * grad
                    buf = dampening * buf + (1.0 - dampening) * grad_numpy
                    state["momentum_buffer"] = buf

                    if nesterov:
                        # Nesterov: look ahead
                        grad_numpy = grad_numpy + momentum * param_numpy
                    else:
                        grad_numpy = buf
                else:
                    # No momentum, use gradient directly
                    pass

                # Parameter update: theta = theta - lr * grad
                param_numpy -= lr * grad_numpy
                param._data._backend._array = param_numpy
