"""Adam optimizer for Titan AI neural networks."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from titan_ai.optim.optimizer import Optimizer

if TYPE_CHECKING:
    from titan_ai.nn.parameter import Parameter


class Adam(Optimizer):
    """Implements Adam algorithm.

    Adam: A Method for Stochastic Optimization (Kingma & Ba, 2015).

    First moment estimate:
        m = beta1 * m + (1 - beta1) * g

    Second moment estimate:
        v = beta2 * v + (1 - beta2) * g^2

    Bias correction:
        m_hat = m / (1 - beta1^t)
        v_hat = v / (1 - beta2^t)

    Parameter update:
        theta = theta - lr * m_hat / (sqrt(v_hat) + eps)

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 1e-3).
        betas: Coefficients for the gradient and squared-gradient running
            averages (default: (0.9, 0.999)).
        eps: Term added to denominator for numerical stability (default: 1e-8).
        weight_decay: Weight decay coefficient (default: 0).

    Example:
        >>> optimizer = Adam(model.parameters(), lr=0.001)
        >>> optimizer.zero_grad()
        >>> loss.backward()
        >>> optimizer.step()
    """

    def __init__(
        self,
        params: Iterable[Parameter] | dict[str, Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 at index 1: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        super().__init__(params, lr)
        self.defaults.update(
            {
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
            }
        )

    def step(self) -> None:
        """Perform a single optimization step."""
        import numpy as np

        for group in self.param_groups:
            lr = group.get("lr", self.defaults["lr"])
            beta1, beta2 = group.get("betas", self.defaults["betas"])
            eps = group.get("eps", self.defaults["eps"])
            weight_decay = group.get("weight_decay", self.defaults["weight_decay"])

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                state = self._get_param_state(param)

                # Initialize step counter
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1

                step = state["step"]

                # Initialize moment buffers
                if "exp_avg" not in state:
                    state["exp_avg"] = np.zeros_like(grad.numpy())
                if "exp_avg_sq" not in state:
                    state["exp_avg_sq"] = np.zeros_like(grad.numpy())

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                # Get numpy arrays
                grad_numpy = grad.numpy()
                param_numpy = param.data.numpy()

                # Apply weight decay (coupled to gradient)
                if weight_decay != 0:
                    grad_numpy = grad_numpy + weight_decay * param_numpy

                # Update first moment estimate: m = beta1 * m + (1 - beta1) * g
                exp_avg = beta1 * exp_avg + (1.0 - beta1) * grad_numpy
                state["exp_avg"] = exp_avg

                # Update second moment estimate: v = beta2 * v + (1 - beta2) * g^2
                exp_avg_sq = beta2 * exp_avg_sq + (1.0 - beta2) * (grad_numpy**2)
                state["exp_avg_sq"] = exp_avg_sq

                # Bias correction
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step

                # Bias-corrected first moment
                m_hat = exp_avg / bias_correction1

                # Bias-corrected second moment
                v_hat = exp_avg_sq / bias_correction2

                # Parameter update: theta = theta - lr * m_hat / (sqrt(v_hat) + eps)
                denom = np.sqrt(v_hat) + eps
                param_update = lr * m_hat / denom

                # In-place update
                param_numpy -= param_update
                param._data._backend._array = param_numpy


class AdamW(Adam):
    """Implements AdamW optimizer with decoupled weight decay.

    AdamW: Decoupled Weight Decay Regularization (Loshchilov & Hutter, 2019).

    The difference from Adam is that weight decay is applied to the parameters
    before computing gradients, rather than being coupled with the gradient.
    This results in a true L2 regularization rather than adaptive gradient decay.

    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 1e-3).
        betas: Coefficients for the gradient and squared-gradient running
            averages (default: (0.9, 0.999)).
        eps: Term added to denominator for numerical stability (default: 1e-8).
        weight_decay: Weight decay coefficient (default: 0.01).

    Example:
        >>> optimizer = AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        >>> optimizer.zero_grad()
        >>> loss.backward()
        >>> optimizer.step()
    """

    def __init__(
        self,
        params: Iterable[Parameter] | dict[str, Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        # AdamW uses decoupled weight decay, so pass 0 to Adam's weight_decay
        super().__init__(params, lr, betas, eps, weight_decay=0.0)
        self.defaults["weight_decay"] = weight_decay

    def step(self) -> None:
        """Perform a single optimization step with decoupled weight decay."""
        import numpy as np

        for group in self.param_groups:
            lr = group.get("lr", self.defaults["lr"])
            beta1, beta2 = group.get("betas", self.defaults["betas"])
            eps = group.get("eps", self.defaults["eps"])
            weight_decay = group.get("weight_decay", self.defaults["weight_decay"])

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                state = self._get_param_state(param)

                # Initialize step counter
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1

                step = state["step"]

                # Initialize moment buffers
                if "exp_avg" not in state:
                    state["exp_avg"] = np.zeros_like(grad.numpy())
                if "exp_avg_sq" not in state:
                    state["exp_avg_sq"] = np.zeros_like(grad.numpy())

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                # Get numpy arrays
                grad_numpy = grad.numpy()
                param_numpy = param.data.numpy()

                # Decoupled weight decay: apply to parameters directly
                if weight_decay != 0:
                    param_numpy -= lr * weight_decay * param_numpy
                    param._data._backend._array = param_numpy

                # Update first moment estimate: m = beta1 * m + (1 - beta1) * g
                exp_avg = beta1 * exp_avg + (1.0 - beta1) * grad_numpy
                state["exp_avg"] = exp_avg

                # Update second moment estimate: v = beta2 * v + (1 - beta2) * g^2
                exp_avg_sq = beta2 * exp_avg_sq + (1.0 - beta2) * (grad_numpy**2)
                state["exp_avg_sq"] = exp_avg_sq

                # Bias correction
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step

                # Bias-corrected first moment
                m_hat = exp_avg / bias_correction1

                # Bias-corrected second moment
                v_hat = exp_avg_sq / bias_correction2

                # Parameter update: theta = theta - lr * m_hat / (sqrt(v_hat) + eps)
                denom = np.sqrt(v_hat) + eps
                param_update = lr * m_hat / denom

                # In-place update
                param_numpy -= param_update
                param._data._backend._array = param_numpy
