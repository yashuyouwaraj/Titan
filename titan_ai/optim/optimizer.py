"""Base optimizer class for Titan AI neural networks."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from titan_ai.nn.parameter import Parameter


class Optimizer:
    """Base class for all optimizers.

    This class provides the common interface for parameter optimization algorithms.
    Subclasses should implement the `step()` method to perform the actual parameter update.

    Args:
        params: Iterable of parameters to optimize or dict of parameter groups.
        lr: Learning rate (default: 1e-3).

    Attributes:
        defaults: Default hyperparameter values.
        state: Optimizer state dictionary (empty in base class).
        param_groups: List of parameter groups.

    Example:
        >>> optimizer = SGD(model.parameters(), lr=0.01)
        >>> optimizer.zero_grad()
        >>> loss.backward()
        >>> optimizer.step()
    """

    def __init__(
        self,
        params: Iterable["Parameter"] | dict[str, Any],
        lr: float = 1e-3,
    ) -> None:
        if not isinstance(lr, float) or lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")

        self.defaults = {"lr": lr}
        self.state: dict[int, dict[str, Any]] = {}

        if isinstance(params, dict):
            param_groups = list(params.values())
        else:
            param_groups = [params]

        self.param_groups = []
        for group in param_groups:
            self._add_param_group(group)

    def _add_param_group(self, params: Iterable["Parameter"]) -> None:
        """Add a parameter group to the optimizer."""
        group_dict = {"params": list(params), "lr": self.defaults["lr"]}
        self.param_groups.append(group_dict)

    def zero_grad(self) -> None:
        """Reset gradients of all optimized parameters to None."""
        for group in self.param_groups:
            for param in group["params"]:
                param.zero_grad()

    def step(self) -> None:
        """Perform a single optimization step.

        This method must be overridden by subclasses to implement the actual
        parameter update logic.
        """
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        """Return the state of the optimizer as a dictionary.

        Returns:
            Dictionary containing optimizer state (defaults, param_groups, and per-parameter state).
        """
        return {
            "defaults": self.defaults.copy(),
            "state": self.state.copy(),
            "param_groups": self.param_groups,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load an optimizer state dictionary.

        Args:
            state_dict: State dictionary to load.

        Raises:
            ValueError: If state_dict is invalid or incompatible.
        """
        if "defaults" not in state_dict:
            raise ValueError("State dict missing 'defaults' key")
        if "state" not in state_dict:
            raise ValueError("State dict missing 'state' key")
        if "param_groups" not in state_dict:
            raise ValueError("State dict missing 'param_groups' key")

        self.defaults = state_dict["defaults"]
        self.state = state_dict["state"]
        self.param_groups = state_dict["param_groups"]

    def _get_param_state(self, param: "Parameter") -> dict[str, Any]:
        """Get or create state for a parameter."""
        param_id = id(param)
        if param_id not in self.state:
            self.state[param_id] = {}
        return self.state[param_id]
