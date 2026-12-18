"""Learning rate schedulers for Titan AI optimizers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titan_ai.optim.optimizer import Optimizer


class LRScheduler:
    """Base class for learning rate schedulers.

    Args:
        optimizer: Wrapped optimizer.
    last_epoch: The index of last epoch. Default: -1.

    Example:
        >>> scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """

    def __init__(self, optimizer: "Optimizer", last_epoch: int = -1) -> None:
        self.optimizer = optimizer
        self.last_epoch = last_epoch
        self.base_lrs = self._get_base_lrs()

    def _get_base_lrs(self) -> list[float]:
        """Get base learning rates from optimizer param groups."""
        base_lrs = []
        for group in self.optimizer.param_groups:
            base_lrs.append(group.get("lr", self.optimizer.defaults["lr"]))
        return base_lrs

    def get_lr(self) -> list[float]:
        """Compute learning rate for current epoch."""
        raise NotImplementedError

    def step(self) -> None:
        """Step the scheduler forward one epoch."""
        self.last_epoch += 1
        new_lrs = self.get_lr()

        for param_group, new_lr in zip(self.optimizer.param_groups, new_lrs, strict=True):
            param_group["lr"] = new_lr

    def state_dict(self) -> dict:
        """Return the state of the scheduler as a dictionary."""
        return {
            "last_epoch": self.last_epoch,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load a scheduler state dictionary."""
        self.last_epoch = state_dict["last_epoch"]
        self.base_lrs = state_dict["base_lrs"]


class StepLR(LRScheduler):
    """Decays the learning rate of each parameter group by gamma every step_size epochs.

    Args:
        optimizer: Wrapped optimizer.
        step_size: Period of learning rate decay.
        gamma: Multiplicative factor of learning rate decay. Default: 0.1.
        last_epoch: The index of last epoch. Default: -1.

    Example:
        >>> scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """

    def __init__(
        self,
        optimizer: "Optimizer",
        step_size: int,
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        if step_size <= 0:
            raise ValueError(f"Step size must be positive, got {step_size}")
        if gamma < 0:
            raise ValueError(f"Gamma must be non-negative, got {gamma}")

        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        """Compute learning rate for current epoch."""
        return [
            base_lr * (self.gamma ** (self.last_epoch // self.step_size))
            for base_lr in self.base_lrs
        ]


class ExponentialLR(LRScheduler):
    """Decays the learning rate of each parameter group by gamma every epoch.

    Args:
        optimizer: Wrapped optimizer.
        gamma: Multiplicative factor of learning rate decay. Default: 0.1.
        last_epoch: The index of last epoch. Default: -1.

    Example:
        >>> scheduler = ExponentialLR(optimizer, gamma=0.95)
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """

    def __init__(
        self,
        optimizer: "Optimizer",
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        if gamma < 0:
            raise ValueError(f"Gamma must be non-negative, got {gamma}")

        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        """Compute learning rate for current epoch."""
        return [base_lr * (self.gamma**self.last_epoch) for base_lr in self.base_lrs]


class CosineAnnealingLR(LRScheduler):
    """Set the learning rate using a cosine annealing schedule.

    Cosine annealing: lr_t = eta_min + (eta_max - eta_min) * (1 + cos(pi * t / T)) / 2

    Args:
        optimizer: Wrapped optimizer.
        T_max: Maximum number of iterations.
        eta_min: Minimum learning rate. Default: 0.
        last_epoch: The index of last epoch. Default: -1.

    Example:
        >>> scheduler = CosineAnnealingLR(optimizer, T_max=100)
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """

    def __init__(
        self,
        optimizer: "Optimizer",
        T_max: int,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if T_max <= 0:
            raise ValueError(f"T_max must be positive, got {T_max}")
        if eta_min < 0:
            raise ValueError(f"eta_min must be non-negative, got {eta_min}")

        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        """Compute learning rate for current epoch."""
        import math

        if self.last_epoch >= self.T_max:
            return [self.eta_min for _ in self.base_lrs]

        return [
            self.eta_min
            + (base_lr - self.eta_min) * (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
            for base_lr in self.base_lrs
        ]
