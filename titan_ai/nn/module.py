"""Base Module class for neural network components."""

from collections.abc import Generator
from typing import TYPE_CHECKING

from titan_ai.nn.parameter import Parameter

if TYPE_CHECKING:
    from titan_ai.nn.module import Module


class Module:
    """Base class for all neural network modules.

    A Module represents a building block of a neural network (e.g., a layer, activation, or loss).
    It manages trainable parameters, submodules, and provides a unified interface for
    forward and backward operations.

    Attributes:
        training: Whether the module is in training mode (default: True).

    Example:
        class MyNetwork(Module):
            def __init__(self):
                super().__init__()
                self.fc1 = Linear(10, 32)
                self.fc2 = Linear(32, 5)

            def forward(self, x):
                x = self.fc1(x)
                x = relu(x)
                x = self.fc2(x)
                return x
    """

    def __init__(self) -> None:
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self._training: bool = True

    @property
    def training(self) -> bool:
        """Return whether the module is in training mode."""
        return self._training

    def train(self, mode: bool = True) -> None:
        """Set the module to training mode.

        Args:
            mode: If True, set to training mode. If False, set to evaluation mode.
        """
        self._training = mode
        for module in self._modules.values():
            module.train(mode)

    def eval(self) -> None:
        """Set the module to evaluation mode."""
        self.train(False)

    def forward(self, *args, **kwargs):
        """Forward pass of the module.

        This method must be overridden by subclasses.
        """
        raise NotImplementedError(f"{self.__class__.__name__}.forward() is not implemented")

    def __call__(self, *args, **kwargs):
        """Call the forward method."""
        return self.forward(*args, **kwargs)

    def _register_parameter(self, name: str, param: Parameter | None) -> None:
        """Register a parameter with the module.

        Args:
            name: Name of the parameter.
            param: Parameter to register, or None to remove the parameter.
        """
        if param is None:
            if name in self._parameters:
                del self._parameters[name]
        else:
            self._parameters[name] = param

    def _register_module(self, name: str, module: Module | None) -> None:
        """Register a submodule with the module.

        Args:
            name: Name of the submodule.
            module: Module to register, or None to remove the submodule.
        """
        if module is None:
            if name in self._modules:
                del self._modules[name]
        else:
            self._modules[name] = module

    def __setattr__(self, name: str, value) -> None:
        """Override setattr to automatically register Parameters and Modules."""
        if isinstance(value, Parameter):
            self._register_parameter(name, value)
        elif isinstance(value, Module):
            self._register_module(name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """Override delattr to automatically unregister Parameters and Modules."""
        if name in self._parameters:
            del self._parameters[name]
        elif name in self._modules:
            del self._modules[name]
        super().__delattr__(name)

    def parameters(self, recurse: bool = True) -> Generator[Parameter, None, None]:
        """Return an iterator over module parameters.

        Args:
            recurse: If True, yield parameters from this module and all submodules.
                     If False, yield only parameters from this module.

        Yields:
            Parameter objects.
        """
        yield from self._parameters.values()
        if recurse:
            for module in self._modules.values():
                yield from module.parameters(recurse=True)

    def named_parameters(
        self, recurse: bool = True
    ) -> Generator[tuple[str, Parameter], None, None]:
        """Return an iterator over module parameters with their names.

        Args:
            recurse: If True, yield parameters from this module and all submodules.
                     If False, yield only parameters from this module.

        Yields:
            Tuples of (name, Parameter).
        """
        for name, param in self._parameters.items():
            yield name, param
        if recurse:
            for name, module in self._modules.items():
                for sub_name, sub_param in module.named_parameters(recurse=True):
                    yield f"{name}.{sub_name}", sub_param

    def zero_grad(self) -> None:
        """Reset all gradients in the module and its submodules to None."""
        for param in self.parameters():
            param.zero_grad()
