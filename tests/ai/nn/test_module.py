"""Tests for Module base class."""

import pytest

from titan_ai.nn.module import Module
from titan_ai.nn.parameter import Parameter
from titan_ai.tensor import Tensor


class SimpleModule(Module):
    """Simple test module."""

    def __init__(self):
        super().__init__()
        self.weight = Parameter(Tensor([1.0, 2.0, 3.0]))
        self.bias = Parameter(Tensor([0.5]))


class NestedModule(Module):
    """Module with nested submodules."""

    def __init__(self):
        super().__init__()
        self.layer1 = SimpleModule()
        self.layer2 = SimpleModule()


class TestModule:
    """Test Module parameter registration and discovery."""

    def test_parameter_registration(self) -> None:
        """Test that Parameters are automatically registered."""
        module = SimpleModule()
        params = list(module.parameters())
        assert len(params) == 2

    def test_named_parameters(self) -> None:
        """Test named_parameters returns correct names."""
        module = SimpleModule()
        named_params = list(module.named_parameters())
        assert len(named_params) == 2
        assert "weight" in [name for name, _ in named_params]
        assert "bias" in [name for name, _ in named_params]

    def test_nested_module_registration(self) -> None:
        """Test that nested Modules are automatically registered."""
        module = NestedModule()
        params = list(module.parameters())
        assert len(params) == 4  # 2 per nested module

    def test_nested_named_parameters(self) -> None:
        """Test named_parameters includes nested module names."""
        module = NestedModule()
        named_params = list(module.named_parameters())
        assert len(named_params) == 4
        assert "layer1.weight" in [name for name, _ in named_params]
        assert "layer1.bias" in [name for name, _ in named_params]
        assert "layer2.weight" in [name for name, _ in named_params]
        assert "layer2.bias" in [name for name, _ in named_params]

    def test_parameters_without_recursion(self) -> None:
        """Test recurse=False yields only the module's own parameters."""
        module = NestedModule()
        assert len(list(module.parameters(recurse=False))) == 0
        assert len(list(module.layer1.parameters(recurse=False))) == 2
        assert len(list(module.layer1.named_parameters(recurse=False))) == 2

    def test_shared_parameter_is_yielded_once(self) -> None:
        """Test a Parameter shared by two attributes is yielded once."""

        class SharedModule(Module):
            def __init__(self):
                super().__init__()
                shared = Parameter(Tensor([1.0]))
                self.first = shared
                self.second = shared

        module = SharedModule()
        params = list(module.parameters())
        assert len(params) == 1
        assert params[0] is module.first
        assert params[0] is module.second

    def test_shared_parameter_across_modules_is_yielded_once(self) -> None:
        """Test a Parameter shared by submodules is yielded once with identity."""
        shared = Parameter(Tensor([1.0, 2.0]))

        class LeafModule(Module):
            def __init__(self, param):
                super().__init__()
                self.weight = param

        class RootModule(Module):
            def __init__(self):
                super().__init__()
                self.left = LeafModule(shared)
                self.right = LeafModule(shared)
                self.own = Parameter(Tensor([3.0]))

        module = RootModule()
        params = list(module.parameters())
        assert len(params) == 2
        assert any(p is shared for p in params)
        names = [name for name, _ in module.named_parameters()]
        assert len(names) == 2
        assert "left.weight" in names or "right.weight" in names
        assert "own" in names

    def test_parameter_identity_is_preserved(self) -> None:
        """Test parameter discovery returns the registered objects."""
        module = SimpleModule()
        assert set(id(p) for p in module.parameters()) == {
            id(module.weight),
            id(module.bias),
        }

    def test_parameter_reassignment_replaces_registration(self) -> None:
        """Test assigning a new Parameter replaces the previous entry."""
        module = SimpleModule()
        replacement = Parameter(Tensor([9.0, 9.0]))
        module.weight = replacement
        params = list(module.parameters())
        assert len(params) == 2
        assert module.weight is replacement
        assert replacement in params

    def test_zero_grad(self) -> None:
        """Test zero_grad resets all gradients."""
        module = SimpleModule()
        for param in module.parameters():
            result = param.data * 2.0
            loss = result.sum()
            loss.backward()
        for param in module.parameters():
            assert param.grad is not None
        module.zero_grad()
        for param in module.parameters():
            assert param.grad is None

    def test_train_mode(self) -> None:
        """Test train mode sets training flag."""
        module = SimpleModule()
        assert module.training is True
        module.train(False)
        assert module.training is False
        module.train(True)
        assert module.training is True

    def test_eval_mode(self) -> None:
        """Test eval mode sets training flag to False."""
        module = SimpleModule()
        module.eval()
        assert module.training is False

    def test_train_mode_propagation(self) -> None:
        """Test train mode propagates to nested modules."""
        module = NestedModule()
        module.train(False)
        assert module.training is False
        assert module.layer1.training is False
        assert module.layer2.training is False

    def test_forward_not_implemented(self) -> None:
        """Test that Module.forward raises NotImplementedError."""
        module = Module()
        with pytest.raises(NotImplementedError):
            module.forward()

    def test_call_dispatches_to_forward(self) -> None:
        """Test that __call__ dispatches to forward."""

        class DispatchModule(Module):
            def __init__(self):
                super().__init__()
                self.called = False

            def forward(self, x):
                self.called = True
                return x

        module = DispatchModule()
        module(Tensor([1.0, 2.0]))
        assert module.called is True

    def test_registration_before_init_is_rejected(self) -> None:
        """Test Parameter assignment before super().__init__ fails clearly."""

        class BadModule(Module):
            def __init__(self):
                self.weight = Parameter(Tensor([1.0]))
                super().__init__()

        with pytest.raises(AttributeError, match="super\\(\\).__init__\\(\\)"):
            BadModule()
