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

    def test_zero_grad(self) -> None:
        """Test zero_grad resets all gradients."""
        module = SimpleModule()

        # Compute gradients
        for param in module.parameters():
            result = param.data * 2.0
            loss = result.sum()
            loss.backward()

        # Verify gradients exist
        for param in module.parameters():
            assert param.grad is not None

        # Zero gradients
        module.zero_grad()

        # Verify gradients are None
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

        class TestModule(Module):
            def __init__(self):
                super().__init__()
                self.called = False

            def forward(self, x):
                self.called = True
                return x

        module = TestModule()
        x = Tensor([1.0, 2.0])
        module(x)

        assert module.called is True
