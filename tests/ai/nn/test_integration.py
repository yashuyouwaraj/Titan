"""Integration tests for neural networks built from Titan AI components."""

import numpy as np

from titan_ai.nn.activations.functional import gelu, relu, sigmoid, tanh
from titan_ai.nn.layers.linear import Linear
from titan_ai.nn.losses.functional import cross_entropy_loss, mse_loss
from titan_ai.nn.module import Module
from titan_ai.tensor import Tensor


class SimpleNetwork(Module):
    """Simple neural network for integration testing."""

    def __init__(self):
        super().__init__()
        self.fc1 = Linear(4, 8)
        self.fc2 = Linear(8, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = relu(x)
        x = self.fc2(x)
        return x


class ActivationNetwork(Module):
    """Configurable Linear -> activation -> Linear network."""

    def __init__(self, activation, use_bias: bool = True):
        super().__init__()
        self.fc1 = Linear(4, 6, bias=use_bias)
        self.activation = activation
        self.fc2 = Linear(6, 2, bias=use_bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        return self.fc2(x)


def _finite_difference(model: Module, evaluate, parameter, flat_index: int, eps: float = 1e-6):
    """Central-difference derivative of ``evaluate`` at one parameter entry."""
    array = parameter.data._backend._array
    index = np.unravel_index(flat_index, array.shape)
    original = array[index]
    array[index] = original + eps
    plus = evaluate()
    array[index] = original - eps
    minus = evaluate()
    array[index] = original
    return (plus - minus) / (2.0 * eps)


def _compare_parameter_gradients(model: Module, evaluate, atol: float = 1e-6) -> None:
    """Compare analytic parameter gradients with central differences."""
    parameters = list(model.parameters())
    for parameter in parameters:
        assert parameter.grad is not None
    for parameter in parameters:
        analytic = parameter.grad.numpy()
        size = int(parameter.data.size)
        checked = min(size, 5)
        for flat_index in np.linspace(0, size - 1, checked, dtype=np.int64):
            numeric = _finite_difference(model, evaluate, parameter, int(flat_index))
            expected = analytic[np.unravel_index(int(flat_index), analytic.shape)]
            assert abs(numeric - expected) < atol, (numeric, expected)


def test_simple_network_construction():
    """Test that a simple network can be constructed."""
    model = SimpleNetwork()
    assert model.fc1.in_features == 4
    assert model.fc1.out_features == 8
    assert model.fc2.in_features == 8
    assert model.fc2.out_features == 2


def test_simple_network_parameter_discovery():
    """Test that all parameters are discovered."""
    model = SimpleNetwork()
    params = list(model.parameters())
    assert len(params) == 4  # fc1.weight, fc1.bias, fc2.weight, fc2.bias
    names = [name for name, _ in model.named_parameters()]
    assert set(names) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}


def test_simple_network_forward():
    """Test forward pass through the network."""
    model = SimpleNetwork()
    x = Tensor([1.0, 2.0, 3.0, 4.0])
    y = model(x)
    assert y.shape == (2,)


def test_simple_network_forward_batched():
    """Test forward pass with 2D batched input."""
    model = SimpleNetwork()
    x = Tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    y = model(x)
    assert y.shape == (2, 2)


def test_simple_network_backward():
    """Test backward pass through the network."""
    model = SimpleNetwork()
    x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    y = model(x)
    loss = y.sum()
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None


def test_simple_network_loss():
    """Test loss computation and backward."""
    model = SimpleNetwork()
    x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    target = Tensor([0.5, 0.5])
    y = model(x)
    loss = mse_loss(y, target)
    loss.backward()
    assert loss.shape == ()
    for param in model.parameters():
        assert param.grad is not None


def test_simple_network_zero_grad():
    """Test zero_grad resets all gradients."""
    model = SimpleNetwork()
    x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    y = model(x)
    loss = y.sum()
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None
    model.zero_grad()
    for param in model.parameters():
        assert param.grad is None


def test_simple_network_train_eval_modes():
    """Test train/eval mode propagation."""
    model = SimpleNetwork()
    assert model.training is True
    assert model.fc1.training is True
    assert model.fc2.training is True
    model.eval()
    assert model.training is False
    assert model.fc1.training is False
    assert model.fc2.training is False
    model.train()
    assert model.training is True
    assert model.fc1.training is True
    assert model.fc2.training is True


def test_repeated_backward_accumulates_then_resets():
    """Test gradient accumulation and reset across backward passes."""
    model = SimpleNetwork()
    x = Tensor([1.0, 2.0, 3.0, 4.0])
    y = model(x)
    loss = y.sum()
    loss.backward()
    first = {id(p): p.grad.numpy().copy() for p in model.parameters()}
    loss.backward()
    for param in model.parameters():
        np.testing.assert_allclose(param.grad.numpy(), 2.0 * first[id(param)], atol=1e-12)
    model.zero_grad()
    for param in model.parameters():
        assert param.grad is None
    fresh = mse_loss(model(x), Tensor([0.25, -0.25]))
    fresh.backward()
    for param in model.parameters():
        assert param.grad is not None


def test_parameter_gradients_match_numerical_gradients_all_activations():
    """Compare analytic and finite-difference parameter gradients per activation."""
    rng = np.random.default_rng(3)
    input_data = rng.normal(size=(3, 4))
    target_data = rng.normal(size=(3, 2))
    for activation in (relu, sigmoid, tanh, gelu):
        model = ActivationNetwork(activation)
        x = Tensor(input_data)
        target = Tensor(target_data)

        def evaluate(model=model, x=x, target=target) -> float:
            return float(mse_loss(model(x), target).numpy())

        loss = mse_loss(model(x), target)
        loss.backward()
        _compare_parameter_gradients(model, evaluate)


def test_parameter_gradients_match_numerical_gradients_without_bias():
    """Verify gradient flow for a bias-free network."""
    rng = np.random.default_rng(5)
    input_data = rng.normal(size=(2, 4))
    target_data = rng.normal(size=(2, 2))
    model = ActivationNetwork(tanh, use_bias=False)
    parameters = list(model.parameters())
    assert len(parameters) == 2  # two weights only
    x = Tensor(input_data)
    target = Tensor(target_data)

    def evaluate() -> float:
        return float(mse_loss(model(x), target).numpy())

    mse_loss(model(x), target).backward()
    _compare_parameter_gradients(model, evaluate)


def test_parameter_gradients_match_numerical_gradients_single_sample():
    """Verify gradients for 1D single-sample input."""
    rng = np.random.default_rng(9)
    input_data = rng.normal(size=(4,))
    target_data = rng.normal(size=(2,))
    model = ActivationNetwork(sigmoid)
    x = Tensor(input_data)
    target = Tensor(target_data)

    def evaluate() -> float:
        return float(mse_loss(model(x), target).numpy())

    mse_loss(model(x), target).backward()
    _compare_parameter_gradients(model, evaluate)


def test_cross_entropy_end_to_end_gradients_match_numerical_gradients():
    """Verify classification gradients through Linear -> tanh -> Linear -> CE."""
    rng = np.random.default_rng(13)
    input_data = rng.normal(size=(3, 4))
    target = Tensor([0, 1, 1])
    model = ActivationNetwork(tanh)
    x = Tensor(input_data)

    def evaluate() -> float:
        return float(cross_entropy_loss(model(x), target).numpy())

    cross_entropy_loss(model(x), target).backward()
    _compare_parameter_gradients(model, evaluate, atol=1e-6)


def test_batch_sizes_produce_expected_output_shapes():
    """Test forward shapes across batch sizes for every activation."""
    for activation in (relu, sigmoid, tanh, gelu):
        model = ActivationNetwork(activation)
        for batch in (1, 2, 5):
            y = model(Tensor(np.arange(batch * 4, dtype=np.float64).reshape(batch, 4)))
            assert y.shape == (batch, 2)
        y_single = model(Tensor([1.0, 2.0, 3.0, 4.0]))
        assert y_single.shape == (2,)
