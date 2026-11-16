"""Integration test for simple neural network."""

from titan_ai.nn.activations.functional import relu
from titan_ai.nn.layers.linear import Linear
from titan_ai.nn.losses.functional import mse_loss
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


def test_simple_network_forward():
    """Test forward pass through the network."""
    model = SimpleNetwork()

    x = Tensor([1.0, 2.0, 3.0, 4.0])
    y = model(x)

    assert y.shape == (2,)


def test_simple_network_backward():
    """Test backward pass through the network."""
    model = SimpleNetwork()

    x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    y = model(x)
    loss = y.sum()
    loss.backward()

    # Check that all parameters have gradients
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

    # Check that loss is a scalar
    assert loss.shape == ()

    # Check that all parameters have gradients
    for param in model.parameters():
        assert param.grad is not None


def test_simple_network_zero_grad():
    """Test zero_grad resets all gradients."""
    model = SimpleNetwork()

    x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    y = model(x)
    loss = y.sum()
    loss.backward()

    # Verify gradients exist
    for param in model.parameters():
        assert param.grad is not None

    # Zero gradients
    model.zero_grad()

    # Verify gradients are None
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
