"""Integration test for optimizer training."""

import numpy as np

from titan_ai.nn.activations.functional import relu
from titan_ai.nn.layers.linear import Linear
from titan_ai.nn.losses.functional import mse_loss
from titan_ai.nn.module import Module
from titan_ai.optim.adam import Adam
from titan_ai.optim.sgd import SGD
from titan_ai.tensor import Tensor


class SimpleNetwork(Module):
    """Simple network for integration testing."""

    def __init__(self):
        super().__init__()
        self.fc1 = Linear(1, 8)
        self.fc2 = Linear(8, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = relu(x)
        x = self.fc2(x)
        return x


class TestTrainingIntegration:
    def test_simple_network_training(self) -> None:
        """Test that a simple network can train on a regression task."""
        # Create synthetic data: y = 2x + 3
        x_data = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
        y_data = np.array([[5.0], [7.0], [9.0], [11.0]], dtype=np.float32)

        x = Tensor(x_data, requires_grad=False)
        y = Tensor(y_data, requires_grad=False)

        model = SimpleNetwork()
        optimizer = SGD(model.parameters(), lr=0.01)

        # Training loop
        initial_loss = None
        for _epoch in range(100):
            optimizer.zero_grad()

            y_pred = model(x)
            loss = mse_loss(y_pred, y)

            if initial_loss is None:
                initial_loss = loss.numpy().item()

            loss.backward()
            optimizer.step()

        final_loss = loss.numpy().item()

        # Loss should decrease
        assert final_loss < initial_loss
        print(f"Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}")

    def test_adam_training(self) -> None:
        """Test training with Adam optimizer."""
        # Create synthetic data: y = 2x + 3
        x_data = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
        y_data = np.array([[5.0], [7.0], [9.0], [11.0]], dtype=np.float32)

        x = Tensor(x_data, requires_grad=False)
        y = Tensor(y_data, requires_grad=False)

        model = SimpleNetwork()
        optimizer = Adam(model.parameters(), lr=0.01)

        # Training loop
        initial_loss = None
        for _epoch in range(100):
            optimizer.zero_grad()

            y_pred = model(x)
            loss = mse_loss(y_pred, y)

            if initial_loss is None:
                initial_loss = loss.numpy().item()

            loss.backward()
            optimizer.step()

        final_loss = loss.numpy().item()

        # Loss should decrease
        assert final_loss < initial_loss
        print(f"Adam - Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}")

    def test_parameter_values_change(self) -> None:
        """Test that parameter values actually change during training."""
        x = Tensor([[1.0]], requires_grad=False)
        y = Tensor([[3.0]], requires_grad=False)

        model = SimpleNetwork()
        optimizer = SGD(model.parameters(), lr=0.1)

        # Record initial parameter values
        initial_params = [p.data.numpy().copy() for p in model.parameters()]

        # Single training step
        optimizer.zero_grad()
        y_pred = model(x)
        loss = mse_loss(y_pred, y)
        loss.backward()
        optimizer.step()

        # Parameter values should have changed
        for initial, current in zip(initial_params, model.parameters(), strict=True):
            assert not np.allclose(initial, current.data.numpy())

    def test_gradient_zeroing(self) -> None:
        """Test that gradients are properly zeroed."""
        x = Tensor([[1.0]], requires_grad=False)
        y = Tensor([[3.0]], requires_grad=False)

        model = SimpleNetwork()
        optimizer = SGD(model.parameters(), lr=0.1)

        # Training step
        optimizer.zero_grad()
        y_pred = model(x)
        loss = mse_loss(y_pred, y)
        loss.backward()
        optimizer.step()

        # After zero_grad, all gradients should be None
        optimizer.zero_grad()
        for param in model.parameters():
            assert param.grad is None
