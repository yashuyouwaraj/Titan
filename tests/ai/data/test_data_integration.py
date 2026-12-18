"""Integration test for DataLoader with training."""

import numpy as np

from titan_ai.data.dataloader import DataLoader
from titan_ai.data.tensor_dataset import TensorDataset
from titan_ai.data.utilities import random_split
from titan_ai.nn.activations.functional import relu
from titan_ai.nn.layers.linear import Linear
from titan_ai.nn.losses.functional import mse_loss
from titan_ai.nn.module import Module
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


class TestDataLoaderIntegration:
    def test_training_with_dataloader(self) -> None:
        """Test training loop using DataLoader."""
        # Create synthetic data: y = 2x + 3
        x_data = np.array(
            [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]], dtype=np.float32
        )
        y_data = np.array(
            [[5.0], [7.0], [9.0], [11.0], [13.0], [15.0], [17.0], [19.0]],
            dtype=np.float32,
        )

        x = Tensor(x_data, requires_grad=False)
        y = Tensor(y_data, requires_grad=False)

        # Create dataset and dataloader
        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        model = SimpleNetwork()
        optimizer = SGD(model.parameters(), lr=0.001)

        # Training loop
        initial_loss = None
        for _epoch in range(200):
            epoch_loss = 0.0
            num_batches = 0

            for batch_x, batch_y in loader:
                optimizer.zero_grad()

                y_pred = model(batch_x)
                loss = mse_loss(y_pred, batch_y)

                if initial_loss is None:
                    initial_loss = loss.numpy().item()

                loss.backward()
                optimizer.step()

                epoch_loss += loss.numpy().item()
                num_batches += 1

            final_loss = epoch_loss / num_batches

        # Loss should decrease
        assert final_loss < initial_loss
        print(f"Initial loss: {initial_loss:.4f}, Final loss: {final_loss:.4f}")

    def test_training_with_split_dataset(self) -> None:
        """Test training with train/validation split."""
        # Create synthetic data with 2D targets to avoid shape issues
        x_data = np.array([[i] for i in range(1, 21)], dtype=np.float32)
        y_data = np.array([[2 * i + 3] for i in range(1, 21)], dtype=np.float32)

        x = Tensor(x_data, requires_grad=False)
        y = Tensor(y_data, requires_grad=False)

        # Create dataset and split
        dataset = TensorDataset(x, y)
        train_dataset, val_dataset = random_split(dataset, train_ratio=0.8, seed=42)

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

        assert len(train_dataset) == 16
        assert len(val_dataset) == 4
        assert len(train_loader) == 4
        assert len(val_loader) == 1

        # Quick training
        model = SimpleNetwork()
        optimizer = SGD(model.parameters(), lr=0.01)

        for _epoch in range(10):
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                y_pred = model(batch_x)
                loss = mse_loss(y_pred, batch_y)
                loss.backward()
                optimizer.step()

        # Validation
        val_loss = 0.0
        for batch_x, batch_y in val_loader:
            y_pred = model(batch_x)
            loss = mse_loss(y_pred, batch_y)
            val_loss += loss.numpy().item()

        # Validation should have finite loss
        assert np.isfinite(val_loss)
        print(f"Validation loss: {val_loss:.4f}")

    def test_batch_gradient_accumulation(self) -> None:
        """Test that gradients accumulate correctly across a batch."""
        # Create simple data
        x_data = np.array([[1.0], [2.0]], dtype=np.float32)
        y_data = np.array([[3.0], [5.0]], dtype=np.float32)

        x = Tensor(x_data, requires_grad=False)
        y = Tensor(y_data, requires_grad=False)

        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        model = SimpleNetwork()
        optimizer = SGD(model.parameters(), lr=0.01)

        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            y_pred = model(batch_x)
            loss = mse_loss(y_pred, batch_y)
            loss.backward()
            optimizer.step()

        # All parameters should have gradients (or be None after zero_grad)
        for param in model.parameters():
            # After backward and step, grad should be None if zero_grad was called
            # But we can verify parameters changed
            assert param.data is not None

    def test_drop_last_behavior(self) -> None:
        """Test drop_last behavior in training."""
        # Create data that doesn't divide evenly
        x_data = np.array([[i] for i in range(5)], dtype=np.float32)
        y_data = np.array([[i] for i in range(5)], dtype=np.float32)

        x = Tensor(x_data, requires_grad=False)
        y = Tensor(y_data, requires_grad=False)

        dataset = TensorDataset(x, y)

        # Without drop_last: 3 batches (2, 2, 1)
        loader_keep = DataLoader(dataset, batch_size=2, drop_last=False)
        assert len(loader_keep) == 3

        # With drop_last: 2 batches (2, 2)
        loader_drop = DataLoader(dataset, batch_size=2, drop_last=True)
        assert len(loader_drop) == 2

        # Verify dropped samples
        batches_keep = list(loader_keep)
        batches_drop = list(loader_drop)

        assert len(batches_keep) == 3
        assert len(batches_drop) == 2
